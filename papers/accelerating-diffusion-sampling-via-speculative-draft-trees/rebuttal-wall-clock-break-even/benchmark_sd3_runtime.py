"""Synchronized SD3 latency diagnostics; the options of specdiff.generate.sd3 configure the model.

--mode probe measures how target latency scales with verification batch size.
--mode full interleaves direct standard sampling, D-GRS, and RMC on one GPU.
The workload is one requested image. Full timings include all sampling work,
VAE decoding and the CPU pixel transfer. Prompt encoding is either cached
(explicitly labelled) or included with --online-text. Model loading is excluded.
Toy runs validate the harness; they supply no model-performance evidence.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
from specdiff.generate import sd3 as script  # noqa: E402
from specdiff.generate.common import parse_with_generation_options  # noqa: E402
from specdiff.models import sd3  # noqa: E402
from specdiff.timing import (  # noqa: E402
    ForwardCounter, gpu_snapshot, memory_result, memory_start, save_report, standard_sample,
    summarize_trials, synchronize)
from specdiff.timing.trials import sd3_image_trial  # noqa: E402
from specdiff import BatchedSpeculativeSampler, DelayedDriftProposal, DraftTree, create_verifier  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, add_help=False)
    p.add_argument("--mode", choices=("probe", "full", "both"), default="probe")
    p.add_argument("--probe-batches", type=int, nargs="+", default=[1, 2, 3, 5, 7])
    p.add_argument("--probe-repeats", type=int, default=5)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--cells", nargs="+", default=["2,2", "3,2", "4,2"])
    p.add_argument("--rmc-depths", type=int, nargs="*", default=[2, 4, 8])
    p.add_argument("--trees", nargs="*", default=[],
                   help="extra D-GRS trees as per-level widths, e.g. 1-1-4 2-1-1-4")
    p.add_argument("--order-seed", type=int, default=0)
    p.add_argument("--online-text", action="store_true")
    bench, remaining = parse_with_generation_options(p, script, argv)
    args = script.parse_args([
        "--num-samples", "3", "--sample-batch", "1", "--encode-batch", "1",
        "--decode-batch", "1", *remaining,
    ])
    if args.sample_batch != 1:
        p.error("this is a one-image latency benchmark; use --sample-batch 1")
    if min(bench.repeats, bench.probe_repeats, bench.warmup, *bench.probe_batches) < 1:
        p.error("repeat, warmup, and probe batch counts must be positive")
    if 1 not in bench.probe_batches:
        p.error("--probe-batches must include 1 as the reference")
    if args.num_steps < 3 or args.eps <= 0:
        p.error("benchmark a stochastic target with --num-steps >= 3 and --eps > 0")
    if bench.online_text and args.keep_text_encoders is False:
        args.keep_text_encoders = True
    bench.cells = [tuple(map(int, cell.split(","))) for cell in bench.cells]
    if any(len(cell) != 2 or min(cell) < 1 for cell in bench.cells):
        p.error("--cells entries must be positive K,L pairs")
    if any(depth < 1 for depth in bench.rmc_depths):
        p.error("RMC depths must be positive")
    return bench, args


def probe(bench, args, setting, denoiser, counter, report, path):
    device = torch.device(args.device)
    denoiser.set_prompt_batch([0])
    order = random.Random(bench.order_seed)
    viable = []
    # Exercise actual target means, including adapter chunking and CFG.
    def run_batch(batch):
        gen = torch.Generator(device=device).manual_seed(args.seed)
        x = torch.randn((batch, *setting.state_shape), generator=gen, device=device)
        steps = [min(setting.num_steps - 2, 1 + i % (setting.num_steps - 2))
                 for i in range(batch)]
        return x, steps

    for batch in bench.probe_batches:
        try:
            x, steps = run_batch(batch)
            for _ in range(bench.warmup):
                setting.target([0] * batch, x, steps)
            synchronize(device)
            viable.append(batch)
            del x
        except torch.cuda.OutOfMemoryError:
            report["probe"].append({"batch": batch, "status": "out_of_memory"})
            if "x" in locals():
                del x
            gc.collect()
            torch.cuda.empty_cache()
        save_report(path, report)

    for repeat in range(bench.probe_repeats):
        batches = viable.copy()
        order.shuffle(batches)
        report["telemetry"].append({"phase": "probe", "repeat": repeat,
                                    "before": gpu_snapshot()})
        for batch in batches:
            x, steps = run_batch(batch)
            synchronize(device)
            initial = memory_start(device)
            counter.reset()
            start = time.perf_counter()
            try:
                y = setting.target([0] * batch, x, steps)
                synchronize(device)
                seconds = time.perf_counter() - start
                row = {"batch": batch, "repeat": repeat, "status": "ok",
                       "seconds": seconds, "physical_forwards": counter.calls,
                       **memory_result(device, initial)}
                print(f"probe batch={batch}  {seconds:.4f}s  forwards={counter.calls}", flush=True)
                del y
            except torch.cuda.OutOfMemoryError:
                row = {"batch": batch, "repeat": repeat, "status": "out_of_memory"}
                gc.collect()
                torch.cuda.empty_cache()
            report["probe"].append(row)
            del x
            save_report(path, report)
        report["telemetry"][-1]["after"] = gpu_snapshot()

    times = defaultdict(list)
    for row in report["probe"]:
        if row["status"] == "ok":
            times[row["batch"]].append(row["seconds"])
    reference = statistics.median(times[1]) if times[1] else None
    report["probe_summary"] = {
        str(batch): {"median_seconds": statistics.median(values),
                     "ratio_to_batch1": statistics.median(values) / reference}
        for batch, values in times.items() if values and reference is not None
    }
    save_report(path, report)


def methods(bench, args, setting):
    result = {"standard": None}
    for k, depth in bench.cells:
        tree = DraftTree.uniform(k, depth)
        result[f"dgrs_K{k}_L{depth}"] = ("d-grs", tree)
        chain = create_verifier("rmc").matched_tree(
            tree, num_steps=setting.num_steps, match=args.match,
            evaluate_leaves=args.sampler["evaluate_leaves"],
        )
        result[f"rmc_L{chain.depth}"] = ("rmc", chain)
    for depth in bench.rmc_depths:
        depth = min(depth, setting.num_steps)
        result[f"rmc_L{depth}"] = ("rmc", DraftTree.chain(depth))
    # Arbitrary level-uniform D-GRS trees, "w1-w2-...-wL": every node at depth
    # l has w_l children. A chain ending in a K-wide leaf level ("1-1-K")
    # verifies exactly as many nodes as the RMC chain of the same depth.
    for spec in getattr(bench, "trees", None) or []:
        widths = [int(w) for w in spec.split("-")]
        result[f"dgrs_W{spec}"] = ("d-grs", DraftTree.from_widths(widths))
    return result


def full(bench, args, setting, denoiser, counter, report, path, *, trial_fn=sd3_image_trial):
    configured = methods(bench, args, setting)
    samplers = {
        name: (None if spec is None else BatchedSpeculativeSampler(
            setting.target, DelayedDriftProposal(setting.target), setting.schedule,
            spec[1], create_verifier(spec[0]), num_steps=setting.num_steps,
            **args.sampler,
        )) for name, spec in configured.items()
    }
    report["methods"] = {
        name: ({} if spec is None else {"rule": spec[0], "depth": spec[1].depth,
            "drafted_budget": spec[1].budget,
            "evaluated_budget": spec[1].verification_budget(
                evaluate_leaves=args.sampler["evaluate_leaves"])})
        for name, spec in configured.items()
    }
    viable = []
    for name, sampler in samplers.items():
        try:
            for n in range(bench.warmup):
                trial_fn(args, bench, setting, denoiser, counter, sampler, 0,
                         args.seed + 10_000_000 + n)
            viable.append(name)
        except torch.cuda.OutOfMemoryError:
            report["trials"].append({"method": name, "status": "warmup_out_of_memory"})
            gc.collect()
            torch.cuda.empty_cache()
        save_report(path, report)
    order = random.Random(bench.order_seed)
    for repeat in range(bench.repeats):
        for prompt_id in range(args.num_samples):
            names = viable.copy()
            order.shuffle(names)
            snapshot = {"phase": "full", "repeat": repeat, "prompt_id": prompt_id,
                        "order": names, "before": gpu_snapshot()}
            report["telemetry"].append(snapshot)
            for name in names:
                row = {"method": name, "repeat": repeat, "prompt_id": prompt_id,
                       "seed": args.seed + prompt_id + 100_003 * repeat}
                try:
                    row.update(trial_fn(args, bench, setting, denoiser, counter,
                                        samplers[name], prompt_id, row["seed"]))
                    row["status"] = "ok"
                    print(f"{name} prompt={prompt_id} repeat={repeat}  "
                          f"{row['generation_seconds']:.3f}s  "
                          f"calls={row['target_calls']}  "
                          f"forwards={row['physical_forwards']}", flush=True)
                except torch.cuda.OutOfMemoryError:
                    row["status"] = "out_of_memory"
                    gc.collect()
                    torch.cuda.empty_cache()
                report["trials"].append(row)
                save_report(path, report)
            snapshot["after"] = gpu_snapshot()
    report["summary"] = summarize_trials(report["trials"])
    save_report(path, report)


def main(argv=None):
    bench, args = parse_args(argv)
    args.device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    path = Path(args.out) / "runtime.json"
    if path.exists() and not args.overwrite:
        raise SystemExit(f"{path} exists; choose a new output directory or --overwrite")
    path.parent.mkdir(parents=True, exist_ok=True)
    versions = {}
    for package in ("torch", "diffusers", "transformers", "accelerate"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    report = {"schema": 1, "config": vars(args), "benchmark": vars(bench),
              "versions": versions, "toy": args.toy, "probe": [], "trials": [],
              "telemetry": [], "conditioning": "online" if bench.online_text else "cached",
              "timing_boundary": "conditioning/upload + initial noise + sampling + VAE + CPU pixels; model loading excluded",
              "limitations": ["Shared GPU: snapshots do not establish exclusive access.",
                              "Cached conditioning excludes text encoding unless --online-text is set.",
                              "Tiny tuning runs do not establish publication-level speedup."]}
    source_paths = [Path(__file__), ROOT / "src/specdiff/batched.py",
                    ROOT / "src/specdiff/ops.py", ROOT / "src/specdiff/verifiers/dgrs.py",
                    ROOT / "src/specdiff/verifiers/rmc.py", Path(sd3.__file__)]
    report["source_sha256"] = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in source_paths
    }
    if args.prompts:
        report["prompts_sha256"] = hashlib.sha256(Path(args.prompts).read_bytes()).hexdigest()
    if torch.device(args.device).type == "cuda":
        props = torch.cuda.get_device_properties(args.device)
        report["gpu"] = {"name": props.name, "total_memory": props.total_memory,
                         "uuid": str(getattr(props, "uuid", "unknown"))}
    save_report(path, report)
    with torch.inference_mode():
        start = time.perf_counter()
        denoiser = script.build_denoiser(args)
        synchronize(torch.device(args.device))
        report["model_load_and_initial_encoding_seconds"] = time.perf_counter() - start
        setting = script.build_setting(args, denoiser)
        counter = ForwardCounter(denoiser.velocity)
        denoiser.velocity = counter
        if bench.mode in ("probe", "both"):
            probe(bench, args, setting, denoiser, counter, report, path)
        if bench.mode in ("full", "both"):
            full(bench, args, setting, denoiser, counter, report, path)
    print(json.dumps({"probe": report.get("probe_summary"),
                      "full": report.get("summary"), "output": str(path)}, indent=2))


if __name__ == "__main__":
    main()
