"""SD3.5 wall-clock comparison with verification calls split across N GPUs.

Same protocol as benchmark_edm_multi_gpu.py: every speculative method runs split across
all devices ("_<N>gpu") and optionally on devices[0] alone ("_1gpu"); the standard
sampler runs on devices[0]. One image per generation; prompt conditioning is cached
(text encoding excluded, as in benchmark_sd3_runtime.py); timing includes sampling,
VAE decode and the CPU pixel transfer. Workers receive global prompt ids, not
embeddings. --mode probe also records back-to-back per-call latency vs nodes per call.

    CUDA_VISIBLE_DEVICES=6,5,0,3 python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e4-wall-clock/benchmark_sd3_multi_gpu.py \\
        --devices cuda:0 cuda:1 cuda:2 cuda:3 --methods d-grs:2:2:1 rmc:1:6:1 \\
        --network stabilityai/stable-diffusion-3.5-medium --prompts data/coco30k_val2014.txt \\
        --num-steps 50 --eps 0.8 --shift 3 --guidance-scale 7 --resolution-px 512 --out OUT
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics
import time
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[3]
from specdiff.generate import sd3 as script  # noqa: E402
from specdiff.generate.common import parse_with_generation_options  # noqa: E402
from specdiff.timing.trials import sd3_image_trial as sd3_trial  # noqa: E402
from specdiff.timing import ForwardCounter, gpu_snapshot, save_report, summarize_trials
from specdiff.timing import parse_method  # noqa: E402
from specdiff.parallel import SplitVelocity, check_split  # noqa: E402
from specdiff.models.sd3 import build_velocity as build_sd3_velocity, compile_model as compile_sd3
from specdiff import BatchedSpeculativeSampler, DelayedDriftProposal, create_verifier  # noqa: E402


def cpus(spec):
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, add_help=False)
    p.add_argument("--devices", nargs="+", required=True)
    p.add_argument("--methods", nargs="*", default=[])
    p.add_argument("--single-gpu-methods", nargs="*", default=None)
    p.add_argument("--mode", choices=("probe", "full", "both"), default="both")
    p.add_argument("--probe-batches", type=int, nargs="+", default=[1, 2, 3, 4, 5, 7, 9, 13, 15, 21, 31, 43, 57])
    p.add_argument("--probe-blocks", type=int, default=3)
    p.add_argument("--probe-calls", type=int, default=5)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--order-seed", type=int, default=0)
    p.add_argument("--affinity", nargs="*", default=[])
    p.add_argument("--compile", default=None, help="torch.compile mode for every process, e.g. reduce-overhead")
    p.add_argument("--prewarm-nodes", type=int, default=8, help="node counts 1..N compiled before timing")
    p.add_argument("--probe-split-only", action="store_true",
                   help="probe only the split path (avoids compiling large one-GPU shapes)")
    p.add_argument("--prefetch", default="nearest",
                   help="drift the next round reuses (none, parent, nearest); an method's "
                        "'@<prefetch>' suffix overrides it")
    p.add_argument("--rank-weights", type=Path, default=ROOT / "results" / "rank_weights.npz",
                   help="precomputed RASS rank-weight table; '' to solve lazily")
    bench, remaining = parse_with_generation_options(p, script)
    if str(bench.rank_weights) and bench.rank_weights.exists():
        from specdiff.verifiers.rass import preload_rank_weights
        print(f"rank weights: {preload_rank_weights(bench.rank_weights)} preloaded", flush=True)
    bench.rank_weights = str(bench.rank_weights)
    args = script.parse_args(["--num-samples", "16", "--sample-batch", "1", "--encode-batch", "1",
                              "--decode-batch", "1", "--device", bench.devices[0],
                              *remaining])
    bench.online_text = False
    n_gpu = len(bench.devices)
    affinity = {k: cpus(v) for k, v in (a.split("=", 1) for a in bench.affinity)}
    if bench.devices[0] in affinity:
        import os
        os.sched_setaffinity(0, affinity[bench.devices[0]])
    path = Path(args.out) / "runtime.json"
    if path.exists() and not args.overwrite:
        raise SystemExit(f"{path} exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {"schema": 1, "config": vars(args), "benchmark": vars(bench), "torch": torch.__version__,
              "num_gpus": n_gpu, "probe": {}, "numerical_checks": [], "trials": [], "telemetry": [],
              "initial_gpu_snapshot": gpu_snapshot(), "conditioning": "cached",
              "timing_boundary": "conditioning upload + initial noise + sampling + VAE + CPU pixels; "
                                 "model loading and text encoding excluded",
              "source_sha256": {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                                for f in (Path(__file__), ROOT / "src/specdiff/parallel.py",
                                          ROOT / "src/specdiff/batched.py", ROOT / "src/specdiff/ops.py")}}
    save_report(path, report)
    with torch.inference_mode():
        den = script.build_denoiser(args)                       # encodes + writes the prompt cache
        setting = script.build_setting(args, den)
        current = {"ids": [0]}
        original_set = den.set_prompt_batch

        def set_prompt_batch(ids):
            current["ids"] = [int(i) for i in ids]
            original_set(ids)
        den.set_prompt_batch = set_prompt_batch
        spec = {"network": args.network, "dtype": str(den.dtype).replace("torch.", ""),
                "prompt_cache": args.prompt_cache,
                "prompts": script.load_prompts(args.prompts, args.num_samples),
                "negative_prompt": args.negative_prompt, "guidance_scale": args.guidance_scale,
                "resolution_px": args.resolution_px, "encode_batch": args.encode_batch}
        if bench.compile:
            a = time.perf_counter()
            compile_sd3(den, bench.compile, bench.prewarm_nodes)
            report["main_compile_seconds"] = time.perf_counter() - a
            print(f"main compile+prewarm {report['main_compile_seconds']:.0f}s", flush=True)
        dispatch = SplitVelocity(
            den.velocity, bench.devices, build_sd3_velocity,
            (spec, bench.compile, bench.prewarm_nodes), setting.state_shape,
            label_dim=0, max_nodes_per_device=64, cpu_affinity=affinity,
            meta_map=lambda chunk: [current["ids"][int(i)] for i in chunk])
        try:
            counter = ForwardCounter(dispatch)
            den.velocity = counter
            dev = torch.device(args.device)
            den.set_prompt_batch([0])
            # ---- correctness and back-to-back latency vs nodes per call
            if bench.mode in ("probe", "both"):
                gen = torch.Generator(device=dev).manual_seed(args.seed + 7)
                sig = setting.sigmas.to(dev, torch.float32)
                inputs = {}
                for b in bench.probe_batches:
                    x = torch.randn((b, *setting.state_shape), device=dev, generator=gen)
                    t = sig[torch.arange(1, b + 1, device=dev) % (setting.num_steps - 2) + 1]
                    inputs[b] = (x, t, [0] * b)
                    if not bench.compile or b <= bench.prewarm_nodes:   # no large one-GPU shapes when compiled
                        report["numerical_checks"].append(check_split(dispatch, *inputs[b], atol=1e-3))
                save_report(path, report)
                times = {(b, s): [] for b in bench.probe_batches
                         for s in ((True,) if bench.probe_split_only else (False, True))}
                order = random.Random(0)
                for block in range(bench.probe_blocks):
                    cells = list(times)
                    order.shuffle(cells)
                    for b, s in cells:
                        dispatch.split = s
                        for _ in range(2):
                            dispatch(*inputs[b])
                        samples = []
                        for _ in range(bench.probe_calls):
                            dispatch.synchronize()
                            a = time.perf_counter()
                            dispatch(*inputs[b])
                            dispatch.synchronize()
                            samples.append(time.perf_counter() - a)
                        times[(b, s)].append(1000 * statistics.median(samples))
                for b in bench.probe_batches:
                    one = statistics.median(times[(b, False)]) if (b, False) in times else None
                    many = statistics.median(times[(b, True)])
                    report["probe"][str(b)] = {"one_gpu_ms": one, f"{n_gpu}_gpu_ms": many}
                    print(f"probe nodes={b:3d}  1 GPU {'skipped' if one is None else f'{one:8.1f} ms'}   "
                          f"{n_gpu} GPUs {many:8.1f} ms", flush=True)
                save_report(path, report)
            # ---- complete images
            if bench.mode in ("full", "both") and bench.methods:
                methods = {"standard": None}
                report["methods"] = {"standard": {"num_gpus": 1, "evaluated_budget": 1, "drafted_budget": 1}}
                for spec_ in bench.methods:
                    rule, tree, leaves = parse_method(spec_)
                    prefetch = spec_.split("@")[1] if "@" in spec_ else bench.prefetch
                    name = f"{rule.replace('-', '')}_{spec_.split('@')[0].split(':', 1)[1].replace(':', '_')}"
                    if prefetch != "nearest":
                        name += f"_{prefetch}"
                    splits = (False, True) if (bench.single_gpu_methods is None
                                               or spec_ in bench.single_gpu_methods) else (True,)
                    for split in splits:
                        label = f"{name}_{n_gpu if split else 1}gpu"
                        methods[label] = (split, BatchedSpeculativeSampler(
                            setting.target, DelayedDriftProposal(setting.target), setting.schedule,
                            tree, create_verifier(rule), num_steps=setting.num_steps,
                            prefetch=prefetch, evaluate_leaves=leaves))
                        report["methods"][label] = {
                            "rule": rule, "num_gpus": n_gpu if split else 1, "evaluate_leaves": leaves,
                            "prefetch": prefetch,
                            "drafted_budget": tree.budget,
                            "evaluated_budget": tree.verification_budget(evaluate_leaves=leaves)}

                def run(name, prompt_id, seed):
                    split, sampler = (False, None) if methods[name] is None else methods[name]
                    dispatch.split = split
                    dispatch.reset()
                    row = sd3_trial(args, bench, setting, den, counter, sampler, prompt_id, seed)
                    row.update(gpu_calls=list(dispatch.calls), gpu_nodes=list(dispatch.nodes))
                    return row

                for name in methods:
                    for i in range(bench.warmup):
                        run(name, 0, args.seed + 10_000_000 + i)
                order = random.Random(bench.order_seed)
                for rep in range(bench.repeats):
                    for prompt_id in range(args.num_samples):
                        names = list(methods)
                        order.shuffle(names)
                        snap = {"repeat": rep, "image_id": prompt_id, "order": names, "before": gpu_snapshot()}
                        report["telemetry"].append(snap)
                        for name in names:
                            seed = args.seed + prompt_id + 100_003 * rep
                            row = {"method": name, "prompt_id": prompt_id, "repeat": rep, "seed": seed}
                            row.update(run(name, prompt_id, seed))
                            row["status"] = "ok"
                            report["trials"].append(row)
                            print(f"{name} prompt={prompt_id} rep={rep} {row['generation_seconds']:.3f}s "
                                  f"calls={row['target_calls']}", flush=True)
                        snap["after"] = gpu_snapshot()
                        save_report(path, report)
                report["summary"] = summarize_trials(report["trials"])
                save_report(path, report)
        finally:
            dispatch.close()
    print(json.dumps({"probe": report.get("probe"), "output": str(path)}, indent=1))


if __name__ == "__main__":
    main()
