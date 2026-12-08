"""Wall-clock comparison with each verification call split across N GPUs.

Every speculative method runs twice on the same loaded replicas: on devices[0] alone
("_1gpu") and split across all devices ("_<N>gpu"). The standard sampler runs on
devices[0] (one image cannot use more GPUs). Order is shuffled per image, seeds are
paired, and nvidia-smi snapshots before/after every image record contention.

    CUDA_VISIBLE_DEVICES=6,2,3 python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e4-wall-clock/benchmark_edm_multi_gpu.py \\
        --devices cuda:0 cuda:1 cuda:2 --network edm/edm-ffhq-64x64-uncond-vp.pkl \\
        --num-steps 100 --eps 0.3 --methods rmc:1:4:0 rmc:1:6:1 d-grs:2-2-2:1 --out OUT
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics

import torch

ROOT = Path(__file__).resolve().parents[3]
from specdiff.generate import edm as script  # noqa: E402
from specdiff.generate.common import parse_with_generation_options  # noqa: E402
from specdiff.timing.trials import edm_image_trial as image_trial  # noqa: E402
from specdiff.timing import ForwardCounter, gpu_snapshot, save_report, summarize_trials
from specdiff.parallel import SplitVelocity, check_split  # noqa: E402
from specdiff.models.edm import build_velocity as build_edm_velocity
from specdiff.timing import time_call
from specdiff import BatchedSpeculativeSampler, DelayedDriftProposal, DraftTree, create_verifier  # noqa: E402
from specdiff.edm_checkout import default_edm_checkout  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, add_help=False)
    p.add_argument("--devices", nargs="+", required=True)
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--mode", choices=("probe", "full", "both"), default="both")
    p.add_argument("--probe-batches", type=int, nargs="+", default=[1, 2, 3, 4, 7, 11, 15, 31, 63])
    p.add_argument("--probe-repeats", type=int, default=20)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--order-seed", type=int, default=0)
    p.add_argument("--min-nodes-per-device", type=int, default=1)
    p.add_argument("--prefetch", default="nearest",
                   help="drift the next round reuses (none, parent, nearest); an method's "
                        "'@<prefetch>' suffix overrides it")
    p.add_argument("--single-gpu-methods", nargs="*", default=None,
                   help="method specs that also get a 1-GPU method (default: every method); "
                        "pass a subset to time the rest on all devices only")
    p.add_argument("--affinity", nargs="*", default=[],
                   help="CPU cores per device, e.g. cuda:0=24-47 cuda:2=0-23 (pin each process "
                        "next to its GPU's PCIe root); the entry for devices[0] pins the main process")
    p.add_argument("--rank-weights", type=Path, default=ROOT / "results" / "rank_weights.npz",
                   help="precomputed RASS rank-weight table; '' to solve lazily")
    bench, remaining = parse_with_generation_options(p, script)
    if str(bench.rank_weights) and bench.rank_weights.exists():
        from specdiff.verifiers.rass import preload_rank_weights
        print(f"rank weights: {preload_rank_weights(bench.rank_weights)} preloaded", flush=True)
    bench.rank_weights = str(bench.rank_weights)

    def cpus(spec):
        out = []
        for part in spec.split(","):
            lo, _, hi = part.partition("-")
            out.extend(range(int(lo), int(hi or lo) + 1))
        return out
    affinity = {k: cpus(v) for k, v in (a.split("=", 1) for a in bench.affinity)}
    if bench.devices[0] in affinity:
        import os
        os.sched_setaffinity(0, affinity[bench.devices[0]])
    args = script.parse_args(["--num-samples", "20", "--sample-batch", "1", 
                              "--device", bench.devices[0], *remaining])
    n_gpu = len(bench.devices)
    path = Path(args.out) / "runtime.json"
    if path.exists() and not args.overwrite:
        raise SystemExit(f"{path} exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {"schema": 1, "config": vars(args), "benchmark": vars(bench), "torch": torch.__version__,
              "num_gpus": n_gpu, "probe": [], "numerical_checks": [], "trials": [], "telemetry": [],
              "initial_gpu_snapshot": gpu_snapshot(),
              "timing_boundary": "initialization + all denoising endpoints + quantization + CPU image",
              "source_sha256": {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                                for f in (Path(__file__), ROOT / "src/specdiff/parallel.py")}}
    edm_repo = str(Path(args.edm_repo).expanduser() if args.edm_repo else default_edm_checkout())
    with torch.inference_mode():
        primary = script.build_denoiser(args)
        setting = script.build_setting(args, primary)
        labels = script.all_labels(script.resolve_label_mode(args, primary), args.num_samples,
                                   primary, args.seed)
        primary.benchmark_labels = labels
        setting.target.set_class_labels(None if labels is None else labels[:1].to(args.device))
        dispatch = SplitVelocity(
            primary.velocity, bench.devices, build_edm_velocity,
            (str(Path(args.network).resolve()), edm_repo), setting.state_shape,
            label_dim=primary.num_classes, max_nodes_per_device=512,
            min_nodes_per_device=bench.min_nodes_per_device, cpu_affinity=affinity)
        try:
            counter = ForwardCounter(dispatch)
            primary.velocity = counter
            dev = torch.device(args.device)
            gen = torch.Generator(device=dev).manual_seed(args.seed + 7)
            tab = setting.target._coefficients(dev, torch.float32)["sigma"]
            # ---- numerical agreement and per-call latency, 1 GPU vs split
            if bench.mode in ("probe", "both"):
                inputs = {}
                for b in bench.probe_batches:
                    x = torch.randn((b, *setting.state_shape), device=dev, generator=gen)
                    t = tab[torch.arange(1, b + 1, device=dev) % (setting.num_steps - 1)]
                    lab = setting.target.labels_for([0] * b)
                    inputs[b] = (x, t, lab)
                    report["numerical_checks"].append(check_split(dispatch, x, t, lab))
                save_report(path, report)
                order = random.Random(bench.order_seed)
                cells = [(b, s) for b in bench.probe_batches for s in (False, True)]
                for b, s in cells:          # warm-up
                    dispatch.split = s
                    for _ in range(3):
                        dispatch(*inputs[b])
                for rep in range(bench.probe_repeats):
                    order.shuffle(cells)
                    for b, s in cells:
                        dispatch.split = s
                        sec = time_call(dispatch, *inputs[b], repeats=1, sync=dispatch.synchronize)
                        report["probe"].append({"batch": b, "split": s, "repeat": rep, "seconds": sec})
                summ = {}
                for b in bench.probe_batches:
                    one = statistics.median(r["seconds"] for r in report["probe"] if r["batch"] == b and not r["split"])
                    many = statistics.median(r["seconds"] for r in report["probe"] if r["batch"] == b and r["split"])
                    summ[str(b)] = {"one_gpu_ms": 1000 * one, f"{n_gpu}_gpu_ms": 1000 * many, "speedup": one / many}
                    print(f"probe nodes={b:3d}  1 GPU {1000*one:7.2f} ms   {n_gpu} GPUs {1000*many:7.2f} ms   x{one/many:.2f}", flush=True)
                report["probe_summary"] = summ
                save_report(path, report)
            # ---- complete images
            if bench.mode in ("full", "both"):
                methods = {"standard": (False, None)}
                report["methods"] = {"standard": {"num_gpus": 1, "evaluated_budget": 1, "drafted_budget": 1}}
                for spec in bench.methods:
                    rule, tree, leaves = parse_method(spec)
                    prefetch = spec.split("@")[1] if "@" in spec else bench.prefetch
                    name = f"{rule.replace('-', '')}_{spec.split('@')[0].split(':', 1)[1].replace(':', '_')}"
                    if prefetch != "nearest":
                        name += f"_{prefetch}"
                    splits = (False, True) if (bench.single_gpu_methods is None
                                               or spec in bench.single_gpu_methods) else (True,)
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

                def trial(name, image_id, seed):
                    split, sampler = methods[name]
                    dispatch.split = split
                    dispatch.reset()
                    row = image_trial(args, bench, setting, primary, counter, sampler, image_id, seed)
                    row.update(gpu_calls=list(dispatch.calls), gpu_nodes=list(dispatch.nodes))
                    return row

                for name in methods:
                    for i in range(bench.warmup):
                        trial(name, 0, args.seed + 10_000_000 + i)
                order = random.Random(bench.order_seed)
                for rep in range(bench.repeats):
                    for image_id in range(args.num_samples):
                        names = list(methods)
                        order.shuffle(names)
                        snap = {"repeat": rep, "image_id": image_id, "order": names, "before": gpu_snapshot()}
                        report["telemetry"].append(snap)
                        for name in names:
                            seed = args.seed + image_id + 100_003 * rep
                            row = {"method": name, "prompt_id": image_id, "repeat": rep, "seed": seed}
                            row.update(trial(name, image_id, seed))
                            row["status"] = "ok"
                            report["trials"].append(row)
                            print(f"{name} image={image_id} rep={rep} {row['generation_seconds']:.3f}s "
                                  f"calls={row['target_calls']}", flush=True)
                        snap["after"] = gpu_snapshot()
                        save_report(path, report)
                report["summary"] = summarize_trials(report["trials"])
                save_report(path, report)
        finally:
            dispatch.close()
    print(json.dumps({"probe": report.get("probe_summary"), "output": str(path)}, indent=1))


if __name__ == "__main__":
    main()
