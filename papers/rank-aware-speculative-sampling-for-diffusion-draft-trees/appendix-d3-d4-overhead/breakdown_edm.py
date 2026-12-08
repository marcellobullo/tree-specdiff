"""RASS overhead breakdown on EDM (CIFAR-10 / FFHQ), verification split across N GPUs.

Same model, dispatcher and per-image trial as benchmark_edm_multi_gpu.py (the paper's
4-GPU wall-clock protocol); the phase timers of breakdown_phases.py are installed
around every trial. Methods per K:L config: RASS (table preloaded), RASS (empty weight
cache every image), D-GRS, RMC at the matched budget. Resumable.

    CUDA_VISIBLE_DEVICES=0,1,2,3 python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-d3-d4-overhead/breakdown_edm.py \\
        --devices cuda:0 cuda:1 cuda:2 cuda:3 --affinity cuda:0=0-5 ... \\
        --configs 2:5 4:4 --network edm/edm-cifar10-32x32-cond-vp.pkl --num-steps 100 \\
        --eps 0.3 --labels auto --num-samples 50 --out OUT
"""
import argparse
import json
import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
from specdiff.generate import edm as script  # noqa: E402
from specdiff.generate.common import parse_with_generation_options  # noqa: E402
from specdiff.timing import phases as bp  # noqa: E402
from specdiff.timing import parse_method  # noqa: E402
from specdiff.timing.trials import edm_image_trial as image_trial  # noqa: E402
from specdiff.timing import ForwardCounter, gpu_snapshot, save_report  # noqa: E402
from specdiff.parallel import SplitVelocity  # noqa: E402
from specdiff.models.edm import build_velocity as build_edm_velocity  # noqa: E402
from specdiff import BatchedSpeculativeSampler, DelayedDriftProposal, create_verifier  # noqa: E402
from specdiff.edm_checkout import default_edm_checkout  # noqa: E402
import specdiff.verifiers.rass as rass_mod  # noqa: E402


def cpus(spec):
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, add_help=False)
    p.add_argument("--devices", nargs="+", required=True)
    p.add_argument("--affinity", nargs="*", default=[])
    p.add_argument("--configs", nargs="+", default=["2:5", "4:4"])
    p.add_argument("--rank-weights", type=Path, default=ROOT / "results" / "rank_weights.npz")
    bench, remaining = parse_with_generation_options(p, script)
    if str(bench.rank_weights) and bench.rank_weights.exists():
        print(f"rank weights: {rass_mod.preload_rank_weights(bench.rank_weights)} preloaded", flush=True)
    bench.rank_weights = str(bench.rank_weights)
    affinity = {k: cpus(v) for k, v in (x.split("=", 1) for x in bench.affinity)}
    if bench.devices[0] in affinity:
        os.sched_setaffinity(0, affinity[bench.devices[0]])
    args = script.parse_args(["--sample-batch", "1", "--device", bench.devices[0],
                              *remaining])
    path = Path(args.out) / "breakdown.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        rep = json.loads(path.read_text())
        print(f"resume {path}: {len(rep['trials'])} trials", flush=True)
    else:
        rep = {"schema": 1, "stage": "breakdown", "config": vars(args), "benchmark": vars(bench),
               "torch": torch.__version__, "num_gpus": len(bench.devices),
               "initial_gpu_snapshot": gpu_snapshot(), "trials": [],
               "timing_boundary": "initialization + all denoising endpoints + quantization + CPU image; "
                                  "phase timers synchronise the GPU (slower than untimed trials)"}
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
            label_dim=primary.num_classes, max_nodes_per_device=512, cpu_affinity=affinity)
        try:
            counter = ForwardCounter(dispatch)
            primary.velocity = counter
            dispatch.split = True

            def make_sampler(spec):
                rule, tree, leaves = parse_method(spec)
                s = BatchedSpeculativeSampler(setting.target, DelayedDriftProposal(setting.target),
                                              setting.schedule, tree, create_verifier(rule),
                                              num_steps=setting.num_steps, prefetch="nearest",
                                              evaluate_leaves=leaves)
                return s, dict(rule=rule, prefetch="nearest", evaluate_leaves=leaves,
                               drafted_budget=tree.budget, tree_depth=tree.depth,
                               evaluated_budget=tree.verification_budget(evaluate_leaves=leaves),
                               num_gpus=len(bench.devices))

            def trial(sampler, image, seed):
                dispatch.reset()
                row = image_trial(args, bench, setting, primary, counter, sampler, image, seed)
                row.update(gpu_calls=list(dispatch.calls), gpu_nodes=list(dispatch.nodes))
                return row

            bp.run_breakdown(rep, lambda r: save_report(path, r), bp.breakdown_methods(bench.configs),
                             list(range(args.num_samples)), make_sampler, trial, setting.target,
                             torch.device(args.device), args.seed, args.seed + 10_000_000)
            rep["final_gpu_snapshot"] = gpu_snapshot()
            save_report(path, rep)
        finally:
            dispatch.close()


if __name__ == "__main__":
    main()
