"""Cache-policy ablation (NFE only) on an EDM checkpoint.

One method = verifier x prefetch policy on one tree. Images, labels, noise, seeds
and chunking are those of ablation_rank_policy_edm.py, so the methods pair with
results/ablation_rank. Under "parent" the leaf evaluations are never read
(Appendix E.1, choice 3 always), so parent methods default to evaluate_leaves=False:
same calls, smaller batch.

Writes <out>/<method>_<policy>.json (per-image calls, states, rounds, effective
settings), <method>_<policy>_nodes.npz (image, step, level, K, delta, accepted,
fast) and <method>_<policy>_rounds.npz (image, start, committed, depth, rejected,
lookahead).

    python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e6-trajectory/ablation_cache_edm.py --tree 2:5 \
        --methods rass@optimized:parent d-grs:parent rmc:parent \
        --network edm/edm-cifar10-32x32-cond-vp.pkl --eps 0.3 --labels auto \
        --num-steps 100 --num-samples 100 --device cuda:0 --out OUT
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[3]
from specdiff.generate import edm as script  # noqa: E402
from specdiff.models import edm as pixel  # noqa: E402
from cache_ablation_common import (  # noqa: E402
    NodeLog, check_consistency, make_sampler, round_arrays, round_rows)
from specdiff import DelayedDriftProposal  # noqa: E402


def method_name(method):
    rule, policy = method.rsplit(":", 1)
    return rule.replace("@", "_").replace("-", ""), policy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tree", required=True, help="K:L")
    p.add_argument("--methods", nargs="+", required=True, help="rule[@policy]:prefetch")
    p.add_argument("--chunk", type=int, default=50)
    p.add_argument("--images", default=None, help="a:b, images a..b-1 (default all)")
    p.add_argument("--leaves-under-parent", action="store_true",
                   help="evaluate the leaves under prefetch=parent too (check only)")
    p.add_argument("--tag", default="")
    p.add_argument("--rank-weights", default=str(ROOT / "results" / "rank_weights.npz"))
    bench, remaining = p.parse_known_args()
    args = script.parse_args([*remaining])
    if Path(bench.rank_weights).exists():
        from specdiff.verifiers.rass import preload_rank_weights
        print(f"rank weights: {preload_rank_weights(bench.rank_weights)} preloaded", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    n = args.num_samples
    first, stop = map(int, bench.images.split(":")) if bench.images else (0, n)
    k, depth = map(int, bench.tree.split(":"))
    with torch.inference_mode():
        denoiser = script.build_denoiser(args)
        setting = script.build_setting(args, denoiser)
        labels = script.all_labels(script.resolve_label_mode(args, denoiser), n, denoiser, args.seed)
        lo = setting.target.step_offset
        endpoints = lo + setting.total_steps - (lo + setting.num_steps)
        N = setting.num_steps
        for method in bench.methods:
            rule, policy = method.rsplit(":", 1)
            key, _ = method_name(method)
            stem = out / f"{key}_{policy}{bench.tag}"
            if stem.with_suffix(".json").exists():
                print(f"skip {stem}.json (exists)", flush=True)
                continue
            leaves = policy != "parent" or bench.leaves_under_parent
            log = NodeLog()
            sampler, meta = make_sampler(setting, DelayedDriftProposal(setting.target), rule,
                                         k, depth, policy, leaves, log)
            calls, states, rounds_per, rrows, per_round = [], [], [], [], []
            drafted = evaluated = 0
            t0 = time.perf_counter()
            for c0 in range(0, n, bench.chunk):     # same chunks and seeds as the rank ablation
                c1 = min(n, c0 + bench.chunk)
                if c1 <= first or c0 >= stop:
                    continue
                if c0 < first or c1 > stop:
                    raise ValueError("--images must align with --chunk")
                setting.target.set_class_labels(None if labels is None else labels[c0:c1].to(device))
                gen = torch.Generator(device=device).manual_seed(args.seed + c0)
                init = torch.randn((c1 - c0, *setting.state_shape), generator=gen, device=device)
                y = pixel.euler_steps(setting.target, init, range(lo), gen)
                log.offset = c0
                res = sampler.sample(y, rng=gen, record=True)
                calls += [c + endpoints for c in res.target_calls_per_trajectory]
                states += list(res.target_states_per_trajectory)
                rounds_per += list(res.rounds_per_trajectory)
                rr, pr = round_rows(res, c0, lambda s: min(sampler.tree.depth, N - s))
                rrows += rr
                per_round += pr
                drafted += res.drafted_states
                evaluated += res.target_states_evaluated
            torch.cuda.synchronize(device)
            nodes, rounds = log.arrays(), round_arrays(rrows)
            check_consistency(nodes, rounds, N)
            speed = [setting.total_steps / c for c in calls]
            row = dict(method=method, **meta, images=[first, stop], chunk=bench.chunk,
                       mean_calls=float(np.mean(calls)), nfe_speedup=float(np.mean(speed)),
                       se=float(np.std(speed, ddof=1) / np.sqrt(len(speed))),
                       seconds=time.perf_counter() - t0, nodes_verified=len(nodes["step"]),
                       drafted_states=int(drafted), target_states_evaluated=int(evaluated),
                       peak_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                       per_image_calls=calls, per_image_states=states,
                       per_image_rounds=rounds_per, endpoints=endpoints, num_steps=N,
                       total_steps=setting.total_steps,
                       per_round=dict(zip(("active", "drafted", "target_calls", "target_states"),
                                          map(list, zip(*per_round)))))
            np.savez_compressed(f"{stem}_nodes.npz", **nodes)
            np.savez_compressed(f"{stem}_rounds.npz", **rounds)
            stem.with_suffix(".json").write_text(json.dumps({"config": vars(args), "row": row}, indent=1))
            print(json.dumps({a: b for a, b in row.items() if not a.startswith("per_")}), flush=True)


if __name__ == "__main__":
    main()
