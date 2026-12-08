"""Cache-policy ablation (NFE only) on SD3.5, one GPU, one prompt at a time.

Seeds, prompts and conditioning are those of ablation_rank_policy_sd3.py, so the
methods pair with results/ablation_rank/sd3_512. Parent methods default to
evaluate_leaves=False (the leaf evaluations are never read under parent).

Writes <out>/<method>_<policy>_p<a>-<b>.json, ..._nodes.npz and ..._rounds.npz
(same fields as ablation_cache_edm.py).

    python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e6-trajectory/ablation_cache_sd3.py --tree 6:2 \
        --methods rass@optimized:parent --prompt-range 0:25 --device cuda:0 \
        --network stabilityai/stable-diffusion-3.5-medium --prompts PROMPTS \
        --prompt-cache CACHE --num-samples 100 --num-steps 50 --eps 0.8 --shift 3 \
        --guidance-scale 7 --resolution-px 512 --dtype bfloat16 --out OUT
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[3]
from specdiff.generate import sd3 as script  # noqa: E402
from cache_ablation_common import (  # noqa: E402
    NodeLog, check_consistency, make_sampler, round_arrays, round_rows)
from specdiff import DelayedDriftProposal  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tree", required=True, help="K:L")
    p.add_argument("--methods", nargs="+", required=True, help="rule[@policy]:prefetch")
    p.add_argument("--device", required=True)
    p.add_argument("--prompt-range", default=None, help="a:b, prompts a..b-1 (default all)")
    p.add_argument("--leaves-under-parent", action="store_true")
    p.add_argument("--tag", default="")
    p.add_argument("--rank-weights", default=str(ROOT / "results" / "rank_weights.npz"))
    bench, remaining = p.parse_known_args()
    args = script.parse_args(["--sample-batch", "1", "--encode-batch", "1", "--decode-batch", "1",
                              "--device", bench.device, *remaining])
    if Path(bench.rank_weights).exists():
        from specdiff.verifiers.rass import preload_rank_weights
        print(f"rank weights: {preload_rank_weights(bench.rank_weights)} preloaded", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    first, stop = (map(int, bench.prompt_range.split(":")) if bench.prompt_range
                   else (0, args.num_samples))
    k, depth = map(int, bench.tree.split(":"))
    with torch.inference_mode():
        den = script.build_denoiser(args)
        setting = script.build_setting(args, den)
        N = setting.num_steps
        for method in bench.methods:
            rule, policy = method.rsplit(":", 1)
            key = rule.replace("@", "_").replace("-", "")
            stem = out / f"{key}_{policy}_p{first}-{stop}{bench.tag}"
            if Path(f"{stem}.json").exists():
                print(f"skip {stem}.json (exists)", flush=True)
                continue
            leaves = policy != "parent" or bench.leaves_under_parent
            log = NodeLog()
            sampler, meta = make_sampler(setting, DelayedDriftProposal(setting.target), rule,
                                         k, depth, policy, leaves, log)
            calls, per_traj, states, rounds_per, rrows, per_round = [], [], [], [], [], []
            drafted = evaluated = 0
            t0 = time.perf_counter()
            for pid in range(first, stop):
                den.set_prompt_batch([pid])
                gen = torch.Generator(device=device).manual_seed(args.seed + pid)
                init = torch.randn((1, *setting.state_shape), generator=gen,
                                   device=device, dtype=torch.float32)
                log.offset = pid
                res = sampler.sample(init, rng=gen, record=True)
                if not torch.isfinite(res.samples).all().item():
                    raise RuntimeError(f"{method} prompt {pid}: non-finite latents")
                calls.append(int(setting.target.num_calls))
                per_traj.append(int(res.target_calls_per_trajectory[0]))
                states.append(int(res.target_states_per_trajectory[0]))
                rounds_per.append(int(res.rounds_per_trajectory[0]))
                rr, pr = round_rows(res, pid, lambda s: min(sampler.tree.depth, N - s))
                rrows += rr
                per_round += pr
                drafted += res.drafted_states
                evaluated += res.target_states_evaluated
                if pid % 5 == 4:
                    print(f"{method} prompt {pid} calls {calls[-1]} {time.perf_counter() - t0:.0f}s", flush=True)
            nodes, rounds = log.arrays(), round_arrays(rrows)
            check_consistency(nodes, rounds, N)
            speed = [N / c for c in calls]
            row = dict(method=method, **meta, prompts=[first, stop],
                       seeds=[args.seed + i for i in range(first, stop)],
                       mean_calls=float(np.mean(calls)), nfe_speedup=float(np.mean(speed)),
                       se=float(np.std(speed, ddof=1) / np.sqrt(len(speed))) if len(speed) > 1 else None,
                       seconds=time.perf_counter() - t0, nodes_verified=len(nodes["step"]),
                       drafted_states=int(drafted), target_states_evaluated=int(evaluated),
                       peak_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                       target_calls=calls, per_trajectory_calls=per_traj, per_image_states=states,
                       per_image_rounds=rounds_per, num_steps=N,
                       per_round=dict(zip(("active", "drafted", "target_calls", "target_states"),
                                          map(list, zip(*per_round)))))
            np.savez_compressed(f"{stem}_nodes.npz", **nodes)
            np.savez_compressed(f"{stem}_rounds.npz", **rounds)
            Path(f"{stem}.json").write_text(json.dumps({"config": vars(args), "row": row}, indent=1))
            print(json.dumps({a: b for a, b in row.items()
                              if a not in ("target_calls", "per_trajectory_calls", "seeds")
                              and not a.startswith("per_")}), flush=True)


if __name__ == "__main__":
    main()
