"""Rank-weight ablation (NFE only) on SD3.5, one GPU, one image at a time.

Same seeds as benchmark_sd3_multi_gpu.py (seed + prompt id, conditioning from
the prompt cache), so the methods pair with results/runtime/sd3_rass/sd3_512.
No VAE decode, no timing protocol. Every method evaluates the leaves and logs
(K, delta, accepted) for every verified node.

    python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e7-rank-weights/ablation_rank_policy_sd3.py --trees 2:2 6:3 \
        --methods rass@max rass@uniform --device cuda:0 \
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
from ablation_rank_policy_edm import build_method, logged  # noqa: E402
from specdiff import BatchedSpeculativeSampler, DelayedDriftProposal  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trees", nargs="+", required=True, help="K:L")
    p.add_argument("--methods", nargs="+", default=["rass@max", "rass@uniform"])
    p.add_argument("--device", required=True)
    p.add_argument("--prompt-range", default=None, help="a:b, prompts a..b-1 (default all)")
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
    tag = f"_p{first}-{stop}" if bench.prompt_range else ""
    with torch.inference_mode():
        den = script.build_denoiser(args)
        setting = script.build_setting(args, den)
        for spec in bench.trees:
            k, depth = map(int, spec.split(":"))
            for method in bench.methods:
                result = out / f"K{k}_L{depth}_{method.replace('@', '_')}{tag}.json"
                if result.exists():
                    print(f"skip {result} (exists)", flush=True)
                    continue
                tree, verifier = build_method(method, k, depth)
                log, calls, per_traj = [], [], []
                sampler = BatchedSpeculativeSampler(
                    setting.target, DelayedDriftProposal(setting.target), setting.schedule,
                    tree, logged(verifier, log), num_steps=setting.num_steps,
                    prefetch="nearest", evaluate_leaves=True)
                t0 = time.perf_counter()
                for pid in range(first, stop):
                    den.set_prompt_batch([pid])
                    gen = torch.Generator(device=device).manual_seed(args.seed + pid)
                    init = torch.randn((1, *setting.state_shape), generator=gen,
                                       device=device, dtype=torch.float32)
                    res = sampler.sample(init, rng=gen, record=False)
                    if not torch.isfinite(res.samples).all().item():
                        raise RuntimeError(f"{method} prompt {pid}: non-finite latents")
                    calls.append(int(setting.target.num_calls))
                    per_traj.append(int(res.target_calls_per_trajectory[0]))
                    if pid % 10 == 9:
                        print(f"{spec} {method} prompt {pid} calls {calls[-1]} "
                              f"{time.perf_counter() - t0:.0f}s", flush=True)
                if not log:
                    raise RuntimeError(f"{method}: delta log is empty")
                speed = [setting.num_steps / c for c in calls]
                row = dict(method=method, K=k, L=depth, drafted_budget=tree.budget,
                           mean_calls=float(np.mean(calls)), nfe_speedup=float(np.mean(speed)),
                           se=float(np.std(speed, ddof=1) / np.sqrt(len(speed))),
                           seconds=time.perf_counter() - t0, nodes_verified=len(log),
                           peak_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                           prompts=[first, stop], seeds=[args.seed + i for i in range(first, stop)],
                           target_calls=calls, per_trajectory_calls=per_traj)
                d = np.array(log, dtype=np.float64).reshape(-1, 3)
                np.savez_compressed(out / f"K{k}_L{depth}_{method.replace('@', '_')}{tag}_deltas.npz",
                                    K=d[:, 0].astype(np.int16), delta=d[:, 1].astype(np.float32),
                                    accepted=d[:, 2].astype(bool))
                result.write_text(json.dumps({"config": vars(args), "row": row}, indent=1))
                print(json.dumps({k_: v for k_, v in row.items()
                                  if k_ not in ("target_calls", "per_trajectory_calls", "seeds")}), flush=True)


if __name__ == "__main__":
    main()
