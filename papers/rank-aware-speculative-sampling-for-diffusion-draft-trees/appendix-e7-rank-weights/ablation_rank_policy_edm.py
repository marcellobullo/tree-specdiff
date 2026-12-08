"""Rank-weight ablation (NFE only) on an EDM checkpoint.

For each tree (K, L) the same images (same noise, labels and seed) run under
five methods: RASS with the LP weights, the top-rank weights and uniform
weights, D-GRS on the same tree, and RMC on the chain with the same drafted
budget. Every method evaluates the leaves, as the runtime tables do.

The delta of every verified node is logged with K and the outcome, so the
methods can be compared where their weights differ.

    python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e7-rank-weights/ablation_rank_policy_edm.py --trees 2:3 3:4 \
        --network edm/edm-cifar10-32x32-cond-vp.pkl --eps 0.6 --labels auto \
        --num-samples 100 --device cuda:0 --out results/ablation/x
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[3]
from specdiff.generate import edm as script  # noqa: E402
from specdiff.models import edm as pixel  # noqa: E402
from specdiff import BatchedSpeculativeSampler, DelayedDriftProposal, DraftTree, create_verifier  # noqa: E402

METHODS = ("rass@optimized", "rass@max", "rass@uniform", "d-grs", "rmc")


def logged(verifier, log):
    """Wrap the scalar tree rule so each verified node appends (K, delta, accepted)."""
    inner = verifier.tree_decision

    def tree_decision(delta, s_hats, draws, tol):
        out = inner(delta, s_hats, draws, tol)
        log.append((len(s_hats), float(delta), out[0] is not None))
        return out
    verifier.tree_decision = tree_decision
    return verifier


def build_method(method, k, depth):
    rule, _, policy = method.partition("@")
    uniform = DraftTree.uniform(k, depth)
    tree = DraftTree.chain(uniform.budget) if rule == "rmc" else uniform
    verifier = create_verifier(rule, **({"rank_policy": policy} if policy else {}))
    return tree, verifier


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trees", nargs="+", required=True, help="K:L, e.g. 2:3 4:4")
    p.add_argument("--methods", nargs="+", default=list(METHODS))
    p.add_argument("--chunk", type=int, default=50, help="images per batched call")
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
    with torch.inference_mode():
        denoiser = script.build_denoiser(args)
        setting = script.build_setting(args, denoiser)
        labels = script.all_labels(script.resolve_label_mode(args, denoiser), n, denoiser, args.seed)
        lo = setting.target.step_offset
        endpoints = lo + setting.total_steps - (lo + setting.num_steps)
        for spec in bench.trees:
            k, depth = map(int, spec.split(":"))
            result = out / f"K{k}_L{depth}.json"
            if result.exists():
                print(f"skip {result} (exists)", flush=True)
                continue
            rows, deltas = [], {}
            for method in bench.methods:
                tree, verifier = build_method(method, k, depth)
                log = []
                sampler = BatchedSpeculativeSampler(
                    setting.target, DelayedDriftProposal(setting.target), setting.schedule,
                    tree, logged(verifier, log), num_steps=setting.num_steps,
                    prefetch="nearest", evaluate_leaves=True)
                calls, t0 = [], time.perf_counter()
                for c0 in range(0, n, bench.chunk):
                    c1 = min(n, c0 + bench.chunk)
                    setting.target.set_class_labels(None if labels is None else labels[c0:c1].to(device))
                    gen = torch.Generator(device=device).manual_seed(args.seed + c0)
                    init = torch.randn((c1 - c0, *setting.state_shape), generator=gen, device=device)
                    y = pixel.euler_steps(setting.target, init, range(lo), gen)
                    res = sampler.sample(y, rng=gen, record=False)
                    calls += [c + endpoints for c in res.target_calls_per_trajectory]
                torch.cuda.synchronize(device)
                dt = time.perf_counter() - t0
                if not log:
                    raise RuntimeError(f"{method}: no node went through tree_decision; delta log is empty")
                speed = [setting.total_steps / c for c in calls]
                row = dict(method=method, K=k, L=depth, drafted_budget=tree.budget,
                           mean_calls=float(np.mean(calls)), nfe_speedup=float(np.mean(speed)),
                           se=float(np.std(speed, ddof=1) / np.sqrt(len(speed))),
                           seconds=dt, nodes_verified=len(log),
                           peak_gib=torch.cuda.max_memory_allocated(device) / 2**30, per_image_calls=calls)
                rows.append(row)
                d = np.array(log, dtype=np.float64).reshape(-1, 3)
                key = method.replace("@", "_").replace("-", "")
                deltas[f"{key}_K"] = d[:, 0].astype(np.int16)
                deltas[f"{key}_delta"] = d[:, 1].astype(np.float32)
                deltas[f"{key}_accepted"] = d[:, 2].astype(bool)
                print(json.dumps({k_: v for k_, v in row.items() if k_ != "per_image_calls"}), flush=True)
            np.savez_compressed(out / f"K{k}_L{depth}_deltas.npz", **deltas)
            result.write_text(json.dumps({"config": vars(args), "tree": spec, "rows": rows}, indent=1))



if __name__ == "__main__":
    main()
