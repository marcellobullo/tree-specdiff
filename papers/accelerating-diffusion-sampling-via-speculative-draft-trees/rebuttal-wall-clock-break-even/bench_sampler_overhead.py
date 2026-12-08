"""Per-round sampler overhead (everything except network calls), one GPU.

Runs complete speculative samplings with the real EDM network, timing each network
call with syncs on both sides. Overhead per round = (total - network time) / rounds.
--cprofile prints the top Python functions by cumulative time outside the network;
--syncs counts host<->device synchronisations per round with the torch profiler.
"""
import argparse
import cProfile
import io
import pstats
import statistics
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
from specdiff.generate import edm as script  # noqa: E402
from specdiff.generate.common import parse_with_generation_options  # noqa: E402
from specdiff.timing import parse_method  # noqa: E402
from specdiff import BatchedSpeculativeSampler, DelayedDriftProposal, create_verifier  # noqa: E402


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--methods", nargs="+", default=["d-grs:2:3:1", "rmc:1:14:1"])
    p.add_argument("--images", type=int, default=5)
    p.add_argument("--cprofile", action="store_true")
    p.add_argument("--sort", default="tottime")
    p.add_argument("--syncs", action="store_true")
    p.add_argument("--stub", action="store_true", help="replace the network by x*0.5 (sampler-only profile)")
    p.add_argument("--rank-weights", type=Path, default=ROOT / "results" / "rank_weights.npz",
                   help="precomputed RASS rank-weight table; '' to solve lazily")
    bench, remaining = parse_with_generation_options(p, script)
    if str(bench.rank_weights) and bench.rank_weights.exists():
        from specdiff.verifiers.rass import preload_rank_weights
        print(f"rank weights: {preload_rank_weights(bench.rank_weights)} preloaded", flush=True)
    bench.rank_weights = str(bench.rank_weights)
    args = script.parse_args(["--num-samples", "1", "--out", "/tmp/unused", *remaining])
    with torch.inference_mode():
        den = script.build_denoiser(args)
        st = script.build_setting(args, den)
        labels = script.all_labels(script.resolve_label_mode(args, den), 1, den, args.seed)
        st.target.set_class_labels(None if labels is None else labels.to(args.device))
        dev = torch.device(args.device)
        net_time = [0.0]
        original = (lambda x, t, lab=None: x * 0.5) if bench.stub else den.velocity

        def timed(x, t, lab=None):
            torch.cuda.synchronize(dev)
            a = time.perf_counter()
            out = original(x, t, lab)
            torch.cuda.synchronize(dev)
            net_time[0] += time.perf_counter() - a
            return out
        den.velocity = timed
        for spec in bench.methods:
            rule, tree, leaves = parse_method(spec)
            sampler = BatchedSpeculativeSampler(st.target, DelayedDriftProposal(st.target), st.schedule,
                                                tree, create_verifier(rule), num_steps=st.num_steps,
                                                prefetch="nearest", evaluate_leaves=leaves)
            per_round, rounds_all = [], []
            prof = cProfile.Profile() if bench.cprofile else None
            bench_sort = bench.sort
            for i in range(bench.images + 1):
                gen = torch.Generator(device=dev).manual_seed(args.seed + i)
                y = torch.randn((1, *st.state_shape), generator=gen, device=dev)
                net_time[0] = 0.0
                torch.cuda.synchronize(dev)
                a = time.perf_counter()
                if prof is not None and i > 0:
                    prof.enable()
                res = sampler.sample(y, rng=gen, record=False)
                if prof is not None and i > 0:
                    prof.disable()
                torch.cuda.synchronize(dev)
                total = time.perf_counter() - a
                if i > 0:
                    per_round.append(1000 * (total - net_time[0]) / res.target_calls)
                    rounds_all.append(res.target_calls)
            print(f"{spec:14s} sampler overhead per round: median {statistics.median(per_round):.2f} ms "
                  f"(rounds/image {statistics.mean(rounds_all):.1f})", flush=True)
            if prof is not None:
                s = io.StringIO()
                pstats.Stats(prof, stream=s).sort_stats(bench_sort).print_stats(28)
                print(s.getvalue()[-4500:])
            if bench.syncs:
                gen = torch.Generator(device=dev).manual_seed(args.seed + 99)
                y = torch.randn((1, *st.state_shape), generator=gen, device=dev)
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as tp:
                    res = sampler.sample(y, rng=gen, record=False)
                ka = {e.key: e.count for e in tp.key_averages()}
                n = res.target_calls
                print(f"  per round: cudaStreamSynchronize {ka.get('cudaStreamSynchronize', 0) / n:.1f}, "
                      f"cudaMemcpyAsync {ka.get('cudaMemcpyAsync', 0) / n:.1f}, "
                      f"aten::item/_local_scalar_dense {ka.get('aten::_local_scalar_dense', 0) / n:.1f}, "
                      f"kernel launches {ka.get('cudaLaunchKernel', 0) / n:.0f}", flush=True)


if __name__ == "__main__":
    main()
