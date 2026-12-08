"""Precompute RASS rank weights for every 3-digit delta, so timed runs solve no LP.

    python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-d1-rank-weights/precompute.py --ks 2 3 4 --out results/rank_weights.npz

The weights depend only on (round_3(delta), K), not on the model or the data;
this is the cache RASS fills lazily, written once. Load it with
``specdiff.verifiers.rass.preload_rank_weights``.
"""
import argparse
import time
from pathlib import Path
from specdiff.verifiers.rass import save_rank_weights  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ks", type=int, nargs="+", default=[2, 3, 4])
    p.add_argument("--out", type=Path, default=Path("results/rank_weights.npz"))
    p.add_argument("--processes", type=int, default=8)
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    n = save_rank_weights(a.out, a.ks, a.processes)
    print(f"{n} linear programs in {time.perf_counter() - t:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
