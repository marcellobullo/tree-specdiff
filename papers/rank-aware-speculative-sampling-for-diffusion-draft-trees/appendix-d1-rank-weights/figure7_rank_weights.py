"""Figure 7: the optimized rank weights of Algorithm 3 against the normalized gap δ.

For K = 4 and K = 8, draws the weight ω*_r of every rank r (r = K is the
highest rank) for δ = 0.05, 0.10, ..., 8, as returned by
`specdiff.verifiers.rass.rank_weights(delta, K)`. Writes `rank-weights-vs-delta.pdf`
and `.png`, and the weights to `rank-weights-vs-delta.csv`.

    python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-d1-rank-weights/figure7_rank_weights.py
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from specdiff.verifiers.rass import rank_weights

KS = (4, 8)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("results/rass/appendix-d1-rank-weights"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    deltas = np.linspace(0.05, 8.0, 160)
    weights = {}
    for k in KS:
        w = np.array([rank_weights(d, k) for d in deltas], float)
        weights[k] = w / w.sum(1, keepdims=True)

    columns = [deltas] + [weights[k][:, r] for k in KS for r in range(k)]
    header = "delta," + ",".join(f"K{k}_r{r + 1}" for k in KS for r in range(k))
    np.savetxt(a.out / "rank-weights-vs-delta.csv", np.column_stack(columns), delimiter=",",
               fmt="%.6f", header=header, comments="")

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "legend.fontsize": 7.5})
    fig, axes = plt.subplots(1, len(KS), figsize=(6.6, 2.3))
    for ax, k in zip(axes, KS):
        for r in range(k):
            ax.plot(deltas, weights[k][:, r], lw=1.3, label=f"$r={r + 1}$",
                    color=plt.cm.viridis(r / max(k - 1, 1)))
        ax.set_xlabel(r"normalized mean gap $\delta$")
        ax.set_ylabel(r"$\omega^\star_r$")
        ax.set_title(f"Optimized rank weights, $K={k}$")
        ax.set_xlim(0, 8)
        ax.set_ylim(0, 1.02)
        ax.legend(ncol=2 if k > 4 else 1, frameon=False, fontsize=6.5)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(a.out / f"rank-weights-vs-delta.{suffix}", dpi=200)
    for k in KS:
        top = deltas[np.argmax(weights[k][:, -1] > 0.999)]
        print(f"K = {k}: all weight on the top rank from delta = {top:.2f}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
