"""Figure 3, top: per-node acceptance against the normalized gap δ.

For K in {2, 4, 8} and δ = 0, 0.1, ..., 4, writes the acceptance of RASS with
the optimized rank weights (Algorithm 3, `specdiff.verifiers.rass.rank_weights`),
of D-GRS, and the list-coupling upper bound α_K^up(δ) to `acceptance-data.csv`
(the file that `pgfplots/acceptance.tex` draws), and a matplotlib preview
`figure3-acceptance.pdf`.

    python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/section-4-acceptance/figure3_acceptance.py
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from gaussian_acceptance import dgrs_acceptance, rass_acceptance, upper_bound
from specdiff.verifiers.rass import rank_weights

KS = (2, 4, 8)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("results/rass/section-4-acceptance"))
    p.add_argument("--delta-max", type=float, default=4.0)
    p.add_argument("--delta-step", type=float, default=0.1)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    deltas = np.round(np.arange(0, a.delta_max + a.delta_step / 2, a.delta_step), 10)
    rows = []
    for d in deltas:
        row = {"delta": float(d)}
        for k in KS:
            row[f"rass_k{k}"] = rass_acceptance(d, rank_weights(d, k)) if d > 0 else 1.0
            row[f"upper_bound_k{k}"] = upper_bound(d, k)
            row[f"dgrs_k{k}"] = dgrs_acceptance(d, k)
        rows.append(row)
    path = a.out / "acceptance-data.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", path)
    for k in KS:
        gain = [r[f"rass_k{k}"] - r[f"dgrs_k{k}"] for r in rows if r["delta"] > 0]
        print(f"K = {k}: RASS - D-GRS between {min(gain):.4f} and {max(gain):.4f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, len(KS), figsize=(7.0, 2.1), sharey=True, layout="constrained")
    for ax, k in zip(axes, KS):
        ax.plot(deltas, [r[f"rass_k{k}"] for r in rows], color="#FF7F0E", label="RASS")
        ax.plot(deltas, [r[f"dgrs_k{k}"] for r in rows], "--", color="#1F77B4", label="D-GRS")
        ax.plot(deltas, [r[f"upper_bound_k{k}"] for r in rows], color="k", lw=0.8,
                label=r"$\alpha_K^{\mathrm{up}}(\delta)$")
        ax.set_title(f"$K={k}$")
        ax.set_xlabel(r"Mean displacement $\delta$")
        ax.set_xlim(0, a.delta_max)
        ax.set_ylim(0, 1.025)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Acceptance probability")
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.savefig(a.out / "figure3-acceptance.pdf")
    print("wrote", a.out / "figure3-acceptance.pdf")


if __name__ == "__main__":
    main()
