"""Figures for the rank-weight ablation (results/ablation_rank).

gain.{png,pdf} (gain_e<eps> for each eps): paired NFE speed-up gain of RASS with LP weights over top-rank and
    uniform weights, one panel per dataset, 95% intervals over 100 images.
gain_all_eps.{png,pdf}: CIFAR-10 / FFHQ rows, one column per eps.
mechanism.{png,pdf} (mechanism_e<eps>): LP weight on the top rank against delta (top), and the
    distribution of delta at the verified nodes of each dataset (below).

    python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e7-rank-weights/plot_ablation_rank.py [--eps 0.3]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
from summarize_ablation_rank import edm_tables, sd3_tables  # noqa: E402

AB = ROOT / "results" / "ablation_rank"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
TOP, UNIF = "#2a78d6", "#eb6834"   # categorical slots 1 and 2 (validated)
K_SHADES = {2: "#9ec5f0", 3: "#5d9ee6", 4: "#2a78d6", 6: "#174a8a"}  # one hue, light to dark


def style():
    plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
                         "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
                         "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False})


def gain(total, lp, other):
    d = total / lp - total / other
    base = (total / other).mean()
    return 100 * d.mean() / base, 100 * 1.96 * d.std(ddof=1) / np.sqrt(len(d)) / base


def tree_label(t):
    k, l = t.split("_")
    return rf"${k[1:]}\times{l[1:]}$"


ORDER_EDM = ["K2_L3", "K2_L5", "K3_L4", "K4_L4"]
ORDER_SD3 = ["K2_L2", "K3_L2", "K4_L2", "K5_L2", "K6_L2", "K2_L3", "K3_L3", "K4_L3"]
SERIES = ((r"$\omega^\star$ vs.\ top-rank", "rass@max", TOP, "o"),
          (r"$\omega^\star$ vs.\ uniform", "rass@uniform", UNIF, "s"))


def draw_gain(ax, rows, order, segments, total, title):
    ax.set_facecolor(SURFACE)
    ax.axhline(0, color=INK2, lw=1, zorder=1)
    for name, key, color, marker in SERIES:
        for j, seg in enumerate(segments):
            pts = [(order.index(t), *gain(total, rows[t]["rass@optimized"], rows[t][key]))
                   for t in seg if t in rows and key in rows[t]]
            if not pts:
                continue
            i, m, h = map(np.array, zip(*pts))
            ax.fill_between(i, m - h, m + h, color=color, alpha=0.18, lw=0, zorder=2)
            ax.plot(i, m, "-", marker=marker, ms=5, color=color, lw=2, mec=SURFACE, mew=1.2,
                    label=name if j == 0 else None, zorder=3)
    ax.set_xticks(np.arange(len(order)), [tree_label(t) for t in order])
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.grid(True, axis="y", color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(title, color=INK, fontsize=10.5, loc="left")


def edm_rows(edm, ds, eps):
    return {t: c for s, t, T, c, _ in edm if s == f"{ds}_e{eps}"}


def fig_gain(eps, out, stem):
    """Main figure: CIFAR-10 and FFHQ at one eps, plus SD3.5."""
    edm = edm_tables()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1), sharey=True, facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [4, 4, 8]})
    draw_gain(axes[0], edm_rows(edm, "cifar", eps), ORDER_EDM, [ORDER_EDM], 100,
              rf"CIFAR-10 ($\varepsilon = {eps}$)")
    draw_gain(axes[1], edm_rows(edm, "ffhq", eps), ORDER_EDM, [ORDER_EDM], 100,
              rf"FFHQ ($\varepsilon = {eps}$)")
    draw_gain(axes[2], {t: c for s, t, T, c, _ in sd3_tables()}, ORDER_SD3,
              [ORDER_SD3[:5], ORDER_SD3[5:]], 50, r"SD3.5 ($\varepsilon = 0.8$)")
    for xs, lab in ((2, r"$L=2$"), (6, r"$L=3$")):
        axes[2].text(xs, 26.5, lab, ha="center", va="top", fontsize=9, color=INK2)
    axes[2].axvline(4.5, color=GRID, lw=1, zorder=0)
    for ax in axes:
        ax.set_xlabel(r"tree ($K\times L$)", color=INK2)
    axes[0].set_ylabel(r"NFE speed-up gain of $\omega^\star$ (\%)")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / f"{stem}.png", dpi=200, facecolor=SURFACE)
    fig.savefig(out / f"{stem}.pdf", facecolor=SURFACE)
    plt.close(fig)


def fig_gain_eps(eps_list, out):
    """Appendix figure: rows CIFAR-10 / FFHQ, columns eps."""
    edm = edm_tables()
    fig, axes = plt.subplots(2, len(eps_list), figsize=(10, 5.4), sharey=True, sharex=True,
                             facecolor=SURFACE)
    for r, (ds, name) in enumerate((("cifar", "CIFAR-10"), ("ffhq", "FFHQ"))):
        for c, eps in enumerate(eps_list):
            draw_gain(axes[r, c], edm_rows(edm, ds, eps), ORDER_EDM, [ORDER_EDM], 100,
                      rf"{name} ($\varepsilon = {eps}$)")
        axes[r, 0].set_ylabel(r"gain of $\omega^\star$ (\%)")
    for ax in axes[-1]:
        ax.set_xlabel(r"tree ($K\times L$)", color=INK2)
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "gain_all_eps.png", dpi=200, facecolor=SURFACE)
    fig.savefig(out / "gain_all_eps.pdf", facecolor=SURFACE)
    plt.close(fig)


def fig_mechanism(eps, out, stem):
    w = np.load(ROOT / "results" / "rank_weights.npz")
    grid = w["grid"]
    sel = (grid >= 0) & (grid <= 10)
    logs = [("CIFAR-10", np.load(AB / f"cifar_e{eps}/K4_L4_deltas.npz")["rass_optimized_delta"], r"4\times 4"),
            ("FFHQ", np.load(AB / f"ffhq_e{eps}/K4_L4_deltas.npz")["rass_optimized_delta"], r"4\times 4"),
            ("SD3.5", np.concatenate([np.load(f)["delta"] for f in
                                      sorted((AB / "sd3_512").glob("K4_L3_rass_optimized*_deltas.npz"))]),
             r"4\times 3")]
    fig, axes = plt.subplots(4, 1, figsize=(5.2, 5.6), sharex=True, facecolor=SURFACE,
                             gridspec_kw={"height_ratios": [2.2, 1, 1, 1], "hspace": 0.35})
    ax = axes[0]
    ax.set_facecolor(SURFACE)
    for k, c in K_SHADES.items():
        ax.plot(grid[sel], w[f"K{k}"][sel, -1], color=c, lw=2)
    for k, c in K_SHADES.items():
        ax.plot([], [], color=c, lw=2, label=rf"$K = {k}$")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5, ncol=2)
    ax.set_ylabel(r"$\omega^\star$ on top rank", color=INK)
    ax.set_ylim(0, 1.05)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(r"$\omega^\star$ equals the top-rank weights when $\delta$ is large", color=INK,
                 fontsize=10.5, loc="left")
    bins = np.linspace(0, 10, 51)
    for ax, (name, d, tree) in zip(axes[1:], logs):
        ax.set_facecolor(SURFACE)
        ax.hist(np.clip(d, 0, 10), bins=bins, color=INK2, alpha=0.55, edgecolor=SURFACE, lw=0.5,
                density=True)
        med = np.median(d)
        ax.axvline(med, color=INK, lw=1.2, ls="--")
        ax.set_title(rf"{name} (${tree}$), median $\delta = {med:.1f}$", loc="right", pad=2,
                     fontsize=9, color=INK)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    axes[-1].set_xlabel(r"$\delta$ at the verified node (values above 10 shown at 10)", color=INK2)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.94, bottom=0.09)
    fig.savefig(out / f"{stem}.png", dpi=200, facecolor=SURFACE)
    fig.savefig(out / f"{stem}.pdf", facecolor=SURFACE)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eps", default="0.3", help="eps of the main gain.* and mechanism.*")
    p.add_argument("--all-eps", nargs="+", default=["0.1", "0.3", "0.6"])
    p.add_argument("--out", type=Path, default=AB / "figs")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    style()
    fig_gain(a.eps, a.out, "gain")
    fig_mechanism(a.eps, a.out, "mechanism")
    for eps in a.all_eps:
        fig_gain(eps, a.out, f"gain_e{eps}")
        fig_mechanism(eps, a.out, f"mechanism_e{eps}")
    fig_gain_eps(a.all_eps, a.out)
    print(f"wrote {sorted(f.name for f in a.out.glob('*.pdf'))}")


if __name__ == "__main__":
    main()
