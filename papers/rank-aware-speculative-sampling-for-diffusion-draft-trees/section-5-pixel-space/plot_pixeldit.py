"""Figure 5: PixelDiT-XL ImageNet-256 (or FLUX.2) speedup against budget.

(a) target-call speed-up: per-image mean of T / N_i (full horizon, as for SD3.5),
    band = 95% CI of the mean (1.96 SD / sqrt(n)), as in the paper notebook.
(b) wall-clock speed-up: mean(t_std) / mean(t_method), band = 95% CI from the delta
    method with the paired covariance of the same images.
x = evaluated budget B (drafted states + 1), the convention of the rebuttal runtime tables.
Colours: tab10 in sorted rule order, as in the paper (D-GRS blue, RASS orange, RMC green).

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 19 taskset -c 24-47 \\
        python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/section-5-pixel-space/plot_pixeldit.py --stage L2
"""
import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "results/rass/appendix-e4-wall-clock/pixeldit"
TAB10 = plt.get_cmap("tab10").colors
STYLE = {"dgrs": ("D-GRS", TAB10[0], "o"), "rass": ("RASS", TAB10[1], "X"), "rmc": ("RMC", TAB10[2], "s")}


def load(stage):
    r = json.loads((RUN / stage / "runtime.json").read_text())
    by = defaultdict(dict)
    for t in r["trials"]:
        if t.get("status", "ok") == "ok":
            by[t["method"]][t["image_id"]] = t
    std = by["standard"]
    T = st.mean(t["target_calls"] for t in std.values())
    curves = defaultdict(list)
    for name, meta in r["methods"].items():
        if name == "standard" or not by[name]:
            continue
        ids = sorted(set(by[name]) & set(std))
        n = len(ids)
        s_i = np.array([T / by[name][i]["target_calls"] for i in ids])
        a = np.array([std[i]["generation_seconds"] for i in ids])
        b = np.array([by[name][i]["generation_seconds"] for i in ids])
        W = a.mean() / b.mean()
        cov = np.cov(a, b, ddof=1)
        se_w = W * np.sqrt(cov[0, 0] / a.mean() ** 2 + cov[1, 1] / b.mean() ** 2
                           - 2 * cov[0, 1] / (a.mean() * b.mean())) / np.sqrt(n)
        curves[name.split("_")[0]].append({
            "B": meta["evaluated_budget"], "n": n,
            "s": s_i.mean(), "s_ci": 1.96 * s_i.std(ddof=1) / np.sqrt(n),
            "W": W, "W_ci": 1.96 * se_w, "N": float(np.mean([by[name][i]["target_calls"] for i in ids])),
            "t": b.mean(),
        })
    for k in curves:
        curves[k].sort(key=lambda p: p["B"])
    return r, curves, T, st.mean(t["generation_seconds"] for t in std.values())


def main():
    global RUN
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=ROOT / "results/rass/appendix-e4-wall-clock/pixeldit",
                   help="--out of benchmark_pixeldit_multi_gpu.py (or benchmark_flux2_multi_gpu.py)")
    p.add_argument("--stage", default="L2")
    p.add_argument("--out", type=Path, default=ROOT / "results/rass/section-5-pixel-space/figure-5")
    a = p.parse_args()
    RUN = a.run
    r, curves, T, t_std = load(a.stage)
    a.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Nimbus Roman", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"wspace": 0.28})
    budgets = sorted({q["B"] for c in curves.values() for q in c})
    for ax, key, title in ((axes[0], "s", "(a) target-call speed-up"), (axes[1], "W", "(b) wall-clock speed-up")):
        for rule in ("dgrs", "rass", "rmc"):
            if rule not in curves:
                continue
            lab, col, mk = STYLE[rule]
            c = curves[rule]
            x = np.array([q["B"] for q in c])
            y = np.array([q[key] for q in c])
            e = np.array([q[key + "_ci"] for q in c])
            ax.fill_between(x, y - e, y + e, color=col, alpha=0.15, lw=0)
            ax.plot(x, y, color=col, marker=mk, ms=6, lw=1.6, label=lab)
        ax.axhline(1.0, color="0.35", lw=0.8, ls=(0, (3, 2)))
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(budgets))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([str(b) for b in budgets])
        ax.set_xlabel("Budget $B$")
        ax.set_title(title, fontsize=9)
        ax.grid(True, color="0.88", lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean speedup")
    axes[1].set_ylabel(r"Speedup $\bar t_{\mathrm{std}}/\bar t$")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    L = a.stage.lstrip("L")
    fig.suptitle(f"PixelDiT-XL ImageNet $256^2$, $L={L}$, $\\epsilon={r['config']['eps']}$, "
                 f"$T={r['config']['num_steps']}$, {r['num_gpus']} GPUs, $n={curves['rass'][0]['n']}$ images",
                 fontsize=9, y=1.03)
    stem = a.out / f"pixeldit_{a.stage}_speedup"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", dpi=220)
    print(f"standard: {T:.1f} calls, {t_std:.3f} s/image")
    print(f"{'method':6} {'B':>4} {'N':>6} {'s':>6} {'+-':>5} {'t (s)':>7} {'W':>6} {'+-':>5}")
    for rule in ("rmc", "dgrs", "rass"):
        for q in curves.get(rule, []):
            print(f"{STYLE[rule][0]:6} {q['B']:>4} {q['N']:6.2f} {q['s']:6.3f} {q['s_ci']:5.3f} "
                  f"{q['t']:7.3f} {q['W']:6.3f} {q['W_ci']:5.3f}")
    print(stem.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
