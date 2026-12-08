"""Wall-clock speedup W = s / c as a 2D diagram (log-log), with measured configurations.

s = T / N        target-call speedup (standard calls / speculative calls per image)
c = l(R) / l(1)  cost of one speculative round relative to one standard step,
                 measured as (t_method / N) / (t_std / T), so W = t_std / t_method = s / c
                 holds exactly for every point (drafting and verification included in l).

The diagonal s = c is the break-even line; points above it accelerate generation.
Each method has one hue (and marker); its markers go from light to dark as B grows.

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 19 taskset -c 24-47 \\
        python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e4-wall-clock/plot_speedup_decomposition.py
"""
import argparse
import csv
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
# (title, runtime reports, latent/flow model: full-horizon s and one line per depth L)
RUN = ROOT / "results/rass/appendix-e4-wall-clock"   # --out of run.sh
PIX = RUN / "pixeldit"
SETTINGS = [
    ("CIFAR-10, $\\epsilon=0.3$, 4 GPUs", [RUN / "cifar_e0.3/runtime.json"], False),
    ("FFHQ, $\\epsilon=0.3$, 4 GPUs", [RUN / "ffhq_e0.3/runtime.json"], False),
    ("SD3.5 $512^2$, $\\epsilon=0.8$, 8 GPUs", [RUN / "sd3_512/runtime.json"], True),
    ("PixelDiT $256^2$, $\\epsilon=0.8$, 4 GPUs", [PIX / "L2/runtime.json", PIX / "L3/runtime.json"], True),
    ("FLUX.2 $512^2$, $\\epsilon=0.8$, 4 GPUs", [RUN / "flux2/L2/runtime.json"], True),
]
# one hue per method (one-hue ramps, light -> dark with B) + distinct markers
# colours follow the paper (tab10 order: D-GRS blue, RASS orange, RMC green); block magenta
STYLE = {"rass": ("RASS", "Oranges", "o"), "dgrs": ("D-GRS", "Blues", "D"),
         "rmc": ("RMC", "Greens", "^"), "block": ("BV", "RdPu", "s")}
ORDER = ("block", "rmc", "dgrs", "rass")
LO, HI = 0.35, 1.0                    # ramp range: lightest step still clears the surface
INK, MUTED, GRID, SLOW, EDGE = "#0b0b0b", "#52514e", "#e4e3df", "#f0efec", "#1a1a1a"


def points_all(paths, by_depth, counting="full"):
    """Union over reports; each report is paired with its own standard sampler."""
    out = defaultdict(list)
    for path in paths:
        for k, v in points(path, counting, by_depth).items():
            out[k].extend(v)
    for k in out:
        out[k].sort(key=lambda p: p["B"])
    return out


def points(path, counting="full", by_depth=False):
    r = json.loads(path.read_text())
    g = defaultdict(list)
    for t in r["trials"]:
        if t.get("status", "ok") == "ok":
            g[t["method"]].append(t)
    std = g["standard"]
    T = st.mean(t["target_calls"] for t in std)
    t_std = st.mean(t["generation_seconds"] for t in std)
    depth = {}                                         # B -> L, from the tree methods
    for name, meta in r["methods"].items():
        m = re.match(r"(dgrs|rass)_(\d+)_(\d+)_", name)
        if m:
            depth[meta["evaluated_budget"]] = int(m.group(3))
    out = defaultdict(list)
    for name, meta in r["methods"].items():
        if name == "standard" or not g[name]:
            continue
        rule = name.split("_")[0]
        N = st.mean(t["target_calls"] for t in g[name])
        t_m = st.mean(t["generation_seconds"] for t in g[name])
        L = depth.get(meta["evaluated_budget"]) if by_depth else None
        W = t_std / t_m
        if counting == "paper" and not by_depth:
            # paper convention for pixel space (NFE diagnosis): exclude the two deterministic
            # Euler endpoints, per-image mean of (T - 2) / (N_i - 2); c = s / W keeps W exact
            s = st.mean((T - 2) / (t["target_calls"] - 2) for t in g[name])
        else:
            s = T / N
        out[(rule, L)].append({"B": meta["evaluated_budget"], "s": s, "c": s / W,
                               "W": W, "N": N, "T": T, "L": L})
    for k in out:
        out[k].sort(key=lambda p: p["B"])
    return out


def ramp(name, frac):
    return matplotlib.colormaps[name](LO + (HI - LO) * frac)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RUN / "figure-16")
    p.add_argument("--counting", choices=("full", "paper"), default="full",
                   help="full: s = T / mean(N) over the full horizon; paper: pixel-space s as in Section 5")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Nimbus Roman", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8, "axes.edgecolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
    data = [(name, points_all(paths, by_depth, a.counting)) for name, paths, by_depth in SETTINGS]
    fig, grid = plt.subplots(2, 3, figsize=(7.0, 4.4), gridspec_kw={"wspace": 0.28, "hspace": 0.45})
    axes = grid.ravel()
    key_ax = axes[len(data)]                      # free cell: legend and budget key
    key_ax.axis("off")
    rows = []
    for ax, (name, d) in zip(axes, data):
        allp = [q for v in d.values() for q in v]
        cmax = max(q["c"] for q in allp) * 1.25
        smin, smax = min(q["s"] for q in allp) / 1.08, max(q["s"] for q in allp) * 1.08
        budgets = sorted({q["B"] for q in allp})
        frac = {B: (i / (len(budgets) - 1) if len(budgets) > 1 else 1.0) for i, B in enumerate(budgets)}
        x = np.geomspace(0.8, cmax, 200)
        ax.fill_between(x, smin / 2, np.minimum(x, smax * 2), color=SLOW, zorder=0, linewidth=0)
        ax.plot(x, x, color=MUTED, lw=1.0, zorder=1)
        for key in sorted(d, key=lambda k: (ORDER.index(k[0]), k[1] or 0)):
            rule, L = key
            lab, cmap, mk = STYLE[rule]
            pts = d[key]
            cs, ss = [q["c"] for q in pts], [q["s"] for q in pts]
            ax.plot(cs, ss, color=ramp(cmap, 0.55), lw=1.3, zorder=3,
                    ls="-" if L in (None, 2) else (0, (4, 2)))
            ax.scatter(cs, ss, s=34, c=[ramp(cmap, frac[q["B"]]) for q in pts], marker=mk,
                       edgecolor=EDGE, linewidth=0.7, zorder=4)
            for q in pts:
                rows.append({"setting": name.replace("$", ""), "method": lab, "L": q["L"], "B": q["B"],
                             "target_calls": round(q["N"], 2), "standard_calls": round(q["T"], 1),
                             "s": round(q["s"], 4), "c": round(q["c"], 4), "W": round(q["W"], 4)})
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.85, cmax)
        ax.set_ylim(smin, smax)
        ax.set_title(name, fontsize=8, color=INK)
        ax.set_xlabel(r"cost per round, $c = \ell(R)/\ell(1)$", fontsize=7.5, color=INK)
        ax.grid(True, which="major", color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=6.5)
        ax.text(0.04, 0.96, "acceleration ($W>1$)", transform=ax.transAxes, fontsize=6.5, color=INK, va="top")
        ax.text(0.96, 0.04, "slowdown ($W<1$)", transform=ax.transAxes, fontsize=6.5, color=INK, ha="right")
        xt = [t for t in (1, 1.5, 2, 3, 5, 10, 20, 40) if 0.85 <= t <= cmax]
        ax.xaxis.set_major_locator(FixedLocator(xt))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        yt = [t for t in np.round(np.arange(0.5, 4.01, 0.1), 2) if smin <= t <= smax]
        step = max(1, len(yt) // 5)
        ax.yaxis.set_major_locator(FixedLocator(yt[::step]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
    for ax in grid[:, 0]:
        ax.set_ylabel(r"target-call speedup, $s = N/N_{\mathrm{c}}$", fontsize=7.5, color=INK)
    handles = [Line2D([], [], color=ramp(STYLE[r][1], 0.55), marker=STYLE[r][2], lw=1.3, markersize=5.5,
                      markerfacecolor=ramp(STYLE[r][1], 0.7), markeredgecolor=EDGE, markeredgewidth=0.7,
                      label=STYLE[r][0]) for r in ("rass", "dgrs", "rmc", "block")]
    handles += [Line2D([], [], color=MUTED, lw=1.2, label="$L=2$ (SD3.5, PixelDiT, FLUX.2)"),
                Line2D([], [], color=MUTED, lw=1.2, ls=(0, (4, 2)), label="$L=3$ (SD3.5, PixelDiT)")]
    key_ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=1, frameon=False,
                  fontsize=7, labelcolor=INK)
    # budget key: one ramp, light -> dark
    kx = key_ax.inset_axes([0.22, 0.10, 0.56, 0.05])
    kx.imshow(np.linspace(LO, HI, 64)[None, :], aspect="auto", cmap="Greys", vmin=0, vmax=1.15)
    kx.set_xticks([])
    kx.set_yticks([])
    for sp in kx.spines.values():
        sp.set_visible(False)
    key_ax.text(0.20, 0.125, "smallest $B$", ha="right", va="center", fontsize=6.5, color=MUTED, transform=key_ax.transAxes)
    key_ax.text(0.80, 0.125, "largest $B$", ha="left", va="center", fontsize=6.5, color=MUTED, transform=key_ax.transAxes)
    fig.savefig(a.out / ("speedup_decomposition" + ("_paper" if a.counting == "paper" else "") + ".pdf"), bbox_inches="tight")
    fig.savefig(a.out / ("speedup_decomposition" + ("_paper" if a.counting == "paper" else "") + ".png"), bbox_inches="tight", dpi=220)
    with open(a.out / ("speedup_decomposition" + ("_paper" if a.counting == "paper" else "") + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(a.out / ("speedup_decomposition" + ("_paper" if a.counting == "paper" else "") + ".pdf"))


if __name__ == "__main__":
    main()
