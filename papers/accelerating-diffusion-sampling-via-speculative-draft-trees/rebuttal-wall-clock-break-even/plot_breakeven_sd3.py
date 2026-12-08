"""SD3.5 break-even figure: per-call cost vs NFE speedup by nodes per call, 1 GPU and N GPUs.

Reads one benchmark_sd3_multi_gpu.py report: its back-to-back latency probe gives the
cost curves; the call counts of its timed methods give each configuration's NFE speedup.
A configuration beats the standard sampler iff its marker lies above the cost line.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
DGRS, RMC = "#2a78d6", "#eb6834"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    r = json.loads(a.report.read_text())
    n = r["num_gpus"]
    probe = {int(k): v for k, v in r["probe"].items()}
    xs = np.array(sorted(probe))
    one = np.array([probe[x]["one_gpu_ms"] for x in xs])
    many = np.array([probe[x][f"{n}_gpu_ms"] for x in xs])
    base = probe[1]["one_gpu_ms"]
    calls = {}
    for t in r["trials"]:
        calls.setdefault(t["method"], []).append(t["target_calls"])
    T = r["config"]["num_steps"]
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(6.4, 4.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.plot(xs, one / base, "-", color=INK2, lw=2, zorder=2)
    ax.annotate("1 GPU", (xs[-1], one[-1] / base), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=8.5, color=INK2)
    ax.plot(xs, many / base, "-", color=INK, lw=2.4, zorder=2)
    ax.annotate(f"{n} GPUs", (xs[-1], many[-1] / base), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=8.5, color=INK, fontweight="bold")
    best = 0.0
    for rule, color, marker, label, nudge in (("rmc", RMC, "s", "RMC", 1.06), ("d-grs", DGRS, "o", "D-GRS", 0.94)):
        pts = []
        for name, meta in (r.get("methods") or {}).items():
            if meta.get("rule") == rule and name in calls and meta.get("num_gpus") == n:
                pts.append((meta["evaluated_budget"] * nudge, T / np.mean(calls[name])))
        if pts:
            x, y = zip(*sorted(pts))
            best = max(best, max(y))
            ax.scatter(x, y, s=46, marker=marker, color=color, edgecolor=SURFACE, linewidth=2,
                       zorder=3, label=f"{label}: NFE speedup")
    for curve, lab in ((one / base, "1 GPU"), (many / base, f"{n} GPUs")):
        grid = np.arange(1, int(xs[-1]) + 1)
        rr = np.interp(grid, xs, curve)
        if best and (rr >= best).any():
            be = int(grid[np.argmax(rr >= best)])
            ax.axvline(be, color=INK2, lw=1, ls=":", zorder=1)
            ax.text(be * 1.05, 0.53, f"{lab}: {be}", rotation=90, va="bottom", ha="left", fontsize=8, color=INK)
    ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64]); ax.set_xticklabels([1, 2, 4, 8, 16, 32, 64])
    ax.set_yticks([0.5, 1, 2, 4, 8, 16, 32, 64]); ax.set_yticklabels(["0.5", "1", "2", "4", "8", "16", "32", "64"])
    ax.set_xlim(0.85, 90); ax.set_ylim(0.5, 64)
    ax.grid(True, color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("nodes verified per call"); ax.set_ylabel("× relative to a call with one node")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    c = r["config"]
    ax.set_title(f"SD3.5-medium, {c['resolution_px']} px, T = {T}, churn {c['eps']}, cfg {c['guidance_scale']} "
                 f"· RTX A6000\nmarker above a line = faster than standard sampling on that hardware",
                 loc="left", fontsize=9.5, color=INK)
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=180, facecolor=SURFACE)
    fig.savefig(a.out.with_suffix(".pdf"), facecolor=SURFACE)
    print(a.out)


if __name__ == "__main__":
    main()
