"""Figure: per-call cost growth vs NFE speedup, by nodes per verification call.

A configuration beats the standard sampler on one GPU iff its NFE speedup (marker)
lies above the cost of its call relative to a call on one node (line). Data: idle RTX
A6000 latency probes (batch_scaling/medians_ms.json) and T=100 NFE sweeps.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
DGRS, RMC = "#2a78d6", "#eb6834"   # categorical slots 1 and 2 (validated)


def nfe_rows(dataset, eps):
    rows = {}
    for path in (ROOT / f"results/runtime/nfe_large/{dataset}_e{eps}.json",
                 ROOT / f"results/runtime/nfe_eps/{dataset}_e{eps}.json"):
        if path.exists():
            for r in json.loads(path.read_text())["rows"]:
                rows[r["config"]] = r
    return list(rows.values())


def timing_run_nfe(dataset, eps):
    """NFE of methods timed in the multi-GPU runs, for budgets the sweeps lack (e.g. 340)."""
    rows = []
    paths = sorted((ROOT / "results/runtime/multigpu").glob(f"{dataset}_e{eps}_gpus*/runtime.json"))
    for path in paths:
        r = json.loads(path.read_text())
        calls = {}
        for t in r.get("trials", []):
            calls.setdefault(t["method"], []).append(t["target_calls"])
        for name, meta in (r.get("methods") or {}).items():
            if name == "standard" or name not in calls or not meta.get("rule"):
                continue
            rows.append({"rule": meta["rule"], "verified_nodes": meta["evaluated_budget"],
                         "nfe_speedup": r["config"]["num_steps"] / np.mean(calls[name])})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eps", default="0.3")
    p.add_argument("--multi", action="store_true",
                   help="add the split-over-N-GPUs cost curve from batch_scaling/<ds>-<curve>.json")
    p.add_argument("--curve", default="4gpu-6503", help="multi-GPU latency file tag, e.g. 4gpu-samesocket")
    p.add_argument("--out", type=Path, default=ROOT / "results/runtime/batch_scaling/breakeven.png")
    a = p.parse_args()
    med = json.loads((ROOT / "results/runtime/batch_scaling/medians_ms.json").read_text())
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "font.family": "DejaVu Sans"})
    breakevens = {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, facecolor=SURFACE)
    for ax, (dataset, title) in zip(axes, (("cifar", "CIFAR-10 (32×32)"), ("ffhq", "FFHQ (64×64)"))):
        ax.set_facecolor(SURFACE)
        for mode, style, label in (("eager", "-", "cost per call, eager"),
                                   ("graphs", "--", "cost per call, CUDA graphs")):
            t = {int(k): v for k, v in med[f"{dataset}-{mode}"].items()}
            xs = np.array(sorted(t)); ys = np.array([t[x] / t[1] for x in xs])
            ax.plot(xs, ys, style, color=INK2, lw=2, zorder=2)
            # direct label at the right end
            ax.annotate(label.split(", ")[1], (xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK2)
        multi = ROOT / f"results/runtime/batch_scaling/{dataset}-{a.curve}.json"
        if a.multi and multi.exists():
            mj = json.loads(multi.read_text())
            one = {int(k): v for k, v in mj["one_gpu_ms"].items()}
            spl = {int(k): v for k, v in mj["split_ms"].items()}
            xs = np.array(sorted(spl))
            ys = np.array([spl[x] / one[1] for x in xs])     # same normaliser: 1 row on 1 GPU
            n = len(mj["devices"])
            ax.plot(xs, ys, "-", color=INK, lw=2.4, zorder=2)
            ax.annotate(f"{n} GPUs", (xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK, fontweight="bold")
        rows = nfe_rows(dataset, a.eps)
        have = {(r["rule"], r["verified_nodes"]) for r in rows}
        rows += [r for r in timing_run_nfe(dataset, a.eps) if (r["rule"], r["verified_nodes"]) not in have]
        # D-GRS and RMC often share a node count; nudge them apart (log axis) so neither hides.
        for rule, color, marker, name, nudge in (("rmc", RMC, "s", "RMC", 1.07),
                                                 ("d-grs", DGRS, "o", "D-GRS", 0.93)):
            pts = [(r["verified_nodes"] * nudge, r["nfe_speedup"]) for r in rows if r["rule"] == rule]
            if pts:
                x, y = zip(*pts)
                ax.scatter(x, y, s=46, marker=marker, color=color, edgecolor=SURFACE, linewidth=2,
                           zorder=3, label=f"{name}: NFE speedup")
        # break-even for the best NFE in this panel: 1 GPU eager, and N GPUs when shown
        best = max(r["nfe_speedup"] for r in rows) if rows else None
        curves = [("1 GPU", {int(k): v / med[f"{dataset}-eager"]["1"] for k, v in med[f"{dataset}-eager"].items()}, 0.62)]
        if a.multi and multi.exists():
            curves.append((f"{n} GPUs", {x: spl[x] / one[1] for x in spl}, 0.78))
        for label, curve, ypos in (curves if best else []):
            xs_ = np.array(sorted(curve)); rr_ = np.array([curve[x] for x in xs_])
            grid = np.arange(1, int(xs_[-1]) + 1); rr = np.interp(grid, xs_, rr_)
            if not (rr >= best).any():
                continue
            be = int(grid[np.argmax(rr >= best)])
            breakevens[(dataset, label)] = (be, round(best, 3))
            ax.axvline(be, color=INK2, lw=1, ls=":", zorder=1)
            ax.text(be * 1.06, 0.53, f"{label}: {be}", rotation=90,
                    va="bottom", ha="left", fontsize=8, color=INK)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256]); ax.set_xticklabels([1, 2, 4, 8, 16, 32, 64, 128, 256])
        ax.set_yscale("log", base=2)
        ax.set_yticks([0.5, 1, 2, 4, 8, 16, 32]); ax.set_yticklabels(["0.5", "1", "2", "4", "8", "16", "32"])
        ax.set_ylim(0.5, 64); ax.set_xlim(0.85, 520 if a.multi else 200)
        ax.grid(True, color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("states verified per call (rows)")
    axes[0].set_ylabel("× relative to a call on one node")
    axes[0].legend(loc="upper left", frameon=False, fontsize=9)
    fig.suptitle("Speculation beats standard sampling only where the marker sits above the cost line\n"
                 f"T = 100, churn {a.eps}, RTX A6000"
                 + (" · grey: 1 GPU (dashed = CUDA graphs) · black: 4 GPUs" if a.multi else "")
                 + " · dotted: break-even nodes per call",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=180, facecolor=SURFACE)
    fig.savefig(a.out.with_suffix(".pdf"), facecolor=SURFACE)
    print(a.out, {k: v for k, v in breakevens.items()})


if __name__ == "__main__":
    main()
