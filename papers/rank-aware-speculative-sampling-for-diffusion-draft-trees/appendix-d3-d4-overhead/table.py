"""Stacked-bar decomposition of the per-image sampling time of RASS and D-GRS.

Reads the finished breakdown files (breakdown_phases.py) and writes, to --out:
  rass_overhead.pdf / .png   (a) sampling time per image (s), (b) verification (ms)
  rass_overhead.csv          every plotted value (the table view)

CPU only; run it away from the GPUs and cores of a running benchmark, e.g.
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 19 taskset -c 24-47 \\
        python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-d3-d4-overhead/table.py
"""
import argparse
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "results/rass/appendix-d3-d4-overhead"   # --out of run.sh
SETTINGS = [("CIFAR-10", RUN / "breakdown_cifar_e0.3/breakdown.json", [(2, 5), (4, 4)]),
            ("PixelDiT (ImageNet 256)", RUN / "breakdown/breakdown.json",
             [(2, 2), (3, 2), (4, 2), (2, 3), (3, 3)])]

# Fixed colours per phase (validated categorical slots; white gaps separate segments).
C = {"target": "#2a78d6", "draft": "#eb6834", "transfer": "#1baf7a", "projection": "#eda100",
     "scalar": "#e87ba4", "lookup": "#008300", "selection": "#e34948", "test": "#6250d6",
     "residual": "#e87ba4"}
NAMES = {"target": "Target evaluation", "draft": "Drafting and scheduling",
         "transfer": "Transfer and commit", "projection": "Projection",
         "scalar": "Scalar verification", "lookup": "Rank-weight lookup",
         "selection": "Rank selection", "test": "Acceptance test",
         "residual": "Residual correction", "dgrs": "D-GRS scalar verification"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def tot(t, k):
    p = t["phase_seconds"]
    return p.get(k, 0.0) + p.get(k + "@level_loop", 0.0)


def phases(t):
    """Seconds per phase for one image."""
    acc = t["phase_seconds"].get("accept_fast", 0.0) + t["phase_seconds"].get("accept_level_loop", 0.0)
    proj, scalar = tot(t, "projection"), tot(t, "scalar_rule")
    lookup = tot(t, "rank_weights_hit") + tot(t, "rank_weights_trivial")
    sel, res = tot(t, "ranking"), tot(t, "residual")
    return {"target": tot(t, "target_calls"), "projection": proj, "scalar": scalar,
            "transfer": acc - proj - scalar,
            "draft": t["sampling_seconds"] - tot(t, "target_calls") - acc,
            "lookup": lookup, "selection": sel, "residual": res,
            "test": scalar - lookup - sel - res,
            "solve": tot(t, "rank_weights_solve"), "sampling": t["sampling_seconds"],
            "target_calls_count": t["target_calls"]}


def load(path):
    g = defaultdict(list)
    for t in json.loads(path.read_text())["trials"]:
        g[t["method"]].append(phases(t))
    return {m: {k: st.mean(r[k] for r in rows) for k in rows[0]} | {"n": len(rows)} for m, rows in g.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RUN / "tables")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Nimbus Roman", "DejaVu Serif"],
                         "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42,
                         "hatch.linewidth": 0.6, "mathtext.fontset": "stix"})
    data = [(name, load(path), cfgs) for name, path, cfgs in SETTINGS]
    fig, axes = plt.subplots(2, 2, figsize=(5.5, 4.6), gridspec_kw={"width_ratios": [2, 5], "hspace": 0.95,
                                                                     "wspace": 0.16})
    w, rows = 0.36, []
    top_a = ["target", "draft", "transfer", "projection", "scalar"]
    top_b = ["projection", "lookup", "selection", "test", "residual"]
    for col, (name, d, cfgs) in enumerate(data):
        ax_a, ax_b = axes[0, col], axes[1, col]
        for i, (k, depth) in enumerate(cfgs):
            tag = f"{k}_{depth}"
            R, D, cold = d[f"rass_{tag}"], d[f"dgrs_{tag}"], d[f"rass_{tag}_cold"]
            for x, m, meth in ((i - w / 2 - 0.01, R, "RASS"), (i + w / 2 + 0.01, D, "D-GRS")):
                # (a) seconds
                y = 0.0
                for ph in top_a:
                    v = m[ph]
                    ax_a.bar(x, v, w, bottom=y, color=C[ph], edgecolor="white", linewidth=0.5,
                             hatch="////" if ph == "scalar" else None)
                    y += v
                # (b) milliseconds: projection + scalar verification
                y = 0.0
                parts = top_b if meth == "RASS" else ["projection", "dgrs"]
                for ph in parts:
                    v = 1e3 * (m["scalar"] if ph == "dgrs" else m[ph])
                    ax_b.bar(x, v, w, bottom=y, color=C["scalar" if ph == "dgrs" else ph],
                             edgecolor="white", linewidth=0.5, hatch="////" if ph == "dgrs" else None)
                    y += v
                if meth == "RASS":
                    ax_b.text(x, y + 1.2, f"+{cold['solve']:.2f}s", ha="center", va="bottom",
                              fontsize=5.8, color=MUTED, rotation=90)
                for ax in (ax_a, ax_b):
                    ax.text(x, -0.035, meth[0], transform=ax.get_xaxis_transform(), ha="center",
                            va="top", fontsize=6.5, color=MUTED)
                rows.append({"setting": name, "K": k, "L": depth, "method": meth, "images": m["n"],
                             "target_calls_per_image": round(m["target_calls_count"], 2),
                             "sampling_s": round(m["sampling"], 4),
                             **{f"{ph}_ms": round(1e3 * m[ph], 3) for ph in
                                ("target", "draft", "transfer", "projection", "scalar")},
                             **({f"{ph}_ms": round(1e3 * m[ph], 3) for ph in
                                 ("lookup", "selection", "test", "residual")} if meth == "RASS" else {}),
                             **({"rankweights_optimization_no_table_ms": round(1e3 * cold["solve"], 1)}
                                if meth == "RASS" else {})})
        for ax in (ax_a, ax_b):
            ax.set_xticks(range(len(cfgs)))
            ax.set_xticklabels([f"({k},{d_})" for k, d_ in cfgs])
            ax.tick_params(axis="x", length=0, pad=9)
            ax.set_xlim(-0.6, len(cfgs) - 0.4)
            ax.spines[["top", "right"]].set_visible(False)
            ax.yaxis.grid(True, color=GRID, linewidth=0.5)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", labelsize=7)
        ax_a.set_title(name, fontsize=8.5, color=INK)
        ax_b.set_title(name, fontsize=8.5, color=INK)
        ax_a.set_xlabel("$(K, L)$", fontsize=7.5, labelpad=2)
        ax_b.set_xlabel("$(K, L)$", fontsize=7.5, labelpad=2)
    axes[0, 0].set_ylabel("Sampling time per image (s)")
    axes[1, 0].set_ylabel("Verification per image (ms)")
    ymax = max(ax.get_ylim()[1] for ax in axes[1])
    for ax in axes[1]:
        ax.set_ylim(0, ymax * 1.08)
    axes[1, 1].tick_params(axis="y", labelleft=True)
    fig.text(0.01, 0.985, "(a)", fontsize=9, fontweight="bold", va="top")
    fig.text(0.01, 0.47, "(b)", fontsize=9, fontweight="bold", va="top")

    def legend(y, keys, extra=(), ncol=3):
        h = [Patch(facecolor=C["scalar" if k == "dgrs" else k], edgecolor="white",
                   hatch="////" if k in ("scalar", "dgrs") else None, label=NAMES[k]) for k in keys]
        fig.legend(handles=h + list(extra), loc="upper center", bbox_to_anchor=(0.53, y), ncol=ncol,
                   frameon=False, fontsize=6.8, handlelength=1.3, columnspacing=1.0, handletextpad=0.4,
                   labelcolor=INK)
    legend(1.035, top_a)
    note = Patch(facecolor="none", edgecolor="none",
                 label="+$x$ s: RankWeights optimization without the table")
    legend(0.505, ["projection", "lookup", "selection", "test", "residual", "dgrs"], extra=[note], ncol=4)
    out_pdf, out_png = a.out / "rass_overhead.pdf", a.out / "rass_overhead.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight", dpi=220)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(a.out / "rass_overhead.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    print(out_pdf, out_png)


if __name__ == "__main__":
    main()
