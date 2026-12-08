"""Tables for the rank-weight ablation (results/ablation_rank).

Per configuration: mean NFE speed-up (T / calls) +- 1.96 SE for every method, and
the paired difference of RASS-LP against each other method in percent of the
other method, +- 1.96 SE of the per-image differences. Also the share of
verified nodes with delta above 1 and 2, from the RASS-LP delta log.

    python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e7-rank-weights/summarize_ablation_rank.py [--md OUT.md]
"""
import argparse, json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3] / "results" / "ablation_rank"
NAMES = {"rass@optimized": "RASS-LP", "rass@max": "RASS-top", "rass@uniform": "RASS-unif",
         "d-grs": "D-GRS", "rmc": "RMC"}


def ci(x):
    x = np.asarray(x, float)
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")


def edm_tables():
    out = []
    for d in sorted(ROOT.glob("*_e*")):
        for f in sorted(d.glob("K*_L*.json")):
            if f.name.endswith("_deltas.json"):
                continue
            r = json.loads(f.read_text())
            total = r["config"]["num_steps"]
            calls = {row["method"]: np.array(row["per_image_calls"], float) for row in r["rows"]}
            deltas = np.load(f.with_name(f.stem + "_deltas.npz"))
            out.append((d.name, f.stem, total, calls,
                        deltas["rass_optimized_delta"] if "rass_optimized_delta" in deltas else None))
    return out


def sd3_tables():
    parts = defaultdict(lambda: defaultdict(dict))
    dl = defaultdict(list)
    for f in sorted((ROOT / "sd3_512").glob("K*_L*.json")):
        row = json.loads(f.read_text())["row"]
        tree = f"K{row['K']}_L{row['L']}"
        for s, c in zip(row["seeds"], row["target_calls"]):
            parts[tree][row["method"]][s] = c
        if row["method"] == "rass@optimized":
            dl[tree].append(np.load(f.with_name(f.stem + "_deltas.npz"))["delta"])
    out = []
    for tree, methods in parts.items():
        seeds = sorted(set.intersection(*(set(v) for v in methods.values())))
        calls = {a: np.array([v[s] for s in seeds], float) for a, v in methods.items()}
        out.append(("sd3_512", tree, 50, calls, np.concatenate(dl[tree]) if dl[tree] else None))
    return sorted(out, key=lambda t: (t[1][-1], int(t[1][1])))


def render(rows):
    methods = [a for a in NAMES if any(a in r[3] for r in rows)]
    head = ["setting", "tree", "n"] + [NAMES[a] for a in methods] + \
           [f"LP vs {NAMES[a]} %" for a in methods if a != "rass@optimized"] + ["δ>1", "δ>2"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for setting, tree, total, calls, delta in rows:
        n = min(len(v) for v in calls.values())
        cells = [setting, tree, str(n)]
        for a in methods:
            cells.append("—" if a not in calls else "{:.3f} ± {:.3f}".format(*ci(total / calls[a])))
        lp = calls.get("rass@optimized")
        for a in methods:
            if a == "rass@optimized":
                continue
            if lp is None or a not in calls:
                cells.append("—")
                continue
            s_lp, s_a = total / lp, total / calls[a]
            m, h = ci(s_lp - s_a)
            base = s_a.mean()
            cells.append(f"{100 * m / base:+.2f} ± {100 * h / base:.2f}")
        cells += ["—", "—"] if delta is None else \
            [f"{(delta > 1).mean():.1%}", f"{(delta > 2).mean():.1%}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--md", type=Path, default=None)
    a = p.parse_args()
    text = ("## EDM (T = 100, NFE speed-up = 100 / calls)\n\n" + render(edm_tables()) +
            "\n\n## SD3.5 512 (50 steps, ε = 0.8, CFG 7)\n\n" + render(sd3_tables()) + "\n")
    print(text)
    if a.md:
        a.md.write_text(text)


if __name__ == "__main__":
    main()
