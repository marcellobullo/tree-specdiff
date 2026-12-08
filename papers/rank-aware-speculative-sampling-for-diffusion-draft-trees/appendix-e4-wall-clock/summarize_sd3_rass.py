"""Tables of the SD3.5 RMC / D-GRS / RASS / block@parent wall-clock runs.

    python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e4-wall-clock/summarize_sd3_rass.py [--root results/rass/appendix-e4-wall-clock] [--md out.md]

For each resolution: per method and (K, L), the mean seconds per image, the
wall-clock speed-up over the standard sampler (mean standard time / mean method
time, paired prompts, 95% bootstrap CI), the mean target calls (NFE) and the
paper's NFE speed-up, the mean over prompts of 50 / NFE. RMC and block run the
chain matched to the tree's drafted budget B = K + ... + K^L.
"""
import argparse
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[3]
METHODS = (("rmc", "RMC"), ("dgrs", "D-GRS"), ("rass", "RASS"), ("block", "Block@parent"))
RUNS = (("sd3_512", "512×512"), ("sd3_1024", "1024×1024"))


def config(label, budgets):
    rule, rest = label.split("_", 1)
    shape = rest.split("_")
    if rule in ("rmc", "block"):
        return budgets[int(shape[1])]
    return int(shape[0]), int(shape[1])


def nfe_speedup(trials, label, steps=50):
    ratios = [steps / t["target_calls"] for t in trials if t["method"] == label and t.get("status") == "ok"]
    m = statistics.fmean(ratios)
    half = 1.96 * statistics.stdev(ratios) / len(ratios) ** 0.5 if len(ratios) > 1 else 0.0
    return m, m - half, m + half


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT / "results" / "rass" / "appendix-e4-wall-clock")
    p.add_argument("--runs", nargs="*", default=None, help="run directories under --root (default: both sizes)")
    p.add_argument("--md", type=Path, default=None)
    a = p.parse_args()
    runs = [(r, r) for r in a.runs] if a.runs else RUNS
    budgets = {sum(k ** l for l in range(1, d + 1)): (k, d) for k in range(2, 8) for d in (2, 3)}
    lines = []
    for run, name in runs:
        f = a.root / run / "runtime.json"
        if not f.exists() or '"summary"' not in f.read_text():
            continue
        r = json.loads(f.read_text())
        s, trials = r["summary"], r["trials"]
        std = s["standard"]["mean_seconds"]
        rows = {}
        for label, v in s.items():
            if label != "standard":
                rows.setdefault(config(label, budgets), {})[label.split("_")[0]] = (label, v)
        lines.append(f"\n### SD3.5-medium {name}, 8 GPUs (standard {std:.2f} s/image, "
                     f"n = {s['standard']['n']} prompts)\n")
        lines.append("| K | L | B | " + " | ".join(
            f"{m} s/img | {m} speed-up [95% CI] | {m} NFE | {m} NFE speed-up [95% CI]"
            for _, m in METHODS) + " |")
        lines.append("|" + "---|" * (3 + 4 * len(METHODS)))
        for k, depth in sorted(rows, key=lambda c: (c[1], c[0])):
            cells = []
            for key, _ in METHODS:
                hit = rows[(k, depth)].get(key)
                if hit is None:
                    cells += ["-"] * 4
                    continue
                label, v = hit
                lo, hi = v["speedup_prompt_bootstrap_95ci"]
                n, nlo, nhi = nfe_speedup(trials, label)
                cells += [f"{v['mean_seconds']:.2f}", f"{v['speedup_vs_standard']:.2f} [{lo:.2f}, {hi:.2f}]",
                          f"{v['mean_target_calls']:.1f}", f"{n:.3f} [{nlo:.3f}, {nhi:.3f}]"]
            b = sum(k ** l for l in range(1, depth + 1))
            lines.append(f"| {k} | {depth} | {b} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    print(text)
    if a.md:
        a.md.write_text(text + "\n")


if __name__ == "__main__":
    main()
