"""Tables of the RMC / D-GRS / RASS / block@parent wall-clock runs.

    python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e4-wall-clock/summarize_rass_runtime.py [--root results/rass/appendix-e4-wall-clock] [--md out.md]

For each GPU set, dataset and eps: per method and drafted budget B, the mean
seconds per image, the wall-clock speed-up over the standard sampler (mean
standard time / mean method time, paired images, 95% bootstrap CI) and the mean
target calls (NFE). The standard sampler's time is reported in each header.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
METHODS = (("rmc", "RMC"), ("dgrs", "D-GRS"), ("rass", "RASS"), ("block", "Block@parent"))
# Subfolders of --root, one per GPU set; "" is --root itself (the layout of run.sh).
SETS = (("", "GPUs of run.sh"), ("rass_gpus8", "8 GPUs"), ("rass_gpus4_4-7", "4 GPUs (4-7, one socket)"))


def budget(label):
    rule, rest = label.split("_", 1)
    shape = rest.split("_")
    if rule in ("rmc", "block"):
        return int(shape[1])
    if len(shape) >= 3 and shape[1].isdigit() and "-" not in shape[0]:
        k, depth = int(shape[0]), int(shape[1])
        return sum(k ** l for l in range(1, depth + 1))
    widths, total, n = [int(w) for w in shape[0].split("-")], 0, 1
    for w in widths:
        n *= w
        total += n
    return total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT / "results" / "rass" / "appendix-e4-wall-clock")
    p.add_argument("--md", type=Path, default=None)
    a = p.parse_args()
    lines = []
    for tag, name in SETS:
        for dataset in ("cifar", "ffhq"):
            for eps in ("0.1", "0.3", "0.6"):
                f = a.root / tag / f"{dataset}_e{eps}" / "runtime.json"
                if not f.exists() or '"summary"' not in f.read_text():
                    continue
                s = json.loads(f.read_text())["summary"]
                std = s["standard"]["mean_seconds"]
                rows = {}
                for label, v in s.items():
                    if label == "standard":
                        continue
                    rule = label.split("_")[0]
                    rows.setdefault(budget(label), {})[rule] = v
                lines.append(f"\n### {name}, {'CIFAR-10' if dataset == 'cifar' else 'FFHQ'}, eps={eps} "
                             f"(standard {std:.3f} s/image)\n")
                lines.append("| B | " + " | ".join(f"{m} s/img | {m} speed-up [95% CI] | {m} NFE"
                                                     for _, m in METHODS) + " |")
                lines.append("|" + "---|" * (1 + 3 * len(METHODS)))
                for b in sorted(rows):
                    cells = []
                    for key, _ in METHODS:
                        v = rows[b].get(key)
                        if v is None:
                            cells += ["-", "-", "-"]
                            continue
                        lo, hi = v["speedup_prompt_bootstrap_95ci"]
                        cells += [f"{v['mean_seconds']:.3f}",
                                  f"{v['speedup_vs_standard']:.2f} [{lo:.2f}, {hi:.2f}]",
                                  f"{v['mean_target_calls']:.1f}"]
                    lines.append(f"| {b} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    print(text)
    if a.md:
        a.md.write_text(text + "\n")


if __name__ == "__main__":
    main()
