"""LaTeX runtime table for SD3.5 (benchmark_sd3_multi_gpu.py output) with mean +- SEM.

Standard time written once; speed-ups S = mean(std)/mean(method) +- delta-method SE
with the paired covariance (make_cifar_runtime_table.speedup); rows grouped by L.

    python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e4-wall-clock/make_sd3_runtime_table.py results/runtime/sd3_rass/sd3_512 --out t.tex
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from make_cifar_runtime_table import RULES, speedup  # noqa: E402

CAPTION = (r"SD3.5-medium runtime at $512\times512$ on NVIDIA RTX A6000 GPUs (100 prompts per configuration, "
           r"50 denoising steps, $\epsilon=0.8$, CFG scale 7, shift 3, bfloat16). Eight GPUs are available for "
           r"verification; only seven receive work at $B=7$. \emph{Std.} reports the mean seconds per image of the "
           r"one-GPU standard sampler; the other columns report the wall-clock speedup of each speculative method "
           r"over it, that is, the ratio of the mean times. All entries report the mean $\pm$ the standard error "
           r"over prompts; for speedups, the standard error accounts for the pairing of the two methods on the same "
           r"prompts. Bold marks the highest speedup in each row when it exceeds $\times 1$. Images are generated one "
           r"at a time; GPUs parallelize target-model evaluations of candidates for that image. The configured "
           r"verification budget $B$ includes the root and leaves. Timing includes cached conditioning upload, "
           r"initialization, denoising, VAE decoding, quantization and transfer to CPU; model loading, text encoding "
           r"and warmup are excluded.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--out", type=Path)
    p.add_argument("--label", default="tab:runtime-sd3-512")
    a = p.parse_args()
    r = json.loads((Path(a.run) / "runtime.json").read_text())
    t = defaultdict(dict)
    for row in r["trials"]:
        if row.get("status") == "ok":
            t[row["method"]][row["prompt_id"]] = row["generation_seconds"]
    std = t["standard"]
    s = np.array(list(std.values()))
    std_txt = f"${s.mean():.3f} \\pm {s.std(ddof=1) / np.sqrt(len(s)):.3f}$"
    cfg = {}                                    # (K, L) -> B
    by_budget = defaultdict(dict)               # B -> rule -> name
    for name, meta in r["methods"].items():
        if name == "standard":
            continue
        B = meta["drafted_budget"] + 1
        rule = name.split("_")[0]
        by_budget[B][rule] = name
        m = re.match(r"(dgrs|rass)_(\d+)_(\d+)_", name)
        if m:
            cfg[(int(m.group(2)), int(m.group(3)))] = B
    keys = sorted(cfg, key=lambda kl: (kl[1], kl[0]))
    nrows = len(keys)
    lines, prev_L = [], None
    for j, (K, L) in enumerate(keys):
        B = cfg[(K, L)]
        sp = {k: speedup(std, t[by_budget[B][k]]) for k in RULES}
        best = max(RULES, key=lambda k: sp[k][0])
        cells = []
        for k in RULES:
            body = f"\\times {sp[k][0]:.3f} \\pm {sp[k][1]:.3f}"
            cells.append(f"$\\mathbf{{{body}}}$" if (k == best and sp[k][0] > 1.0) else f"${body}$")
        nL = sum(1 for kl in keys if kl[1] == L)
        c0 = f"\\multirow{{{nrows}}}{{*}}{{{std_txt}}}" if j == 0 else ""
        c1 = f"\\multirow{{{nL}}}{{*}}{{{L}}}" if L != prev_L else ""
        if prev_L is not None and L != prev_L:
            lines.append(r"\cmidrule(l){2-8}")
        prev_L = L
        lines.append(f"{c0} & {c1} & {K} & {B} & " + " & ".join(cells) + r" \\")
    tex = (r"""\begin{table*}[t]
\centering
\caption{""" + CAPTION + r"""}
\label{""" + a.label + r"""}
\small
\setlength{\tabcolsep}{4pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}cccc*{4}{c}@{}}
\toprule
Std.\ (s) & $L$ & $K$ & $B$ & RMC & D-GRS & RASS & Block@parent \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\end{table*}
""")
    if a.out:
        a.out.write_text(tex)
    print(tex)


if __name__ == "__main__":
    main()
