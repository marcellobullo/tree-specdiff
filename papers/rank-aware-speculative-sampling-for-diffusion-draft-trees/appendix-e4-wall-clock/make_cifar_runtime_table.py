"""LaTeX runtime table (CIFAR-10 or FFHQ, one GPU layout) with mean +- SEM.

Reads <dir>/<dataset>_e<eps>/runtime.json from one or more runs of
benchmark_edm_multi_gpu.py measured on the same GPUs, merges their budgets per eps
(each budget must come from a run of the same layout; the standard baseline of the
run that measured the budget is used for its speed-ups) and writes:

  Std. (s)    mean +- SEM of the one-GPU standard sampler over images
  method      speed-up S = mean(std) / mean(method), +- its standard error by the
              delta method with the paired covariance over the same images:
              Var(S) ~= S^2 [Var(m_s)/m_s^2 + Var(m_x)/m_x^2 - 2 Cov(m_s, m_x)/(m_s m_x)]

    python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e4-wall-clock/make_cifar_runtime_table.py \\
        results/runtime/cifar_breakeven_gpus0-3/20261110_b15 \\
        results/runtime/cifar_breakeven_gpus0-3/20261109 --out table.tex
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

RULES = ("rmc", "dgrs", "rass", "block")


def budget(name, meta):
    if re.match(r"(rmc|block|dgrs|rass)_", name):
        return meta["drafted_budget"] + 1
    return None


def load(run_dir, eps, dataset):
    r = json.loads((Path(run_dir) / f"{dataset}_e{eps}" / "runtime.json").read_text())
    t = defaultdict(dict)
    for row in r["trials"]:
        if row.get("status") == "ok":
            t[row["method"]][row["prompt_id"]] = row["generation_seconds"]
    out = {}
    std = t["standard"]
    for name, meta in r["methods"].items():
        B = budget(name, meta)
        if B is None:
            continue
        rule = name.split("_")[0]
        out[(B, rule)] = t[name]
    return std, out


def speedup(std, method):
    ids = sorted(set(std) & set(method))
    s = np.array([std[i] for i in ids])
    x = np.array([method[i] for i in ids])
    n = len(ids)
    ms, mx = s.mean(), x.mean()
    S = ms / mx
    vs, vx = s.var(ddof=1) / n, x.var(ddof=1) / n
    c = np.cov(s, x, ddof=1)[0, 1] / n
    se = S * np.sqrt(max(vs / ms**2 + vx / mx**2 - 2 * c / (ms * mx), 0.0))
    return S, se


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--eps", nargs="+", default=["0.1", "0.3", "0.6"])
    p.add_argument("--out", type=Path)
    p.add_argument("--dataset", default="cifar", choices=("cifar", "ffhq"))
    a = p.parse_args()
    lines = []
    for e in a.eps:
        rows = {}
        for run in a.runs:
            if not (Path(run) / f"{a.dataset}_e{e}" / "runtime.json").exists():
                continue
            std, methods = load(run, e, a.dataset)
            s = np.array(list(std.values()))
            std_txt = f"{s.mean():.3f} \\pm {s.std(ddof=1) / np.sqrt(len(s)):.3f}"
            for (B, rule), method in methods.items():
                rows.setdefault(B, {"std": std_txt, "run": run})
                if rows[B]["run"] != run:
                    continue                      # first run listed wins for a budget
                rows[B][rule] = speedup(std, method)
        stds = {rows[B]["std"] for B in rows}
        assert len(stds) == 1, f"eps {e}: budgets from runs with different baselines"
        n = len(rows)
        for j, B in enumerate(sorted(rows)):
            r = rows[B]
            best = max(RULES, key=lambda k: r[k][0])
            cells = []
            for k in RULES:
                S, se = r[k]
                body = f"\\times {S:.3f} \\pm {se:.3f}"
                cells.append(f"$\\mathbf{{{body}}}$" if (k == best and S > 1.0) else f"${body}$")
            head = (f"\\multirow{{{n}}}{{*}}{{{e}}} & \\multirow{{{n}}}{{*}}{{${r['std']}$}}" if j == 0
                    else " & ")
            lines.append(f"{head} & {B} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    body = "\n".join(lines[:-1])
    NAME = {"cifar": "CIFAR-10", "ffhq": "FFHQ"}[a.dataset]
    tex = r"""\begin{table*}[t]
\centering
\caption{""" + NAME + r""" runtime on four NVIDIA RTX A6000 GPUs (100 images per configuration, 100 denoising steps). \emph{Std.} reports the mean seconds per image of the one-GPU standard sampler; the other columns report the wall-clock speedup of each speculative method over it, that is, the ratio of the mean times. All entries report the mean $\pm$ the standard error over images; for speedups, the standard error accounts for the pairing of the two methods on the same images. Bold marks the highest speedup in each row when it exceeds $\times 1$. Images are generated one at a time; the four GPUs parallelize target-model evaluations of candidates for that image. The configured verification budget $B$ includes the root and leaves. Timing includes initialization, denoising, quantization and transfer of the image to CPU; model loading and warmup are excluded.}
\label{tab:runtime-""" + a.dataset + r"""}
\small
\setlength{\tabcolsep}{4pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}ccc*{4}{c}@{}}
\toprule
$\epsilon$ & Std.\ (s) & $B$ & RMC & D-GRS & RASS & Block@parent \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\end{table*}
"""
    if a.out:
        a.out.write_text(tex)
    print(tex)


if __name__ == "__main__":
    main()
