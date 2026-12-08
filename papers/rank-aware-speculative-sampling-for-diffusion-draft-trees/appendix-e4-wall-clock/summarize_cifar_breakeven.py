"""Break-even table for the CIFAR-10 multi-GPU wall-clock runs (benchmark_edm_multi_gpu.py).

For each epsilon directory (cifar_e<eps>/runtime.json + benchmark.log):
  * checks: all trials ok, 100 images x every method, evaluated_budget == B (root
    included) for every speculative method, standard gpu_calls == [100, 0, 0, 0],
    and the number of preloaded rank weights in the log;
  * mean generation_seconds per method, wall-clock speed-up = mean(standard) /
    mean(method), paired 95% bootstrap interval (same image ids resampled for both,
    10,000 resamples);
  * break-even per (eps, method): adjacent tested budgets whose speed-ups lie on
    both sides of 1.0x (a bracket, no interpolation); an interval containing 1.0x
    is flagged inconclusive.

    python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e4-wall-clock/summarize_cifar_breakeven.py \\
        results/runtime/cifar_breakeven_gpus0-3/20261109 --label "4 GPUs (0--3)"
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

RULES = (("rmc", "RMC"), ("dgrs", "D-GRS"), ("rass", "RASS"), ("block", "Block@parent"))


def parse_name(name):
    """method label -> (rule, tree spec or None, drafted budget or None)."""
    m = re.match(r"(rmc|block)_1_(\d+)_1(?:_parent)?_\d+gpu$", name)
    if m:
        return m.group(1), None, int(m.group(2))
    m = re.match(r"(dgrs|rass)_(.+)_1_\d+gpu$", name)
    if m:
        spec = m.group(2)
        return m.group(1), spec.replace("_", ":") if "-" not in spec else spec, None
    return None


def load(path, expect_images, expect_weights):
    rep = json.loads((path / "runtime.json").read_text())
    log = (path / "benchmark.log").read_text() if (path / "benchmark.log").exists() else ""
    times = defaultdict(dict)
    bad = [t for t in rep["trials"] if t.get("status") != "ok"]
    for t in rep["trials"]:
        if t.get("status") == "ok":
            times[t["method"]][t["prompt_id"]] = t["generation_seconds"]
    checks = []
    n_methods = len(rep["methods"])
    ok_trials = sum(len(v) for v in times.values())
    checks.append((f"{ok_trials} ok timings (expected {n_methods * expect_images}), {len(bad)} failed",
                   not bad and ok_trials == n_methods * expect_images))
    full = all(len(times[m]) == expect_images for m in rep["methods"])
    checks.append((f"every method has {expect_images} images", full))
    std_calls = {tuple(t["gpu_calls"]) for t in rep["trials"] if t["method"] == "standard"}
    n_gpu = rep["num_gpus"]
    want = tuple([100] + [0] * (n_gpu - 1))
    checks.append((f"standard gpu_calls {sorted(std_calls)} == {list(want)}", std_calls == {want}))
    m = re.search(r"rank weights: (\d+) preloaded", log)
    got = int(m.group(1)) if m else None
    checks.append((f"rank weights preloaded: {got} (expected {expect_weights})",
                   expect_weights is None or got == expect_weights))
    # tree shape per drafted budget, from the tree methods
    shape = {}
    for name, meta in rep["methods"].items():
        p = parse_name(name)
        if p and p[1]:
            shape[meta["drafted_budget"]] = p[1]
    methods = defaultdict(dict)     # B -> rule -> method name
    budgets_ok = True
    for name, meta in rep["methods"].items():
        p = parse_name(name)
        if not p:
            continue
        B = meta["drafted_budget"] + 1
        budgets_ok &= meta["evaluated_budget"] == B
        methods[B][p[0]] = name
    checks.append(("evaluated_budget == B (root included) for every speculative method", budgets_ok))
    return rep, times, methods, shape, checks


def boot(std, method, ids, rng, n):
    s = np.array([std[i] for i in ids])
    a = np.array([method[i] for i in ids])
    idx = rng.integers(0, len(ids), size=(n, len(ids)))
    r = s[idx].mean(1) / a[idx].mean(1)
    return s.mean() / a.mean(), np.percentile(r, [2.5, 97.5])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("--label", default="4 GPUs (0--3)")
    p.add_argument("--eps", nargs="+", default=["0.3", "0.1", "0.6"])
    p.add_argument("--images", type=int, default=100)
    p.add_argument("--rank-weights", type=int, default=21663)
    p.add_argument("--resamples", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    md, tex, out = [], [], {}
    tex += [r"\begin{tabular}{llllllll}", r"\toprule",
            rf"\multicolumn{{8}}{{l}}{{\textbf{{{a.label}}}}} \\",
            r"$\varepsilon$ & $B$ & Tree & Standard & RMC & D-GRS & RASS & Block@parent \\", r"\midrule"]
    for eps in sorted(a.eps, key=float):
        d = a.base / f"cifar_e{eps}"
        if not (d / "runtime.json").exists():
            md.append(f"## eps = {eps}: missing\n")
            continue
        rep, times, methods, shape, checks = load(d, a.images, a.rank_weights)
        rng = np.random.default_rng(a.seed)
        std = times["standard"]
        ids = sorted(std)
        std_mean = float(np.mean([std[i] for i in ids]))
        md.append(f"## eps = {eps} ({a.label}), standard {std_mean:.3f} s/image\n")
        md += [f"- [{'x' if ok else ' '}] {c}" for c, ok in checks]
        md.append("")
        md.append("| B | tree | " + " | ".join(n for _, n in RULES) + " |")
        md.append("|---|---|" + "---|" * len(RULES))
        res = {}
        first = True
        for B in sorted(methods):
            cells_md, cells_tex = [], []
            for rule, nice in RULES:
                name = methods[B].get(rule)
                if name is None or len(times[name]) == 0:
                    cells_md.append("—")
                    cells_tex.append("--")
                    continue
                common = [i for i in ids if i in times[name]]
                sp, (lo, hi) = boot(std, times[name], common, rng, a.resamples)
                mean = float(np.mean([times[name][i] for i in common]))
                res[(rule, B)] = dict(method=name, mean_seconds=mean, speedup=sp, ci=[lo, hi], n=len(common))
                flag = "*" if lo <= 1.0 <= hi else ""
                cells_md.append(f"{mean:.3f} ({sp:.2f}× [{lo:.2f}, {hi:.2f}]){flag}")
                cells_tex.append(f"{mean:.3f} ({sp:.2f}$\\times$)")
            md.append(f"| {B} | {shape.get(B - 1, '?')} | " + " | ".join(cells_md) + " |")
            eps_cell = eps if first else ""
            std_cell = f"{std_mean:.3f}" if first else ""
            tex.append(f"{eps_cell} & {B} & \\texttt{{{shape.get(B - 1, '?')}}} & {std_cell} & "
                       + " & ".join(cells_tex) + r" \\")
            first = False
        tex.append(r"\midrule")
        md.append("\nMean generation seconds per image (wall-clock speed-up vs the 1-GPU standard sampler "
                  "[paired 95% bootstrap]); * = interval contains 1.0×.\n")
        md.append(f"### Break-even, eps = {eps}\n")
        for rule, nice in RULES:
            pts = [(B, res[(rule, B)]) for B in sorted(methods) if (rule, B) in res]
            if not pts:
                continue
            brackets = []
            for (b0, r0), (b1, r1) in zip(pts, pts[1:]):
                if (r0["speedup"] - 1) * (r1["speedup"] - 1) < 0:
                    inc = [b for b, r in ((b0, r0), (b1, r1)) if r["ci"][0] <= 1.0 <= r["ci"][1]]
                    brackets.append(
                        f"between B={b0} ({shape.get(b0 - 1)}, {r0['speedup']:.2f}×) and "
                        f"B={b1} ({shape.get(b1 - 1)}, {r1['speedup']:.2f}×)"
                        + (f" — inconclusive: interval contains 1.0× at B={', '.join(map(str, inc))}"
                           if inc else ""))
            near = [f"B={b} ({r['speedup']:.2f}× [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}])"
                    for b, r in pts if r["ci"][0] <= 1.0 <= r["ci"][1]]
            if brackets:
                line = "; ".join(brackets)
            else:
                side = "above" if pts[0][1]["speedup"] > 1 else "below"
                line = (f"no crossover observed: all tested budgets {side} 1.0× "
                        f"(B={pts[0][0]}: {pts[0][1]['speedup']:.2f}×, B={pts[-1][0]}: {pts[-1][1]['speedup']:.2f}×)")
            if near and not brackets:
                line += "; interval contains 1.0× at " + ", ".join(near)
            md.append(f"- **{nice}**: {line}")
        md.append("")
        out[eps] = {"standard_mean_seconds": std_mean, "checks": [[c, ok] for c, ok in checks],
                    "methods": {f"{r}_{B}": v for (r, B), v in res.items()}}
    tex[-1] = r"\bottomrule"
    tex.append(r"\end{tabular}")
    (a.base / "breakeven.md").write_text("\n".join(md) + "\n")
    (a.base / "breakeven_table.tex").write_text("\n".join(tex) + "\n")
    (a.base / "breakeven.json").write_text(json.dumps(out, indent=1))
    print("\n".join(md))
    print("\n".join(tex))


if __name__ == "__main__":
    main()
