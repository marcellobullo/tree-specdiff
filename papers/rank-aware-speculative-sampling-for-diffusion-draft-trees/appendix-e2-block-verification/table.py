"""Table 10: NFE speed-up of block verification against D-GRS and RMC on the EDM grids.

    python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e2-block-verification/table.py --datasets cifar10 ffhq

Joins the budget-matched grid of Section 5 (d-grs, rmc, rass; nearest prefetch;
``--baseline-root``) with the runs that ``run.sh`` writes (``--root``):
``*_block`` (block under the same nearest prefetch) and ``*_block-<prefetch>``
(block, rmc and d-grs under another drafter). Every cell shares (images, seeds, T, eps, budget B), so the
columns are directly comparable. Each entry is the mean per-image NFE speed-up
``E[N / C_i]`` with its standard error; ``--metric pooled`` prints the
batch-level ``N / sum C`` instead, and ``--metric wallclock`` the generation
time of the root's ``plain-target`` cell over the cell's (eager PyTorch, model
loading excluded; only meaningful when every cell ran on the same GPUs). The
gains compare the best block column with rmc and d-grs, i.e. every rule at its
best drafter. Also written as CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CONFIGS = ("K2_L3", "K2_L5", "K3_L4", "K4_L4")
# column -> (root suffix, rule directory, prefetch)
COLUMNS = {
    "rmc": ("", "rmc", "nearest"),
    "d-grs": ("", "d-grs", "nearest"),
    "rass": ("", "rass", "nearest"),
    "block": ("_block", "block", "nearest"),
    "block@parent": ("_block-parent", "block", "parent"),
    "block@none": ("_block-none", "block", "none"),
    # rmc / d-grs under block's best drafter: same drafter, so the gap to
    # block@parent is the drift reuse alone.
    "rmc@parent": ("_block-parent", "rmc", "parent"),
    "d-grs@parent": ("_block-parent", "d-grs", "parent"),
}
BLOCKS = ("block", "block@parent", "block@none")


def cell(run: Path, config: str, rule: str):
    """The meta.json of one cell; ``run`` is a folder <dataset>_n<N>_eps<eps>_budget<suffix>."""
    meta = run / config / rule / "meta.json"
    if config == "plain-target":
        meta = run / "plain-target" / "meta.json"
    if not meta.exists():
        return None
    return json.loads(meta.read_text())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", default=["cifar10", "ffhq"])
    p.add_argument("--eps", nargs="+", default=["0.1", "0.3", "0.6"])
    p.add_argument("--n", default="500", help="images per block cell, part of the root names")
    p.add_argument("--baseline-n", default="500",
                   help="images per rmc / d-grs / rass / plain-target cell (the existing grids)")
    p.add_argument("--metric", choices=("isolated", "pooled", "wallclock"), default="isolated")
    p.add_argument("--root", type=Path, default=REPO / "results/rass/appendix-e2-block-verification",
                   help="--out of run.sh")
    p.add_argument("--baseline-root", type=Path, default=REPO / "results/rass/section-5-pixel-space",
                   help="--out of section-5-pixel-space/run.sh (nearest-policy baselines)")
    args = p.parse_args()

    def run(dataset, eps, suffix):
        if not suffix:
            return args.baseline_root / f"{dataset}_n{args.baseline_n}_eps{eps}_budget"
        return args.root / f"{dataset}_n{args.n}_eps{eps}_budget{suffix}"

    rows = []
    for dataset in args.datasets:
        label = {"isolated": "NFE speed-up, E[N/C_i] +/- sem", "pooled": "NFE speed-up, N / sum C",
                 "wallclock": "wall-clock speed-up, target seconds / cell seconds"}[args.metric]
        print(f"\n{dataset}: {label} over the standard sampler, n={args.n} (baselines n={args.baseline_n}), T=100")
        print(f"{'eps':>4} {'cell':<6} {'B':>4} {'chain':>5} "
              + " ".join(f"{c:>15}" for c in COLUMNS)
              + "   best block vs rmc  vs d-grs")
        for eps in args.eps:
            for config in CONFIGS:
                metas = {c: cell(run(dataset, eps, suffix), config, rule)
                         for c, (suffix, rule, _) in COLUMNS.items()}
                target = cell(run(dataset, eps, ""), "plain-target", "")
                # The tree's own budget: a chain's is capped at the step count.
                ref = metas["d-grs"] or next((m for m in metas.values() if m), None)
                if ref is None:
                    continue
                chain = next((m.get("chain_depth") for c, m in metas.items()
                              if m and c != "d-grs" and m.get("chain_depth")), None)
                values = {}
                for c, m in metas.items():
                    if m is None:
                        continue
                    wallclock = target["seconds"] / m["seconds"] if target else None
                    if args.metric == "isolated":
                        values[c] = (m["mean_isolated_speedup"], m.get("sem_isolated_speedup", 0.0))
                    elif args.metric == "pooled":
                        values[c] = (m["speedup"], 0.0)
                    elif wallclock is not None:
                        values[c] = (wallclock, 0.0)
                    rows.append({"dataset": dataset, "eps": eps, "cell": config,
                                 "rule": COLUMNS[c][1], "prefetch": COLUMNS[c][2],
                                 "proposal_budget": m.get("proposal_budget"),
                                 "chain_depth": m.get("chain_depth"),
                                 "mean_isolated_speedup": m["mean_isolated_speedup"],
                                 "sem_isolated_speedup": m.get("sem_isolated_speedup"),
                                 "pooled_speedup": m["speedup"],
                                 "acceptance_rate": m.get("acceptance_rate"),
                                 "seconds": m.get("seconds"),
                                 "target_seconds": target and target.get("seconds"),
                                 "wallclock_speedup": wallclock,
                                 "num_processes": m.get("num_processes")})
                fmt = lambda c: (f"{values[c][0]:.3f}+/-{values[c][1]:.3f}" if c in values
                                 else "-")
                best = max((c for c in BLOCKS if c in values), key=lambda c: values[c][0],
                           default=None)
                gain = lambda b: (f"{100 * (values[best][0] / values[b][0] - 1):+.1f}%"
                                  if best and b in values else "-")
                print(f"{eps:>4} {config:<6} {ref.get('proposal_budget') or '':>4} "
                      f"{chain or '':>5} " + " ".join(f"{fmt(c):>15}" for c in COLUMNS)
                      + f"   {gain('rmc'):>18}  {gain('d-grs'):>7}")

    out = args.root / f"block_summary_n{args.n}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
