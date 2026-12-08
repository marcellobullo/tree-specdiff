"""Print the ODE-vs-SDE table from a ``clip.py`` report.

    python papers/accelerating-diffusion-sampling-via-speculative-draft-trees/rebuttal-ode-vs-sde/table.py results/sd3/ode_vs_sde/n100/clip_report.json

One row per cell: churn, grid size T, mean target calls per image (NFE, CFG
pairs counted once), CLIP score, and the paired delta against the report's
baseline. NFE is the mean per-image call count plus any endpoint steps the
sampler ran outside the counted rounds (two for cells made under the older
"split" endpoint policy, none under "in_sampler").
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

BASELINE = "target_eps0.8_T50"


def nfe_per_image(meta: dict) -> float:
    totals = meta.get("metric_totals", {})
    calls = totals.get("target_calls_per_trajectory") or totals.get("rounds_per_trajectory")
    outside = meta["total_steps"] - meta["speculative_steps"]
    if not calls:
        return float(meta["total_steps"])
    return statistics.mean(calls) + outside


def main(path: str) -> None:
    report = json.loads(Path(path).read_text())
    rows = []
    for cell, entry in report["runs"].items():
        meta = json.loads((Path(cell) / "meta.json").read_text())
        rule = meta["rule"]
        if rule != "target":
            rule += f" K={meta['branching']} L={meta['lookahead']}"
        rows.append((meta["eps"], meta["total_steps"], rule, nfe_per_image(meta),
                     entry, Path(cell).name))
    rows.sort(key=lambda r: (r[0], r[1], r[2] != "target"))

    print(f"{'eps':>5} {'T':>3} {'rule':<16} {'NFE/img':>7} {'CLIP':>15} "
          f"{'paired delta':>17} {'z':>6}  n    cell")
    for eps, T, rule, nfe, e, name in rows:
        clip = f"{e['clip_score_mean']:.3f} +/- {e['clip_score_sem']:.3f}"
        p = e.get("paired")
        delta = (f"{p['paired_mean_delta']:+.3f} +/- {p['paired_sem']:.3f}"
                 if p else "baseline" if name == BASELINE else "not paired")
        z = f"{p['z']:+.2f}" if p else ""
        print(f"{eps:>5g} {T:>3d} {rule:<16} {nfe:>7.2f} {clip:>15} {delta:>17} {z:>6}"
              f"  {e['num_images']:<4d} {name}")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("report", help="clip_report.json of specdiff.metrics.clip")
    main(p.parse_args().report)
