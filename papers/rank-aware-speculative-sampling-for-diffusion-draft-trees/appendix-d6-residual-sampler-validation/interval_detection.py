"""Appendix D.6.1, Table 7: does the 513-point crossing scan miss residual mass? (CPU only)

Uses the inverse-CDF residual of ``specdiff.verifiers.rass`` (``residual_method=
"inverse_cdf"``, 513-point crossing scan), the method of the paper's Section 5. For every (delta, K, policy) it builds the production
residual (513 scan points), a reference residual from the same code with 200,001 scan
points, and an independent total-variation value TV = int (f - g)_+ by trapezoidal
quadrature on 400,001 points, and records per case:

  residual mass (reference), absolute and relative missed mass (reference - production),
  |production - quadrature| / quadrature, and the number of residual intervals found by
  each scan.

The absolute missed mass bounds the total-variation distance between the implemented
and the exact scalar output law of one verification.

    python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-d6-residual-sampler-validation/interval_detection.py --out results/residual_scan_check
"""
import argparse
import csv
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from specdiff.verifiers import rass  # noqa: E402

DELTAS = np.unique(np.r_[np.geomspace(1e-3, 0.1, 30), np.linspace(0.1, 12, 240), np.geomspace(12.5, 70, 20)])


def residual(delta, weights, points):
    rass._SCAN_POINTS = points
    return rass._ResidualCDF(float(delta), tuple(weights))


def one(job):
    policy, k, d = job
    w = tuple(rass.rank_weights(float(d), k, policy))
    a = residual(d, w, 513)
    b = residual(d, w, 200_001)
    lo, hi = a.bounds
    s = np.linspace(lo, hi, 400_001)
    f = np.exp(-0.5 * (s - d) ** 2) / math.sqrt(2 * math.pi)
    g = np.exp(-0.5 * s ** 2) / math.sqrt(2 * math.pi) * np.exp(a.selected.log_beta_many(s))
    tv = float(np.trapezoid(np.clip(f - g, 0, None), s))
    return dict(policy=policy, K=k, delta=float(d), residual_mass=b.total,
                missed_abs=b.total - a.total,
                missed_rel=(b.total - a.total) / b.total if b.total > 0 else 0.0,
                quad_rel=abs(a.total - tv) / tv if tv > 0 else 0.0,
                spans_513=len(a.spans), spans_ref=len(b.spans))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--ks", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    p.add_argument("--policies", nargs="+", default=["optimized", "max", "uniform"])
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(pol, k, d) for pol in a.policies for k in a.ks for d in DELTAS]
    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = pool.map(one, jobs, chunksize=8)
    with open(a.out / "cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for pol in a.policies:
        for k in a.ks:
            r = [x for x in rows if x["policy"] == pol and x["K"] == k]
            summary[f"{pol}_K{k}"] = dict(
                cases=len(r), max_missed_abs=max(abs(x["missed_abs"]) for x in r),
                max_missed_rel=max(abs(x["missed_rel"]) for x in r),
                max_quad_rel=max(x["quad_rel"] for x in r),
                max_spans=max(x["spans_ref"] for x in r),
                span_mismatches=sum(x["spans_513"] != x["spans_ref"] for x in r))
    (a.out / "summary.json").write_text(json.dumps(dict(verifier=rass.__file__, cases=len(rows),
                                                        seconds=time.time() - t0, summary=summary), indent=1))
    print(f"{len(rows)} cases in {time.time() - t0:.0f}s")
    for key, v in summary.items():
        print(f"{key:14s} missed abs {v['max_missed_abs']:.2e} rel {v['max_missed_rel']:.2e} "
              f"quad {v['max_quad_rel']:.2e} spans {v['max_spans']} mismatches {v['span_mismatches']}/{v['cases']}")


if __name__ == "__main__":
    main()
