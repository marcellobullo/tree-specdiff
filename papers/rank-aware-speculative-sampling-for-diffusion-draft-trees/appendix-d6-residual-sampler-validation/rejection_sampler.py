"""Appendix D.6.3, Table 9: is the rejection residual sampler exact? (CPU only)

The RASS verifier with ``residual_method="rejection"`` (the library default)
draws the residual by proposing S ~ N(delta, 1) and keeping it with probability
a(S) = (1 - p_omega(S)/q_delta(S))_+, in blocks of 32, up to 10,000 trials; after
that it falls back to the inverse-CDF sampler (513-point crossing search).
The kept law is r_omega exactly if a is evaluated exactly. Two error sources remain:

  E_a  error in the evaluated acceptance function. With a' the implemented and a the
       exact function, the output law of one verification is within
       int q_delta |a' - a| ds in total variation (proof in the appendix text).
  E_fb the fallback, used with probability P_fb = (1 - eta)^10000 per correction.
       Its contribution to the output law is at most eta * P_fb * TV(fallback, r_omega),
       with TV(fallback, r_omega) = m/eta for a pure omission (m from a 200,001-point
       reference search) and bounded by 1 otherwise.

Part A (sweep): E_a against the independent reference (residual_reference.py) on a
200,001-point grid over delta +- 12, P_fb, and the bound E_a + E_fb, for the 4,335
configurations of residual_scan_check.py plus optimized weights at K = 8, 10, 15.

Part B (panel, Monte Carlo): (B1) n direct draws of the implemented rejection sampler,
KS against the reference residual CDF, mean trials against the exact mean of the capped
geometric law, number of fallbacks; (B2) the complete optimized verifier with the
rejection correction on a 2-D node (as residual_sampler_check.py), KS of the e1 and e2
components and the acceptance rate.

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 nice -n 19 taskset -c 24-47 \\
        python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-d6-residual-sampler-validation/rejection_sampler.py --out results/residual_rejection_check
"""
import argparse, json, math, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.special import log_ndtr, logsumexp, betaln, ndtr

ROOT = Path(__file__).resolve().parents[3]
from specdiff.types import VerifyRequest  # noqa: E402
from specdiff.verifiers import rass  # noqa: E402
from specdiff.testing.rass_reference import Reference  # noqa: E402

DELTAS = np.unique(np.r_[np.geomspace(1e-3, 0.1, 30), np.linspace(0.1, 12, 240), np.geomspace(12.5, 70, 20)])
CAP = rass.DEFAULT_REJECTION_TRIAL_CAP
LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)


# ------------------------------------------------------------------ part A
def log_beta_ref(s, w):
    """Independent log beta_omega(Phi(s)) (order-statistic mixture, log Phi / log Phi^c)."""
    K = len(w)
    lu, lv = log_ndtr(s), log_ndtr(-s)
    terms = [math.log(x) + r * lu + (K - 1 - r) * lv - betaln(r + 1, K - r) for r, x in enumerate(w) if x > 0]
    return logsumexp(np.stack(terms), axis=0)


def accept(log_beta, s, d):
    return -np.expm1(np.minimum(0.0, log_beta - d * (s - 0.5 * d)))


def sweep_one(job):
    policy, k, d = job
    w = tuple(rass.rank_weights(float(d), k, policy))
    s = np.linspace(d - 12.0, d + 12.0, 200_001)
    q = np.exp(-0.5 * (s - d) ** 2 - LOG_SQRT_2PI)
    a_impl = accept(rass._log_beta_accurate_many(rass._selected_density(w), s), s, d)
    a_ref = accept(log_beta_ref(s, w), s, d)
    e_a = float(np.trapezoid(q * np.abs(a_impl - a_ref), s))
    eta = float(np.trapezoid(q * a_ref, s))
    p_fb = math.exp(CAP * math.log1p(-eta)) if eta < 1 else 0.0
    old = rass._SCAN_POINTS
    try:
        rass._SCAN_POINTS = 513
        fb = rass._ResidualCDF(float(d), w)
        rass._SCAN_POINTS = 200_001
        ref = rass._ResidualCDF(float(d), w)
    finally:
        rass._SCAN_POINTS = old
    m = ref.total - fb.total
    pure = len(fb.spans) < len(ref.spans) or fb.spans == ref.spans or abs(m) < 1e-12
    tv_fb = abs(m) / ref.total if (pure and ref.total > 0) else 1.0
    return dict(policy=policy, K=k, delta=float(d), eta=eta, e_a=e_a,
                e_a_rel=e_a / eta if eta > 0 else 0.0, p_fallback=p_fb,
                fallback_tv=tv_fb, e_fb=eta * p_fb * tv_fb, bound=e_a + eta * p_fb * tv_fb)


# ------------------------------------------------------------------ part B
UNCAPPED = 10 ** 15          # --uncapped: pure rejection, the cap is never reached


def capped_geometric_mean(eta, cap=CAP):
    """E[min(G, cap)] for G ~ Geometric(eta) on {1, 2, ...}."""
    return (1 - (1 - eta) ** cap) / eta if eta > 0 else float(cap)


def ks(x, cdf):
    r = stats.kstest(x, cdf)
    return float(r.statistic), float(r.pvalue)


def panel_one(case):
    t0 = time.time()
    k, d, policy, n_direct, n_verify, seed = (case[x] for x in ("K", "delta", "policy", "direct", "verify", "seed"))
    cap = case.get("cap", CAP)
    rass._REJECTION_BLOCK = case.get("block", rass._REJECTION_BLOCK)   # block size: same law, faster
    w = tuple(rass.rank_weights(d, k, policy))
    ref = Reference(d, w)
    ref_cdf = np.vectorize(ref.cdf)
    out = dict(case=case["name"], K=k, delta=d, policy=policy, eta=ref.total, spans=len(ref.spans))
    # B1: the rejection sampler alone
    gen = np.random.Generator(np.random.PCG64(seed))
    draws, trials = np.empty(n_direct), np.empty(n_direct, np.int64)
    for i in range(n_direct):
        draws[i], trials[i] = rass._residual_by_rejection(d, w, gen, cap)
    out.update(direct_n=n_direct, direct_ks=ks(draws, ref_cdf),
               direct_dkw=math.sqrt(math.log(40) / (2 * n_direct)),
               trials_mean=float(trials.mean()), trials_expected=capped_geometric_mean(ref.total, cap),
               trials_max=int(trials.max()), fallbacks=int((trials >= cap).sum()), cap=cap,
               p_fallback=(1 - ref.total) ** cap)
    # B2: the complete optimized verifier with the rejection correction
    if n_verify:
        ver = rass.RankSelectionCoupling(rank_policy=policy, residual_method="rejection",
                                         residual_max_trials=cap)
        cand, dec = np.random.default_rng(seed + 1), np.random.default_rng(seed + 2)
        mu_p, mu_q = np.zeros(2), np.array([d, 0.0])
        s1, s2, acc = np.empty(n_verify), np.empty(n_verify), np.empty(n_verify, bool)
        for t in range(n_verify):
            res = ver(VerifyRequest(step=0, proposal_mean=mu_p, target_mean=mu_q, sigma=1.0,
                                    children=cand.standard_normal((k, 2)), parent_state=mu_p, rng=dec))
            s1[t], s2[t], acc[t] = res.state[0], res.state[1], res.accepted
        alpha = 1.0 - ref.total
        out.update(verify_n=n_verify, verify_dkw=math.sqrt(math.log(40) / (2 * n_verify)),
                   ks_e1=ks(s1, lambda v: ndtr(np.asarray(v) - d)),
                   ks_e2=ks(s2, lambda v: ndtr(np.asarray(v))),
                   ks_corrected_vs_residual=ks(s1[~acc], ref_cdf) if (~acc).sum() > 1 else None,
                   acceptance_empirical=float(acc.mean()), acceptance_exact=alpha,
                   acceptance_z=float((acc.mean() - alpha) / math.sqrt(max(alpha * (1 - alpha), 1e-300) / n_verify)),
                   corrected=int((~acc).sum()))
    out["seconds"] = time.time() - t0
    print(f"done {case['name']} ({out['seconds']:.0f}s)", flush=True)
    return out


def panel(n, quantile_results: Path, seed_offset=0, only=None, uncapped=False):
    """The D.6.2 configurations (from quantile_accuracy.py) and two failures of the scan."""
    v2 = json.loads((quantile_results / "results.json").read_text())["rows"]
    cases = [dict(name=r["case"], K=r["K"], delta=r["delta"], policy=r["policy"]) for r in v2]
    cases += [dict(name="K10 worst inverse-CDF failure (merged span)", K=10, delta=1.892468619246862, policy="optimized"),
              dict(name="K15 worst relative inverse-CDF failure", K=15, delta=0.0018873918221350976, policy="optimized")]
    for i, c in enumerate(cases):
        tiny = c["delta"] < 0.01
        c.update(seed=5000 + 10 * i + seed_offset, direct=10_000 if tiny else n, verify=0 if tiny else n)
        if uncapped:
            c.update(cap=UNCAPPED, block=4096 if tiny else 32)
    return [c for i, c in enumerate(cases) if only is None or i in only]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--n", type=int, default=1_000_000)
    p.add_argument("--parts", nargs="+", default=["A", "B"])
    p.add_argument("--seed-offset", type=int, default=0, help="replicate part B with fresh seeds")
    p.add_argument("--cases", type=int, nargs="*", default=None, help="indices of the panel to run")
    p.add_argument("--uncapped", action="store_true", help="pure rejection: no proposal cap, no fallback")
    p.add_argument("--quantile-results", type=Path, default=Path("results/d6_quantile_accuracy"),
                   help="--out of quantile_accuracy.py, whose configurations part B reuses")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if "A" in a.parts:
        t0 = time.time()
        jobs = [(pol, k, d) for pol in ("optimized", "max", "uniform") for k in (2, 3, 4, 5, 6) for d in DELTAS]
        jobs += [("optimized", k, d) for k in (8, 10, 15) for d in DELTAS]
        with Pool(a.workers) as pool:
            rows = pool.map(sweep_one, jobs, chunksize=8)
        summ = {}
        for pol in ("optimized", "max", "uniform"):
            for k in (2, 3, 4, 5, 6, 8, 10, 15):
                r = [x for x in rows if x["policy"] == pol and x["K"] == k]
                if r:
                    summ[f"{pol}_K{k}"] = {x: max(y[x] for y in r) for x in ("e_a", "e_a_rel", "p_fallback", "e_fb", "bound")}
        (a.out / "sweep.json").write_text(json.dumps(dict(cap=CAP, rows=rows, summary=summ), indent=1))
        print(f"part A: {len(rows)} configurations in {time.time() - t0:.0f}s")
        for key, v in summ.items():
            print(f"{key:14s} E_a {v['e_a']:.1e} (rel {v['e_a_rel']:.1e})  P_fb {v['p_fallback']:.1e}  "
                  f"E_fb {v['e_fb']:.1e}  bound {v['bound']:.1e}", flush=True)
    if "B" in a.parts:
        with Pool(a.workers) as pool:
            rows = pool.map(panel_one, panel(a.n, a.quantile_results, a.seed_offset, a.cases, a.uncapped), chunksize=1)
        (a.out / f"panel{'_uncapped' if a.uncapped else ''}{'' if not a.seed_offset else f'_seed{a.seed_offset}'}.json").write_text(json.dumps(dict(cap=CAP, rows=rows), indent=1))
        for r in rows:
            line = (f"{r['case'][:42]:42s} K={r['K']:2d} d={r['delta']:.4g} eta={r['eta']:.3g} "
                    f"direct KS={r['direct_ks'][0]:.4f} (p={r['direct_ks'][1]:.2f}) trials {r['trials_mean']:.3f}/"
                    f"{r['trials_expected']:.3f} fallbacks={r['fallbacks']}")
            if "ks_e1" in r:
                line += (f" | verifier KS e1={r['ks_e1'][0]:.4f} (p={r['ks_e1'][1]:.2f}) e2 p={r['ks_e2'][1]:.2f}"
                         f" acc z={r['acceptance_z']:+.2f}")
            print(line)


if __name__ == "__main__":
    main()
