"""Appendix D.6.2, Table 8: is the inverse-CDF residual sampler exact? (CPU only)

Uses the inverse-CDF residual of ``specdiff.verifiers.rass`` (``residual_method=
"inverse_cdf"``, 513-point crossing scan), the method of the paper's Section 5. Each case freezes (K, delta, omega).

1. Quantile check. An independent high-precision reference residual CDF F_ref:
   f = N(delta, 1), g = phi(s) beta_omega(Phi(s)); crossings of log f - log g
   from a 2,000,001-point scan refined with brentq; masses from closed-form CDFs
   written independently of the production code (Phi via ndtr in the accurate
   tail, the rank-mixture CDF as a binomial tail sum in Phi(s) and Phi(-s)).
   For a fixed set of uniforms u -- a uniform grid, points near 0 and 1, and
   points on both sides of every cumulative interval boundary of the reference
   and of the production sampler -- measure |F_ref(sample(u)) - u|.

2. Full scalar verifier. n trials of the original verify() on a 2-D node
   (proposal N(0, I), target N(delta e1, I)), K standard-normal children.
   Version A: production residual. Version B: the same candidates and the same
   rank / acceptance / residual uniforms, but the residual drawn by rejection
   (propose s ~ N(delta, 1), accept with prob (1 - g/f)_+, from a separate
   generator). KS of the e1 component of every output (accepted and corrected)
   against N(delta, 1), KS of the e2 component against N(0, 1), and the
   acceptance rate against the closed form 1 - TV.

    python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-d6-residual-sampler-validation/quantile_accuracy.py --trials 100000 \
        --out results/residual_sampler_check
"""
import argparse, json, math, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.optimize import brentq
from scipy.special import comb, log_ndtr, logsumexp, ndtr, betaln

from specdiff.types import VerifyRequest  # noqa: E402
from specdiff.verifiers import rass  # noqa: E402

LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)


# --------------------------------------------------------------- reference
class Reference:
    """Independent residual CDF for fixed (delta, omega)."""

    def __init__(self, delta, weights, scan=2_000_001):
        self.d, self.w = float(delta), np.asarray(weights, float)
        self.K = len(weights)
        lo = min(0.0, self.d) - rass._SUPPORT_HALF_WIDTH
        hi = max(0.0, self.d) + rass._SUPPORT_HALF_WIDTH
        grid = np.linspace(lo, hi, scan)
        le = self.log_excess(grid)
        pos = le > 0
        cuts = []
        for i in np.nonzero(pos[:-1] != pos[1:])[0]:
            a, b = grid[i], grid[i + 1]
            fa, fb = self.log_excess(np.array([a]))[0], self.log_excess(np.array([b]))[0]
            cuts.append(brentq(lambda s: self.log_excess(np.array([s]))[0], a, b,
                               xtol=1e-15, rtol=8.9e-16) if fa * fb < 0 else (a if abs(fa) < abs(fb) else b))
        edges = [-math.inf, *cuts, math.inf]
        self.spans = []
        for a, b in zip(edges[:-1], edges[1:]):
            probe = lo if a == -math.inf else hi if b == math.inf else 0.5 * (a + b)
            if self.log_excess(np.array([probe]))[0] > 0:
                self.spans.append((a, b))
        self.masses = [self._inc(a, b) for a, b in self.spans]
        self.total = math.fsum(self.masses)
        self.cum = np.cumsum([0.0, *self.masses])

    def log_g(self, s):
        """log phi(s) + log sum_r w_r Beta(r+1, K-r).pdf(Phi(s)), in log Phi / log Phi^c."""
        s = np.asarray(s, float)
        lu, lv = log_ndtr(s), log_ndtr(-s)
        terms = [math.log(w) + r * lu + (self.K - 1 - r) * lv - betaln(r + 1, self.K - r)
                 for r, w in enumerate(self.w) if w > 0]
        return -0.5 * s * s - LOG_SQRT_2PI + logsumexp(np.stack(terms), axis=0)

    def log_excess(self, s):
        s = np.asarray(s, float)
        return (-0.5 * (s - self.d) ** 2 - LOG_SQRT_2PI) - self.log_g(s)

    # CDFs in lower form (L) and upper form (U = 1 - L), each accurate in its tail.
    def _F(self, x, upper):
        if math.isinf(x):
            return float((x > 0) != upper)
        return float(ndtr(-(x - self.d)) if upper else ndtr(x - self.d))

    def _G(self, x, upper):
        if math.isinf(x):
            return float((x > 0) != upper)
        u, v = float(ndtr(x)), float(ndtr(-x))
        out = 0.0
        for r, w in enumerate(self.w):          # P(U_(r+1) <= u) = P(Bin(K, u) >= r+1)
            if w == 0:
                continue
            js = range(0, r + 1) if upper else range(r + 1, self.K + 1)
            out += w * math.fsum(comb(self.K, j, exact=True) * u ** j * v ** (self.K - j) for j in js)
        return out

    def _inc(self, a, b):
        """Residual mass on [a, b] inside one span: (F(b) - F(a)) - (G(b) - G(a))."""
        upper = (a if math.isfinite(a) else b) > 0.5 * self.d
        if upper:
            return (self._F(a, True) - self._F(b, True)) - (self._G(a, True) - self._G(b, True))
        return (self._F(b, False) - self._F(a, False)) - (self._G(b, False) - self._G(a, False))

    def cdf(self, x):
        """Normalised reference residual CDF."""
        acc = 0.0
        for (a, b), m in zip(self.spans, self.masses):
            if x >= b:
                acc += m
            elif x > a:
                acc += self._inc(a, x)
                break
            else:
                break
        return acc / self.total


# --------------------------------------------------------------- check 1
def quantile_check(delta, weights):
    ref = Reference(delta, weights)
    prod = rass._ResidualCDF(float(delta), tuple(weights))
    tiny = [1e-16, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4]
    offs = [1e-13, 1e-11, 1e-9, 1e-7, 1e-5, 1e-3]
    targeted = set(tiny) | {1 - t for t in tiny} | {0.0, 1.0}
    bounds = list(ref.cum[1:-1] / ref.total) + list(np.cumsum(prod.masses)[:-1] / prod.total)
    for c in bounds:
        targeted |= {c + o for o in offs} | {c - o for o in offs} | {c}
    targeted = sorted(u for u in targeted if 0.0 <= u <= 1.0)
    grid = np.linspace(0.0, 1.0, 20_001).tolist()
    err_grid = [abs(ref.cdf(prod.sample(u)) - u) for u in grid]
    err_t = [abs(ref.cdf(prod.sample(u)) - u) for u in targeted]
    worst = int(np.argmax(err_t))
    return ref, prod, dict(
        residual_mass=ref.total, production_mass=prod.total,
        missed_mass=ref.total - prod.total, reference_spans=len(ref.spans),
        production_spans=len(prod.spans),
        max_quantile_error_grid=max(err_grid), max_quantile_error_targeted=max(err_t),
        worst_targeted_u=targeted[worst], n_grid=len(grid), n_targeted=len(targeted))


# --------------------------------------------------------------- check 2
class RejectionResidual:
    """Residual by rejection: s ~ N(delta, 1), accept w.p. (1 - g/f)_+ (separate generator)."""

    def __init__(self, ref, rng):
        self.ref, self.rng, self.proposals = ref, rng, 0

    def sample(self, u):        # consumes the shared uniform, ignores it
        while True:
            s = self.ref.d + self.rng.standard_normal()
            self.proposals += 1
            le = self.ref.log_excess(np.array([s]))[0]
            if le > 0 and self.rng.random() < -math.expm1(-le):
                return s


def run_verifier(delta, k, policy, weights, trials, seed, residual):
    verifier = rass.RankSelectionCoupling(rank_policy=policy, residual_method="inverse_cdf")
    if tuple(rass.rank_weights(delta, k, policy)) != tuple(weights):
        raise RuntimeError("frozen weights differ from the production weights")
    orig = rass._residual_cdf
    if residual is not None:
        rass._residual_cdf = lambda d, w: residual
    try:
        cand, dec = np.random.default_rng(seed), np.random.default_rng(seed + 1)
        mu_p, mu_q = np.zeros(2), np.array([delta, 0.0])
        s1, s2, acc = np.empty(trials), np.empty(trials), np.empty(trials, bool)
        for t in range(trials):
            children = cand.standard_normal((k, 2))
            res = verifier(VerifyRequest(step=0, proposal_mean=mu_p, target_mean=mu_q, sigma=1.0,
                                         children=children, parent_state=mu_p, rng=dec))
            s1[t], s2[t], acc[t] = res.state[0], res.state[1], res.accepted
    finally:
        rass._residual_cdf = orig
    return s1, s2, acc


def ks(x, loc):
    r = stats.kstest(x, lambda v: ndtr(np.asarray(v) - loc))
    return float(r.statistic), float(r.pvalue)


def run_case(case):
    t0 = time.time()
    name, k, delta, policy, trials = case["name"], case["K"], case["delta"], case["policy"], case["trials"]
    weights = tuple(rass.rank_weights(delta, k, policy))
    ref, prod, q = quantile_check(delta, weights)
    out = dict(case=name, K=k, delta=delta, policy=policy, weights=list(weights), **q)
    if trials:
        n = trials
        sa1, sa2, acc_a = run_verifier(delta, k, policy, weights, n, case["seed"], None)
        rej = RejectionResidual(ref, np.random.default_rng(case["seed"] + 2))
        sb1, sb2, acc_b = run_verifier(delta, k, policy, weights, n, case["seed"], rej)
        if not np.array_equal(acc_a, acc_b) or not np.array_equal(sa1[acc_a], sb1[acc_b]):
            raise RuntimeError("the two versions did not share candidates and decisions")
        alpha = 1.0 - ref.total
        out.update(
            trials=n, dkw_band=math.sqrt(math.log(2 / 0.05) / (2 * n)),
            acceptance_empirical=float(acc_a.mean()), acceptance_closed_form=alpha,
            acceptance_z=float((acc_a.mean() - alpha) / math.sqrt(max(alpha * (1 - alpha), 1e-300) / n)),
            corrected=int((~acc_a).sum()),
            ks_production=ks(sa1, delta), ks_rejection=ks(sb1, delta),
            ks_perp_production=ks(sa2, 0.0), ks_perp_rejection=ks(sb2, 0.0),
            ks_corrected_two_sample=[float(v) for v in stats.ks_2samp(sa1[~acc_a], sb1[~acc_b])]
            if (~acc_a).sum() > 1 else None,
            rejection_proposals_per_draw=rej.proposals / max(1, (~acc_b).sum()))
        if case.get("save"):
            grid = np.linspace(min(0.0, delta) - 6, max(0.0, delta) + 6, 4001)
            f = np.exp(-0.5 * (grid - delta) ** 2 - LOG_SQRT_2PI)
            g = np.exp(ref.log_g(grid))
            np.savez_compressed(Path(case["save"]) / f"case{case['index']}.npz",
                                corrected_production=sa1[~acc_a][:400_000], corrected_rejection=sb1[~acc_b][:400_000],
                                grid=grid, residual_density=np.clip(f - g, 0, None) / ref.total,
                                spans=np.array(ref.spans, float), delta=delta, K=k)
    out["seconds"] = time.time() - t0
    return out


def panel(trials, ab: Path):
    """The test cases. Three use the median delta of the rank ablation (Appendix E.7)."""
    pick = lambda d: float(d[np.argmin(np.abs(d - np.median(d)))])
    pos = lambda d: d[np.isfinite(d) & (d > 1e-6)]
    cif = pos(np.load(ab / "cifar_e0.3/K4_L4_deltas.npz")["rass_optimized_delta"])
    ffh = pos(np.load(ab / "ffhq_e0.3/K4_L4_deltas.npz")["rass_optimized_delta"])
    sd3 = pos(np.concatenate([np.load(f)["delta"] for f in sorted((ab / "sd3_512").glob("K6_L2_rass_optimized*_deltas.npz"))]))
    cases = [
        ("Two-tail example (paper)", 2, 1.0, "max"),
        ("Worst 513-scan omission", 6, 3.485774, "optimized"),
        ("CIFAR-10 median gap (K4 L4, eps 0.3)", 4, pick(cif), "optimized"),
        ("FFHQ median gap (K4 L4, eps 0.3)", 4, pick(ffh), "optimized"),
        ("SD3.5 median gap (K6 L2)", 6, pick(sd3), "optimized"),
        ("SD3.5 largest gap (K6 L2, > 12)", 6, float(sd3.max()), "optimized"),
        ("Near-zero gap (quantile check only)", 4, 1e-3, "optimized"),
        ("Four residual intervals (K6)", 6, 0.8468619246861925, "optimized"),
        ("Three residual intervals (K6)", 6, 2.589539748953975, "optimized"),
        ("Three residual intervals (K5)", 5, 1.9422594142259415, "optimized"),
    ]
    return [dict(name=n, K=k, delta=d, policy=p, trials=0 if "only" in n else trials, seed=1000 + i, index=i)
            for i, (n, k, d, p) in enumerate(cases)]


def table(rows):
    head = ("| Case | K | δ | residual mass | missed mass | max quantile error | acceptance: empirical / closed form | "
            "KS production (p) | KS rejection (p) | KS ⊥ production / rejection (p) |")
    lines = [head, "|" + "---|" * 10]
    for r in rows:
        qe = max(r["max_quantile_error_grid"], r["max_quantile_error_targeted"])
        if r.get("trials"):
            acc = f"{r['acceptance_empirical']:.4f} / {r['acceptance_closed_form']:.4f} (z={r['acceptance_z']:+.2f})"
            kp = "{:.4f} ({:.2f})".format(*r["ks_production"])
            kr = "{:.4f} ({:.2f})".format(*r["ks_rejection"])
            kperp = "{:.2f} / {:.2f}".format(r["ks_perp_production"][1], r["ks_perp_rejection"][1])
        else:
            acc = kp = kr = kperp = "—"
        lines.append(f"| {r['case']} | {r['K']} | {r['delta']:.6g} | {r['residual_mass']:.6f} | "
                     f"{r['missed_mass']:.2e} | {qe:.2e} | {acc} | {kp} | {kr} | {kperp} |")
    n = next((r["trials"] for r in rows if r.get("trials")), 0)
    if n:
        lines.append(f"\nn = {n} trials per case; 95% DKW simultaneous band = "
                     f"{math.sqrt(math.log(40) / (2 * n)):.4f} in CDF units. Quantile error = "
                     "max |F_ref(sample(u)) − u| over a 20,001-point grid and targeted u.")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=int, default=100_000)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ablation-rank", type=Path, default=Path("results/ablation_rank"),
                   help="output of appendix-e7-rank-weights/run.sh (logged deltas)")
    a = p.parse_args()
    print("verifier:", rass.__file__, flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    cases = panel(a.trials, a.ablation_rank)
    for c in cases:
        c["save"] = str(a.out)
    with Pool(a.workers) as pool:
        rows = pool.map(run_case, cases)
    (a.out / "results.json").write_text(json.dumps(dict(verifier=rass.__file__, rows=rows), indent=1))
    text = table(rows)
    (a.out / "table.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
