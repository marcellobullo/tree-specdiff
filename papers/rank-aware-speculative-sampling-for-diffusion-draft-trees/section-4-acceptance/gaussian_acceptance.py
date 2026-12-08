"""Per-node acceptance on the projected Gaussian pair of Section 4.

After the projection on the direction of the mean gap, the proposal is N(0, 1)
and the target is N(δ, 1). For K i.i.d. children this module gives

- `upper_bound(δ, K)`: α_K^up(δ), the acceptance of the optimal coupling of a
  list of K i.i.d. proposals with the target (Proposition 3);
- `dgrs_acceptance(δ, K)`: the acceptance of D-GRS (Bullo et al., 2026, Thm 2);
- `rass_acceptance(δ, weights)`: α_K(δ; ω) = ∫ min{N(s; δ, 1), p_ω(s)} ds, where
  p_ω is the law of the selected child under the rank weights ω.

The integrals use adaptive quadrature on short panels, so the values are
accurate to about 1e-10. These are floating-point values, not certified bounds.
"""
import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import gammaln, log_ndtr, logsumexp, ndtr

LOG2PI = math.log(2 * math.pi)


def log_rank_pdf(s, k):
    """log of K φ(s) times the Beta(r, K + 1 - r) density at Φ(s), for the ranks r = 1..K."""
    s = np.asarray(s)
    r = np.arange(k)
    return (gammaln(k + 1) - gammaln(r + 1) - gammaln(k - r)
            + log_ndtr(s)[..., None] * r
            + log_ndtr(-s)[..., None] * (k - 1 - r)
            - 0.5 * s[..., None] ** 2 - 0.5 * LOG2PI)


def _crossings(delta, k):
    """The two points where K Φ(s)^(K-1) φ(s) crosses N(s; δ, 1): a local minimum and the global maximum."""
    if k == 1:
        return -math.inf, delta / 2

    def slope(s):
        return (k - 1) * math.exp(-s * s / 2 - LOG2PI / 2 - log_ndtr(s)) - delta

    lo, hi = -1.0, 1.0
    while slope(lo) < 0:
        lo *= 2
    while slope(hi) > 0:
        hi *= 2
    mode = brentq(slope, lo, hi, xtol=1e-13)

    def log_ratio(s):
        return math.log(k) + (k - 1) * log_ndtr(s) - delta * s + delta * delta / 2

    lo, hi, step = mode - 1, mode + 1, 1
    while log_ratio(lo) > 0:
        step *= 2
        lo = mode - step
    step = 1
    while log_ratio(hi) > 0:
        step *= 2
        hi = mode + step
    return brentq(log_ratio, lo, mode, xtol=1e-13), brentq(log_ratio, mode, hi, xtol=1e-13)


def upper_bound(delta, k):
    """α_K^up(δ): the highest acceptance of any coupling of K i.i.d. N(0, 1) draws with N(δ, 1)."""
    if delta == 0:
        return 1.0
    _, upper = _crossings(delta, k)
    # 1 - Φ(upper)^K, stable when Φ(upper) rounds to one.
    return float(ndtr(upper - delta) - math.expm1(k * log_ndtr(upper)))


def dgrs_acceptance(delta, k):
    """Acceptance of D-GRS with K children (the Gaussian GRS recursion)."""
    if delta == 0:
        return 1.0
    level, mass = 0.0, 1.0
    for _ in range(k):
        level += mass
        t = delta / 2 + math.log(level) / delta
        mass = max(0.0, ndtr(delta - t) - level * ndtr(-t))
    return float(1 - mass)


def rass_acceptance(delta, weights):
    """α_K(δ; ω) for rank weights ω (ω_r is the weight of rank r, lowest first)."""
    w = np.asarray(weights, float)
    w = w / w.sum()
    k = len(w)
    if delta == 0:
        return 1.0
    live = w > 0
    logw = np.log(w[live])

    def overlap(s):
        logp = logsumexp(log_rank_pdf(s, k)[live] + logw)
        logq = -(s - delta) ** 2 / 2 - LOG2PI / 2
        return math.exp(min(logp, logq))

    # The target mass left out of [-12, δ + 12] is below 4e-33.
    edges = np.linspace(-12.0, delta + 12.0, 161)
    return float(sum(quad(overlap, a, b, epsabs=3e-12, epsrel=3e-11, limit=100)[0]
                     for a, b in zip(edges[:-1], edges[1:])))
