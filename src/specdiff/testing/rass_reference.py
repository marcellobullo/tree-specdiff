"""Independent reference for the RASS residual (no code shared with specdiff).

Moved verbatim from residual_sampler_check.py (class Reference) so that checks of
both the original and the optimized verifier use the same reference:
f = N(delta, 1), g(s) = phi(s) sum_r w_r Beta(r+1, K-r).pdf(Phi(s)) evaluated with
log Phi and log Phi^c; crossings from a 2,000,001-point scan refined with brentq;
interval masses from closed-form CDFs (binomial tail sums), each in its accurate tail.
"""
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import betaln, comb, log_ndtr, logsumexp, ndtr

LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)
SUPPORT_HALF_WIDTH = 42.0


class Reference:
    """Independent residual CDF for fixed (delta, omega)."""

    def __init__(self, delta, weights, scan=2_000_001):
        self.d, self.w = float(delta), np.asarray(weights, float)
        self.K = len(weights)
        lo = min(0.0, self.d) - SUPPORT_HALF_WIDTH
        hi = max(0.0, self.d) + SUPPORT_HALF_WIDTH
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
