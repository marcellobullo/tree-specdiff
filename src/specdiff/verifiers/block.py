"""Soen et al. (2026), *Accelerating Speculative Diffusions via Block Verification*.

``"block"`` is their (B): block verification (Algorithm 6), a single-proposal
chain rule like RMC, with the weighted residual ``r(y; alpha) ∝ (alpha q - p)_+``.
It keeps the drafts up to the *last* level whose coin succeeds, so it never
accepts fewer drafts in expectation than sample verification, and it needs the
whole chain at once (:mod:`specdiff.chain`). The residual is drawn in one shot
by the orthogonal decomposition of their Proposition 3.1: a 1-D inverse CDF
along the mean gap and fresh orthogonal noise.

On one level alone, block verification is their (D): sample verification with
the residual ``(q - p)_+``. It has the same accept test and acceptance rate as
RMC and differs only in how the residual is drawn.

Coordinates are :class:`~specdiff.verifiers.rank1.Rank1Frame`'s: along
``e = (mu_q - mu_p) / ||mu_q - mu_p||`` a draft projects to ``S ~ N(0, 1)``
under the proposal and ``N(delta, 1)`` under the target, so the density ratio
at a draft is ``exp(delta * (S - delta / 2))``. The paper writes the residual
in ``u = delta - S``, measured from ``mu_q`` along ``-e``; the helpers below
keep its notation, ``psi_alpha(u) ∝ (alpha phi(u) - phi(u - delta))_+`` on
``u < c = ln(alpha) / delta + delta / 2``.

Everything scalar is float64 and in log space (their Appendix A.2): ``alpha``
shrinks multiplicatively down a chain, and ``alpha Phi(u) - Phi(u - delta)``
is a difference of two tiny numbers in the left tail the residual lives in.
"""

from __future__ import annotations

import math

from ..chain import ChainVerifier, ChainVerifyRequest, ChainVerifyResult
from ..ops import resolve_backend
from ..types import VerifyRequest, VerifyResult
from ..verify import Verifier, register_verifier
from . import rank1
from .rank1 import Rank1Frame

_SQRT2 = math.sqrt(2.0)
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def log_ndtr(x: float) -> float:
    """``ln Phi(x)``, accurate in both tails (no SciPy)."""
    if x > 0.0:
        return math.log1p(-0.5 * math.erfc(x / _SQRT2))
    if x > -30.0:
        return math.log(0.5 * math.erfc(-x / _SQRT2))
    # Asymptotic series of the Mills ratio; at |x| >= 30 five terms reach
    # double precision.
    x2 = x * x
    term, series = 1.0, 1.0
    for k in range(1, 6):
        term *= -(2 * k - 1) / x2
        series += term
    return -0.5 * x2 - math.log(-x) - _HALF_LOG_2PI + math.log(series)


def _log1mexp(x: float) -> float:
    """``ln(1 - e^x)`` for ``x < 0``."""
    return math.log(-math.expm1(x)) if x > -0.693 else math.log1p(-math.exp(x))


def log_residual_cdf(u: float, delta: float, log_alpha: float) -> float:
    """``ln(alpha Phi(u) - Phi(u - delta))``: the unnormalised ``Psi_alpha`` of eq. (8).

    Valid for ``u < c``, where the bracket is positive.
    """
    log_a = log_alpha + log_ndtr(u)
    return log_a + _log1mexp(min(log_ndtr(u - delta) - log_a, -1e-300))


def residual_threshold(delta: float, log_alpha: float) -> float:
    """``c = ln(alpha) / delta + delta / 2``, the support edge of ``psi_alpha``."""
    return log_alpha / delta + 0.5 * delta


def log_residual_mass(delta: float, log_alpha: float) -> float:
    """``ln`` of the mass of ``(alpha q - p)_+``, i.e. ``ln Psi_alpha``'s normaliser."""
    return log_residual_cdf(residual_threshold(delta, log_alpha), delta, log_alpha)


def sample_residual_u(delta: float, log_alpha: float, v: float) -> float:
    """Inverse-CDF draw from ``psi_alpha`` for ``v`` in ``(0, 1]`` (Algorithm 7).

    The bracket starts one unit left of ``c`` and doubles until it covers the
    quantile, then bisection runs to float64 resolution rather than to a CDF
    tolerance, so the draw does not depend on a tuning constant.
    """
    c = residual_threshold(delta, log_alpha)
    target = math.log(v) + log_residual_cdf(c, delta, log_alpha)
    hi, width = c, 1.0
    lo = c - width
    while log_residual_cdf(lo, delta, log_alpha) > target:
        width *= 2.0
        lo = c - width
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if log_residual_cdf(mid, delta, log_alpha) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def block_stop_probability(log_alpha: float, next_delta: float, tol: float) -> float:
    """``h_j = v_j / (v_j + 1 - alpha_j)`` of Algorithm 6, for ``j < gamma``.

    ``v_j`` is the residual mass one level down at weight ``alpha_j``. At
    ``alpha_j = 1`` the formula is ``1`` whatever ``v_j`` is; at a degenerate
    next level (``delta = 0``) it is the limit, ``1`` or ``0``.
    """
    if log_alpha >= 0.0:
        return 1.0
    if next_delta <= tol:
        return 0.0
    log_v = log_residual_mass(next_delta, log_alpha)
    log_rest = _log1mexp(log_alpha)
    return 1.0 / (1.0 + math.exp(min(log_rest - log_v, 700.0)))


def _log_ratio(frame: Rank1Frame, child) -> float:
    """``ln q/p`` at the draft: ``delta * (S - delta / 2)``."""
    if frame.degenerate:
        return 0.0
    s = frame.ops.dot(frame.direction, child - frame.mu_p) / frame.sigma
    return frame.delta * (s - 0.5 * frame.delta)


def _residual(frame: Rank1Frame, log_alpha: float, request: VerifyRequest, v=None):
    """A draw from ``(alpha q - p)_+`` at this level: Algorithm 5.

    ``v`` is the inverse-CDF uniform in ``(0, 1]``; drawn here when omitted.
    """
    ops = frame.ops
    if frame.degenerate:
        # Zero residual mass: the rules never select this branch beyond float64
        # noise, and then a plain target draw is the exact law to fall back on.
        noise = ops.randn_stack(1, request.target_mean, request.rng)[0]
        return request.target_mean + request.sigma * noise
    if v is None:
        v = 1.0 - ops.uniform(request.rng)                # (0, 1]
    u = sample_residual_u(frame.delta, log_alpha, v)
    noise = ops.randn_stack(1, request.proposal_mean, request.rng)[0]
    z_perp = noise - ops.dot(frame.direction, noise) * frame.direction
    return frame.reconstruct(frame.delta - u, z_perp)


@register_verifier("block")
class BlockVerification(ChainVerifier, Verifier):
    """(B): block verification over the chain, residual ``(alpha q - p)_+``.

    ``alpha_j = 1 ^ alpha_{j-1} q/p(y_j)`` accumulates down the chain; level
    ``j < gamma`` succeeds with ``h_j`` (Proposition E.1) and the last level
    with ``alpha_gamma``. The round keeps the drafts up to the last success
    ``m`` and replaces level ``m + 1`` with a draw from
    ``(alpha_m q - p)_+``. Called on one level alone it is (D), which is what
    block verification reduces to at ``gamma = 1``.
    """

    max_children = 1

    def verify(self, request: VerifyRequest) -> VerifyResult:
        """One level alone: accept with ``1 ^ q/p``, else draw from ``(q - p)_+``."""
        ops = self.backend_for(request)
        frame = Rank1Frame.from_request(request)
        child = request.child(0)
        if frame.degenerate:
            return VerifyResult(state=child, accepted=True, child_index=0, proposals_examined=1)
        if math.log1p(-ops.uniform(request.rng)) <= _log_ratio(frame, child):
            return VerifyResult(state=child, accepted=True, child_index=0, proposals_examined=1)
        return VerifyResult(state=_residual(frame, 0.0, request), accepted=False,
                            proposals_examined=1)

    def verify_chain(self, request: ChainVerifyRequest) -> ChainVerifyResult:
        levels = request.levels
        ops = request.backend or levels[0].backend or resolve_backend(levels[0].children)
        if ops is not None and hasattr(ops, "rank1_batch"):
            return self._verify_chain_batch(request, ops)
        frames = [Rank1Frame.from_request(level) for level in levels]
        log_alpha = [0.0]
        for frame, level in zip(frames, levels):
            log_alpha.append(min(0.0, log_alpha[-1] + _log_ratio(frame, level.child(0))))

        gamma = len(levels)
        last = 0
        for j in range(1, gamma + 1):
            if j < gamma:
                h = block_stop_probability(log_alpha[j], frames[j].delta, frames[j].tol)
            else:
                h = math.exp(log_alpha[gamma])
            if ops.uniform(request.rng) < h:
                last = j
        if last == gamma:
            return ChainVerifyResult(accepted=gamma)
        return ChainVerifyResult(
            accepted=last,
            state=_residual(frames[last], log_alpha[last], levels[last]),
        )

    def _verify_chain_batch(self, request: ChainVerifyRequest, ops) -> ChainVerifyResult:
        """The whole chain through one projection and one host transfer.

        Each level is one node of :meth:`~specdiff.ops.TorchBackend.rank1_batch`,
        so ``delta_j``, ``S_j`` and the uniforms arrive together instead of
        three syncs per level. The arithmetic is the scalar path's; only the
        order of the uniform draws differs (two per level, drawn up front: the
        level's coin and, at the residual level, the inverse-CDF ``v``).
        """
        levels = request.levels
        delta, s_hat, uniforms, direction, _ = ops.rank1_batch(
            ops.stack_states([level.proposal_mean for level in levels]),
            ops.stack_states([level.target_mean for level in levels]),
            ops.stack_states([level.children for level in levels]),
            [level.sigma for level in levels], request.rng, 2,
        )
        tol = rank1.DEGENERATE_TOL
        tol = rank1.DEFAULT_DEGENERATE_TOL if tol is None else float(tol)
        log_alpha = [0.0]
        for j in range(len(levels)):
            d = delta[j]
            ratio = 0.0 if d <= tol else d * (s_hat[j][0] - 0.5 * d)
            log_alpha.append(min(0.0, log_alpha[-1] + ratio))

        gamma = len(levels)
        last = 0
        for j in range(1, gamma + 1):
            if j < gamma:
                h = block_stop_probability(log_alpha[j], delta[j], tol)
            else:
                h = math.exp(log_alpha[gamma])
            if uniforms[j - 1][0] < h:
                last = j
        if last == gamma:
            return ChainVerifyResult(accepted=gamma)
        level = levels[last]
        frame = Rank1Frame(
            delta=delta[last],
            direction=direction[last].reshape(level.proposal_mean.shape).to(level.proposal_mean.dtype),
            mu_p=level.proposal_mean, sigma=level.sigma, ops=ops, tol=tol,
        )
        return ChainVerifyResult(
            accepted=last,
            state=_residual(frame, log_alpha[last], level, v=1.0 - uniforms[last][1]),
        )
