"""Algorithm 2: diffusion greedy rejection sampling (D-GRS).

Where :mod:`specdiff.verifiers.rmc` couples one proposal maximally, D-GRS sweeps
``K`` proposals *in the order they were drafted* and takes the first that
satisfies the acceptance rule -- a *sequence* coupling, not a list coupling.

Three implementation constraints apply. The first two become relevant for
``K > 1``:

*   The children arrive in ``request.children`` in sampling order and a
    sequence coupling must keep it. Sorting them, or examining them by
    likelihood ratio, breaks exactness.
*   Acceptance keeps the accepted child's orthogonal residual. On rejection,
    ``residual_complement`` selects ``first`` (Algorithm 2's default), ``fresh``,
    or ``nearest_projection``. Selection may depend on scalar projections,
    but not on the orthogonal values.
*   Check ``frame.degenerate`` before dividing by ``delta`` to handle small,
    nonzero mean differences safely.

A note on conventions: the main text (Equations 8--11) standardizes by
``mu_p``, giving ``S ~ N(0, 1)`` under ``P``
and ``N(delta, 1)`` under ``Q``, while Appendix B.2 standardises by the
*midpoint*, giving ``N(-delta/2, 1)`` and ``N(+delta/2, 1)``. This module
follows the main text, matching :class:`~specdiff.verifiers.rank1.Rank1Frame`;
the two differ by a shift of ``delta / 2`` and the likelihood ratio is the same
function either way.
"""

from __future__ import annotations

import math

from ..ops import standard_normal_sf
from ..types import BatchedVerifyResult, VerifyRequest, VerifyResult
from ..verify import Verifier, register_verifier
from . import rank1
from .rank1 import Rank1Frame, RESIDUAL_COMPLEMENTS, residual_complement


def _sample_residual(frame: Rank1Frame, level: float, mass: float, u: float) -> float:
    """Draw ``S ~ r_{K+1}`` of eq. (13); see :func:`_sample_residual_scalar`."""
    return _sample_residual_scalar(frame.delta, frame.tau(level), level, mass, u)


def _sample_residual_scalar(delta: float, tau: float, level: float, mass: float, u: float) -> float:
    """Draw ``S ~ r_{K+1}`` of eq. (13) by inverting its CDF.

    The residual density is ``(q(s) - level * p(s))_+ / mass`` in the projected
    coordinate. The positive part is an interval: ``rho(s) >= level`` iff
    ``s >= tau + delta / 2``, so the density is supported on ``[t, inf)`` and

        F(s) = [Q([t, s]) - level * P([t, s])] / mass

    is continuous and strictly increasing there. Inverting it by bisection needs
    only ``Phi_bar`` and requires neither SciPy nor numerical quadrature.

    This path runs only after all ``K`` proposals are rejected. Its scalar
    ``erfc`` evaluations are small relative to the target model evaluation.
    """
    threshold = tau + 0.5 * delta
    target = u * mass

    def cdf(s: float) -> float:
        q_part = standard_normal_sf(threshold - delta) - standard_normal_sf(s - delta)
        p_part = standard_normal_sf(threshold) - standard_normal_sf(s)
        return q_part - level * p_part

    # Bracket. `cdf` saturates at `mass` once `s` is far enough into the tail
    # for both survival terms to vanish, and `target < mass`, so this ends well
    # before the cap; the cap only catches `u` within rounding of 1.
    lo, hi = threshold, threshold + 1.0
    while cdf(hi) < target and hi - threshold < 64.0:
        hi = threshold + 2.0 * (hi - threshold)

    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if cdf(mid) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-13 * max(1.0, abs(lo)):
            break
    return 0.5 * (lo + hi)


def greedy_sweep(delta: float, s_hats, draw, *, tol: float):
    """Lines 4-17 of Algorithm 2 on projected coordinates.

    ``s_hats`` are the children's projections in drafting order and
    ``draw(j)`` returns the ``j``-th uniform: the rule consumes one per
    examined child and one more for the residual, so a lazy ``draw`` keeps the
    RNG order of the scalar path and a pre-drawn one serves the batched path.

    Returns ``(k, None)`` when child ``k`` is accepted and ``(None, s)`` with
    the residual scalar ``s`` otherwise. ``delta <= tol`` is the degenerate
    frame of Remark 2 and accepts child ``0``.
    """
    if delta <= tol:
        return 0, None
    half_delta = 0.5 * delta
    level = 0.0  # lambda_0
    mass = 1.0  # G_1 = Q(R) - 0 * P(R)
    for k, s_hat in enumerate(s_hats):
        # rho enters only through min(1, (rho - level)_+ / mass), and
        # level + mass <= K + 1, so any large exponent already pins beta at
        # 1. Clamping before exp keeps a wild s_hat from raising
        # OverflowError; math.exp does not saturate to inf the way the
        # array backends do.
        rho = math.exp(min(delta * (s_hat - half_delta), 700.0))
        beta = 0.0 if mass <= 0.0 else min(1.0, max(rho - level, 0.0) / mass)

        # `<` rather than `<=`: ops.uniform draws from [0, 1), so `u == 0` is
        # attainable and `u <= beta` would accept even where beta is exactly
        # 0 -- which is the state every child below the current level is in.
        # The torch backend makes this far from academic: torch.rand is
        # float32, so P(u == 0) is 2^-24 (~6e-8), not the 2^-53 of NumPy.
        if draw(k) < beta:
            return k, None

        level += mass
        tau = math.log(level) / delta
        # G_k is the survival probability P[reject the first k], so it is a
        # probability and it is non-increasing. Both bounds are enforced
        # rather than assumed: this is a difference of two survival
        # functions, and rounding could put it a few ulps outside either
        # end. A value above `mass` would be the damaging one -- it would
        # inflate the remaining mass and depress every later beta.
        mass = min(
            mass,
            max(
                standard_normal_sf(tau - half_delta)
                - level * standard_normal_sf(tau + half_delta),
                0.0,
            ),
        )

    tau = math.log(level) / delta
    # The scalar residual law is independent of the perpendicular policy.
    if mass <= 0.0:
        # Unreachable except through rounding: the probability of arriving
        # here is G_{K+1} itself. Fall back to the threshold, the point the
        # residual collapses onto as its mass vanishes.
        return None, tau + half_delta
    return None, _sample_residual_scalar(delta, tau, level, mass, draw(len(s_hats)))


def _degenerate_tol() -> float:
    tol = rank1.DEGENERATE_TOL
    return rank1.DEFAULT_DEGENERATE_TOL if tol is None else float(tol)


@register_verifier("d-grs")
class GreedyRejectionSampling(Verifier):
    """Algorithm 2: greedy rejection sampling over the ``K`` children of a node.

    A *sequence* coupling, not a list coupling: the children are examined in the
    order they were drafted and the first one satisfying the acceptance rule is
    taken. That ordering is part of the algorithm's correctness, not a
    convenience -- sorting the children, or visiting them by likelihood ratio,
    breaks exactness.

    Round ``k`` greedily assigns as much of the remaining target mass ``G_k`` to
    child ``k`` as the coupling admits, accepting it with probability
    ``beta_k = 1 ^ (rho(S_k) - lambda_{k-1})_+ / G_k`` where
    ``rho(s) = phi(s - delta) / phi(s)`` is the target-to-proposal likelihood
    ratio. On rejection the assigned level rises to
    ``lambda_k = lambda_{k-1} + G_k``, which induces the super-level set
    ``H_k = {s : rho(s) >= lambda_k}`` and leaves
    ``G_{k+1} = Q(H_k) - lambda_k P(H_k)``. Because ``H_k`` is a half-line in the
    projected coordinate, both masses are ``Phi_bar`` evaluations
    (Appendix B.2) -- no quadrature anywhere. After ``K`` rejections the rule
    samples the normalised residual of eq. (13), which is what restores
    exactness (Theorem 1).

    Acceptance is ``1 - G_{K+1}`` (Theorem 2, eqs. 14-15). At ``K = 1`` the
    recursion gives ``lambda_1 = 1`` and ``G_2 = 2 Phi(delta/2) - 1``, so
    acceptance collapses to ``2 * Phi_bar(delta / 2)`` -- eq. (16), the same as
    RMC. The two rules differ at ``K = 1`` only in what they return on
    rejection: RMC reflects, D-GRS draws from the residual.
    """

    max_children = None

    def __init__(self, *, residual_complement: str = "first"):
        if residual_complement not in RESIDUAL_COMPLEMENTS:
            raise ValueError(f"residual_complement must be one of {RESIDUAL_COMPLEMENTS}")
        self.residual_complement = residual_complement

    def verify(self, request: VerifyRequest) -> VerifyResult:
        ops = self.backend_for(request)
        frame = Rank1Frame.from_request(request)

        # Remark 2: the kernels coincide to working precision, so rho == 1 and
        # beta_1 == 1. Short-circuiting keeps `tau` away from a zero delta.
        if frame.degenerate:
            return VerifyResult(
                state=request.child(0), accepted=True, child_index=0, proposals_examined=1
            )

        # Lines 1-3: project every child up front, in drafting order. The
        # residual branch needs Z_perp of the *first* child (line 18), so the
        # projections cannot be discarded as the sweep goes.
        projected = [frame.project(request.child(k)) for k in range(request.num_children)]
        k, s = greedy_sweep(
            frame.delta, [s_hat for s_hat, _ in projected],
            lambda j: ops.uniform(request.rng), tol=frame.tol,
        )
        if k is not None:
            return VerifyResult(
                state=request.child(k), accepted=True, child_index=k, proposals_examined=k + 1,
            )
        perp = residual_complement(
            frame, request, s, self.residual_complement, projections=projected
        )
        return VerifyResult(
            state=frame.reconstruct(s, perp),
            accepted=False,
            proposals_examined=request.num_children + 1,
        )

    # --- whole-tree acceptance (BatchedSpeculativeSampler fast path) -----------
    def tree_uniforms(self, num_children: int):
        """Uniform draws one node consumes, or None if the rule needs more than scalars."""
        return None if self.residual_complement == "fresh" else num_children + 1

    def tree_decision(self, delta, s_hats, draws, tol):
        """Algorithm 2 at one node from its projected coordinates.

        Returns ``(k, None, 0.0)`` when child ``k`` is accepted, else
        ``(None, j, shift)``: keep child ``j``'s orthogonal residual and move its
        projection by ``shift`` (eq. 11) -- the same commit as :meth:`verify_batch`.
        """
        k, s = greedy_sweep(delta, s_hats, lambda j: draws[j], tol=tol)
        if k is not None:
            return k, None, 0.0
        j = 0
        if self.residual_complement == "nearest_projection":
            j = min(range(len(s_hats)), key=lambda i: abs(s_hats[i] - s))
        return None, j, s - s_hats[j]

    def verify_batch(self, request) -> BatchedVerifyResult:
        """All nodes of a batch through one projection and one host transfer.

        Node ``b`` depends only on its own request and its own uniforms, so the
        batch's joint law is that of the loop over the nodes; the uniforms are
        merely drawn up front, ``K + 1`` per node, instead of one at a time. Backends
        without :meth:`~specdiff.ops.TorchBackend.rank1_batch`, and the
        ``"fresh"`` residual policy (which draws a full state), use the loop.
        """
        ops = self.backend_for(request)
        if not hasattr(ops, "rank1_batch") or self.residual_complement == "fresh":
            return super().verify_batch(request)
        K = request.num_children
        delta, s_hat, uniforms, direction, sigma = ops.rank1_batch(
            request.proposal_mean, request.target_mean, request.children,
            request.sigmas, request.rng, K + 1,
        )
        tol = _degenerate_tol()
        chosen, shifts, accepted, child_index, examined = [], [], [], [], []
        for b in range(request.batch_size):
            draws = uniforms[b]
            k, s = greedy_sweep(delta[b], s_hat[b], lambda j, d=draws: d[j], tol=tol)
            if k is not None:
                chosen.append(k)
                shifts.append(0.0)
                accepted.append(True)
                child_index.append(k)
                examined.append(k + 1)
                continue
            # Residual: keep child j's orthogonal part, i.e. move child j's
            # projection from s_hat_j to s (eq. 11). "first" takes j = 0.
            j = 0
            if self.residual_complement == "nearest_projection":
                j = min(range(K), key=lambda i: abs(s_hat[b][i] - s))
            chosen.append(j)
            shifts.append(s - s_hat[b][j])
            accepted.append(False)
            child_index.append(None)
            examined.append(K + 1)
        states = ops.rank1_commit(request.children, direction, sigma, chosen, shifts)
        return BatchedVerifyResult(
            states=states, accepted=tuple(accepted), child_index=tuple(child_index),
            proposals_examined=tuple(examined),
        )
