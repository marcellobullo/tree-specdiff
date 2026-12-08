"""Tests for Soen et al.'s block verification and its residual.

`python -m pytest tests/test_block.py`. What is asserted:

1.  the 1-D residual draw follows ``psi_alpha`` and its mass is eq. (8)'s
    normaliser, at weights ``alpha < 1`` that only block verification uses;
2.  on one level, ``block`` is an exact coupling and accepts as often as RMC;
3.  block verification keeps the target law end to end -- the terminal moments
    and CDF of a linear-Gaussian chain whose drafter is deliberately wrong --
    through both samplers, including deterministic endpoint steps;
4.  it accepts more drafts per round than RMC, which is the reason it exists.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate, stats

from specdiff import (  # noqa: E402
    BatchedSpeculativeSampler,
    ConstantSchedule,
    DraftTree,
    SpeculativeSampler,
    TabulatedSchedule,
    check_exactness,
    create_verifier,
)
import specdiff.verifiers.block as block_module  # noqa: E402
from specdiff import Rank1Frame, VerifyRequest  # noqa: E402
from specdiff.chain import ChainVerifyRequest  # noqa: E402
from specdiff.kernels import ProposalTransition  # noqa: E402
from specdiff.verifiers.block import (  # noqa: E402
    _residual,
    block_stop_probability,
    log_ndtr,
    log_residual_mass,
    residual_threshold,
    sample_residual_u,
)

from test_sampler import LinearGaussianTarget  # noqa: E402

A, B, SIGMA = 0.85, 0.6, 0.3


class ScaledProposal(ProposalTransition):
    """m^p(y) = b * y: a drafter that is wrong by (a - b) y, on purpose."""

    def __init__(self, b: float) -> None:
        self.b = b

    def means(self, indices_in_batch, states, steps):
        return self.b * states


def _terminal_law(a, sigmas):
    mean, var = 1.0, 0.0
    for s in sigmas:
        mean, var = a * mean, a * a * var + s * s
    return mean, var


# ------------------------------------------------------------------ 1-D residual
def test_log_ndtr_matches_scipy_in_both_tails():
    for x in (-60.0, -35.0, -29.0, -8.0, -1.0, 0.0, 0.5, 5.0, 12.0):
        assert math.isclose(log_ndtr(x), float(stats.norm.logcdf(x)), rel_tol=1e-10, abs_tol=1e-14)


@pytest.mark.parametrize("delta,alpha", [(0.3, 1.0), (1.5, 1.0), (1.5, 0.4), (4.0, 0.05),
                                         (0.8, 1e-6)])
def test_residual_mass_is_the_integral_of_alpha_q_minus_p(delta, alpha):
    dens = lambda u: max(0.0, alpha * stats.norm.pdf(u) - stats.norm.pdf(u - delta))
    c = residual_threshold(delta, math.log(alpha))
    mass, _ = integrate.quad(dens, -np.inf, c, epsabs=1e-14, epsrel=1e-10, limit=200)
    assert math.isclose(math.exp(log_residual_mass(delta, math.log(alpha))), mass, rel_tol=1e-6)


@pytest.mark.parametrize("delta,alpha", [(0.5, 1.0), (2.0, 0.3), (6.0, 1e-3)])
def test_residual_draws_follow_psi_alpha(delta, alpha):
    rng = np.random.default_rng(0)
    log_a = math.log(alpha)
    draws = [sample_residual_u(delta, log_a, 1.0 - rng.random()) for _ in range(4000)]
    c = residual_threshold(delta, log_a)
    norm = alpha * stats.norm.cdf(c) - stats.norm.cdf(c - delta)
    cdf = lambda u: np.clip((alpha * stats.norm.cdf(u) - stats.norm.cdf(u - delta)) / norm, 0, 1)
    assert max(draws) <= c
    assert stats.kstest(draws, cdf).pvalue > 1e-3


def test_residual_state_has_the_weighted_residual_law():
    """Along e the state is ``delta - U`` with ``U ~ psi_alpha``; across e, N(0, I - ee^T)."""
    dim, sigma, delta, alpha = 6, 0.7, 1.7, 0.25
    rng = np.random.default_rng(4)
    e = rng.standard_normal(dim)
    e /= np.linalg.norm(e)
    mu_p = rng.standard_normal(dim)
    request = VerifyRequest(step=0, proposal_mean=mu_p, target_mean=mu_p + sigma * delta * e,
                            sigma=sigma, children=mu_p[None, :], rng=rng)
    frame = Rank1Frame.from_request(request)
    z = np.stack([(_residual(frame, math.log(alpha), request) - mu_p) / sigma
                  for _ in range(4000)])
    u = delta - z @ e
    c = residual_threshold(delta, math.log(alpha))
    norm = alpha * stats.norm.cdf(c) - stats.norm.cdf(c - delta)
    cdf = lambda x: np.clip((alpha * stats.norm.cdf(x) - stats.norm.cdf(x - delta)) / norm, 0, 1)
    assert stats.kstest(u, cdf).pvalue > 1e-3
    perp = z - np.outer(z @ e, e)
    assert stats.kstest((perp**2).sum(1), stats.chi2(dim - 1).cdf).pvalue > 1e-3


def test_chain_residual_is_weighted_by_the_accumulated_alpha(monkeypatch):
    """The residual at level m + 1 must use alpha_m, not 1. End-to-end tests are
    weak against this one: that branch is rare, since h_j shrinks with alpha_j."""
    seen = []
    real = block_module._residual

    def spy(frame, log_alpha, request):
        seen.append((request.info["level"], log_alpha))
        return real(frame, log_alpha, request)

    monkeypatch.setattr(block_module, "_residual", spy)
    rule = create_verifier("block")
    rng = np.random.default_rng(6)
    for _ in range(300):
        seen.clear()
        y, levels, log_alpha = np.ones(3), [], [0.0]
        for level in range(1, 5):
            mu_p, mu_q = B * y, A * y
            child = mu_p + SIGMA * rng.standard_normal(3)
            levels.append(VerifyRequest(step=level - 1, proposal_mean=mu_p, target_mean=mu_q,
                                        sigma=SIGMA, children=child[None, :], rng=rng,
                                        info={"level": level}))
            d = (mu_q - mu_p) / SIGMA
            dn = np.linalg.norm(d)
            s = d @ (child - mu_p) / SIGMA / dn
            log_alpha.append(min(0.0, log_alpha[-1] + dn * (s - 0.5 * dn)))
            y = child
        result = rule.verify_chain(ChainVerifyRequest(levels=tuple(levels), rng=rng))
        if result.state is None:
            assert not seen
        else:
            assert seen == [(result.accepted + 1, pytest.approx(log_alpha[result.accepted]))]


def test_block_stop_probability_limits():
    assert block_stop_probability(0.0, 1.0, 1e-10) == 1.0
    assert block_stop_probability(-0.5, 0.0, 1e-10) == 0.0
    h = block_stop_probability(math.log(0.5), 1.0, 1e-10)
    v = math.exp(log_residual_mass(1.0, math.log(0.5)))
    assert math.isclose(h, v / (v + 0.5))


# ----------------------------------------------------------------- single node
@pytest.mark.parametrize("delta", [0.0, 0.3, 1.0, 3.0, 8.0])
def test_single_node_is_exact(delta):
    report = check_exactness(create_verifier("block"), delta=delta, num_children=1,
                             num_samples=4000, alpha=0.001, seed=1)
    assert report.passed, str(report)


def test_single_level_accepts_like_rmc():
    for delta in (0.5, 2.0):
        acc = {r: check_exactness(create_verifier(r), delta=delta, num_children=1,
                                  num_samples=6000, seed=3).acceptance_rate
               for r in ("block", "rmc")}
        expected = 2.0 * stats.norm.sf(delta / 2.0)
        for rate in acc.values():
            assert abs(rate - expected) < 4 * math.sqrt(expected * (1 - expected) / 6000)


# ------------------------------------------------------------------- end to end
def _batched(rule, depth, N, schedule, check=True):
    return BatchedSpeculativeSampler(
        target=LinearGaussianTarget(A), proposal=ScaledProposal(B), schedule=schedule,
        tree=DraftTree.chain(depth), verifier=create_verifier(rule), num_steps=N,
        check_contract=check,
    )


@pytest.mark.parametrize("depth,N", [(2, 2), (5, 5), (4, 12)])
def test_block_terminal_law_is_the_target_chain(depth, N):
    sampler = _batched("block", depth, N, ConstantSchedule(SIGMA))
    rng = np.random.default_rng(depth * 100 + N)
    finals = np.concatenate([
        sampler.sample(np.ones((1000, 3)), rng=rng).samples.ravel() for _ in range(8)
    ])
    mean, var = _terminal_law(A, [SIGMA] * N)
    assert abs(finals.mean() - mean) < 4 * math.sqrt(var / len(finals))
    assert stats.kstest(finals, stats.norm(mean, math.sqrt(var)).cdf).pvalue > 1e-3


def test_block_one_step_innovations_are_target_given_the_past():
    """W_j = (Y_j - a Y_{j-1}) / sigma is N(0, 1) given Y_{j-1} under the target.

    Sharper than the terminal law: a wrong stop probability shows up here at
    p < 1e-80, because it distorts exactly the conditional law of a step.
    """
    sampler = BatchedSpeculativeSampler(
        target=LinearGaussianTarget(A), proposal=ScaledProposal(0.3),
        schedule=ConstantSchedule(SIGMA), tree=DraftTree.chain(3),
        verifier=create_verifier("block"), num_steps=3, keep_trajectories=True,
    )
    rng = np.random.default_rng(2)
    traj = np.concatenate([sampler.sample(np.ones((5000, 1)), rng=rng).trajectories[..., 0]
                           for _ in range(4)])
    for j in (1, 2, 3):
        w = (traj[:, j] - A * traj[:, j - 1]) / SIGMA
        prev = traj[:, j - 1]
        edges = np.quantile(prev, np.linspace(0, 1, 6))
        for lo, hi in zip(edges[:-1], edges[1:]):
            assert stats.kstest(w[(prev >= lo) & (prev <= hi)], "norm").pvalue > 1e-4


def test_block_is_exact_through_deterministic_endpoints():
    # sigma = 0 at the first and last step, as in the image scripts.
    sigmas = [0.0] + [SIGMA] * 6 + [0.0]
    sampler = _batched("block", 4, len(sigmas), TabulatedSchedule(sigmas))
    rng = np.random.default_rng(5)
    finals = np.concatenate([
        sampler.sample(np.ones((1000, 3)), rng=rng).samples.ravel() for _ in range(8)
    ])
    mean, var = _terminal_law(A, sigmas)
    assert stats.kstest(finals, stats.norm(mean, math.sqrt(var)).cdf).pvalue > 1e-3


def test_scalar_sampler_runs_the_chain_path_too():
    N = 6
    sampler = SpeculativeSampler(
        target=LinearGaussianTarget(A), proposal=ScaledProposal(B),
        schedule=ConstantSchedule(SIGMA), tree=DraftTree.chain(N),
        verifier=create_verifier("block"), num_steps=N, check_contract=True,
    )
    rng = np.random.default_rng(11)
    finals = np.concatenate([sampler.sample(np.ones(3), rng=rng).sample for _ in range(3000)])
    mean, var = _terminal_law(A, [SIGMA] * N)
    assert stats.kstest(finals, stats.norm(mean, math.sqrt(var)).cdf).pvalue > 1e-3


def test_block_accepts_more_than_rmc():
    N, depth = 24, 6
    rounds = {}
    for rule in ("block", "rmc"):
        sampler = _batched(rule, depth, N, ConstantSchedule(SIGMA), check=False)
        result = sampler.sample(np.ones((2000, 3)), rng=np.random.default_rng(7))
        rounds[rule] = float(np.mean(result.rounds_per_trajectory))
    assert rounds["block"] < rounds["rmc"]


# ------------------------------------------------- torch: the batched chain path
torch = pytest.importorskip("torch")


def _torch_finals(sampler, images, repeats, seed):
    gen = torch.Generator().manual_seed(seed)
    return np.concatenate([
        sampler.sample(torch.ones((images, 3), dtype=torch.float64), rng=gen).samples.numpy().ravel()
        for _ in range(repeats)
    ])


def test_torch_block_uses_one_transfer_per_chain(monkeypatch):
    calls = []
    from specdiff.ops import TorchBackend
    ops = TorchBackend()
    original = type(ops).rank1_batch
    monkeypatch.setattr(type(ops), "rank1_batch",
                        lambda self, *a: calls.append(a[2].shape) or original(self, *a))
    _torch_finals(_batched("block", 4, 4, ConstantSchedule(SIGMA)), 3, 1, 0)
    assert calls and all(shape[1] == 1 for shape in calls)


@pytest.mark.parametrize("depth,N", [(2, 2), (5, 5), (4, 12)])
def test_torch_block_terminal_law_is_the_target_chain(depth, N):
    finals = _torch_finals(_batched("block", depth, N, ConstantSchedule(SIGMA)), 1000, 8,
                           depth * 100 + N)
    mean, var = _terminal_law(A, [SIGMA] * N)
    assert abs(finals.mean() - mean) < 4 * math.sqrt(var / len(finals))
    assert stats.kstest(finals, stats.norm(mean, math.sqrt(var)).cdf).pvalue > 1e-3


def test_torch_block_one_step_innovations_are_target_given_the_past():
    sampler = BatchedSpeculativeSampler(
        target=LinearGaussianTarget(A), proposal=ScaledProposal(0.3),
        schedule=ConstantSchedule(SIGMA), tree=DraftTree.chain(3),
        verifier=create_verifier("block"), num_steps=3, keep_trajectories=True,
    )
    gen = torch.Generator().manual_seed(2)
    traj = np.concatenate([
        sampler.sample(torch.ones((5000, 1), dtype=torch.float64), rng=gen)
        .trajectories[..., 0].numpy() for _ in range(4)
    ])
    for j in (1, 2, 3):
        w = (traj[:, j] - A * traj[:, j - 1]) / SIGMA
        prev = traj[:, j - 1]
        edges = np.quantile(prev, np.linspace(0, 1, 6))
        for lo, hi in zip(edges[:-1], edges[1:]):
            assert stats.kstest(w[(prev >= lo) & (prev <= hi)], "norm").pvalue > 1e-4


def test_torch_block_is_exact_through_deterministic_endpoints():
    sigmas = [0.0] + [SIGMA] * 6 + [0.0]
    finals = _torch_finals(_batched("block", 4, len(sigmas), TabulatedSchedule(sigmas)),
                           1000, 8, 5)
    mean, var = _terminal_law(A, sigmas)
    assert stats.kstest(finals, stats.norm(mean, math.sqrt(var)).cdf).pvalue > 1e-3


def test_torch_block_accepts_like_the_numpy_path():
    N, depth = 24, 6
    sampler = _batched("block", depth, N, ConstantSchedule(SIGMA), check=False)
    fast = sampler.sample(torch.ones((2000, 3), dtype=torch.float64),
                          rng=torch.Generator().manual_seed(7)).rounds_per_trajectory
    slow = sampler.sample(np.ones((2000, 3)), rng=np.random.default_rng(7)).rounds_per_trajectory
    fast, slow = np.asarray(fast, float), np.asarray(slow, float)
    se = math.sqrt(fast.var() / len(fast) + slow.var() / len(slow))
    assert abs(fast.mean() - slow.mean()) < 4 * se
