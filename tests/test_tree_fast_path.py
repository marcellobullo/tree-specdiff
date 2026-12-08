"""The one-transfer acceptance walk (BatchedSpeculativeSampler._accept_tree) on torch.

The NumPy suite never reaches this path (it needs TorchBackend.rank1_stats), so it is
checked here directly: on a linear-Gaussian chain the final law is known in closed
form, and a deliberately mismatched proposal makes both acceptances and residual draws
frequent. Any error in the walk -- wrong frame, wrong child, wrong residual shift,
reused uniforms -- moves the mean or the variance.
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from specdiff import BatchedSpeculativeSampler, DraftTree, create_verifier  # noqa: E402
from specdiff.kernels import ConstantSchedule, ProposalTransition, TargetTransition  # noqa: E402

A, A_PROP, SIGMA, DIM = 0.9, 0.6, 0.5, 4


class Linear(TargetTransition):
    def means(self, indices_in_batch, states, steps):
        return A * states

    def freeze_drift(self, states, means, steps):
        return means - states

    def apply_drift(self, drift, states, steps):
        return states + drift


class Mismatched(ProposalTransition):
    def means(self, indices_in_batch, states, steps):
        return A_PROP * states


CASES = [("d-grs", DraftTree.uniform(2, 3), False), ("d-grs", DraftTree.uniform(2, 3), True),
         ("d-grs", DraftTree.from_widths([3, 1, 1]), True), ("d-grs", DraftTree.uniform(3, 2), False),
         ("rmc", DraftTree.chain(4), False), ("rmc", DraftTree.chain(6), True),
         ("rass", DraftTree.uniform(2, 3), True), ("rass", DraftTree.from_widths([3, 1, 1]), True),
         ("rass", DraftTree.uniform(4, 2), False)]


@pytest.mark.parametrize("rule,tree,leaves", CASES)
def test_fast_walk_samples_the_target_law(rule, tree, leaves):
    N, batch, reps = 7, 4000, 3
    target = Linear()
    sampler = BatchedSpeculativeSampler(target, Mismatched(), ConstantSchedule(SIGMA), tree,
                                        create_verifier(rule), num_steps=N, prefetch="nearest",
                                        evaluate_leaves=leaves)
    used = []
    original = sampler._accept_tree

    def spy(*a, **k):
        out = original(*a, **k)
        used.append(out is not None)
        if out is not None:
            used.append(("acc", sum(out[1]), "rej", sum(out[2])))
        return out
    sampler._accept_tree = spy
    gen = torch.Generator().manual_seed(11)
    x0 = torch.ones((batch, DIM), dtype=torch.float64)
    finals = torch.cat([sampler.sample(x0, rng=gen, record=False).samples for _ in range(reps)])
    assert any(u is True for u in used), "fast path was not taken"
    acc = sum(u[1] for u in used if isinstance(u, tuple))
    rej = sum(u[3] for u in used if isinstance(u, tuple))
    assert acc > 0 and rej > 0, (acc, rej)
    mean = A ** N
    var = SIGMA ** 2 * sum(A ** (2 * k) for k in range(N))
    n = finals.numel()
    assert abs(finals.mean().item() - mean) < 4.5 * math.sqrt(var / n)
    assert abs(finals.var().item() / var - 1.0) < 0.04


@pytest.mark.parametrize("rule", ["d-grs", "rass"])
def test_fast_walk_matches_level_loop_in_distribution(rule):
    """Same sampler, fast path vs forced level loop: final moments agree."""
    N, batch = 7, 6000
    out = {}
    for name in ("fast", "loop"):
        sampler = BatchedSpeculativeSampler(Linear(), Mismatched(), ConstantSchedule(SIGMA),
                                            DraftTree.uniform(2, 3), create_verifier(rule),
                                            num_steps=N, prefetch="nearest", evaluate_leaves=True)
        if name == "loop":
            sampler._tree_fast_ok = lambda *a, **k: False
        gen = torch.Generator().manual_seed(5)
        x = sampler.sample(torch.ones((batch, DIM), dtype=torch.float64), rng=gen, record=False).samples
        out[name] = (x.mean().item(), x.var().item())
    sd = math.sqrt(out["loop"][1] / (batch * DIM))
    assert abs(out["fast"][0] - out["loop"][0]) < 6 * sd
    assert abs(out["fast"][1] / out["loop"][1] - 1.0) < 0.05


class AffineChurnLike(TargetTransition):
    """mean = a x + b tanh(x): the delayed drift freezes tanh(x) at the root, so drafted
    means are stale away from it and both acceptance and residual branches occur."""

    step_offset = 0

    def __init__(self, steps, a=0.9, b=0.5):
        super().__init__()
        self.a, self.b, self.steps = a, b, steps

    def _coefficients(self, device, dtype):
        n = self.steps + 1
        return {"a": torch.full((n,), self.a, dtype=dtype, device=device),
                "b": torch.full((n,), self.b, dtype=dtype, device=device)}

    def means(self, indices_in_batch, states, steps):
        return self.a * states + self.b * torch.tanh(states)

    def freeze_drift(self, states, means, steps):
        return (means - self.a * states) / self.b

    def apply_drift(self, drift, states, steps):
        return self.a * states + self.b * drift


@pytest.mark.parametrize("rule,tree", [("d-grs", DraftTree.uniform(2, 3)), ("rmc", DraftTree.chain(5)),
                                       ("d-grs", DraftTree.from_widths([3, 1, 1])),
                                       ("rass", DraftTree.uniform(2, 3))])
def test_lean_draft_and_fast_walk_match_original_paths(rule, tree):
    from specdiff import DelayedDriftProposal
    N, batch, reps = 7, 4, 1500
    out = {}
    for name in ("fast", "original"):
        target = AffineChurnLike(N)
        sampler = BatchedSpeculativeSampler(target, DelayedDriftProposal(target), ConstantSchedule(SIGMA),
                                            tree, create_verifier(rule), num_steps=N,
                                            prefetch="nearest", evaluate_leaves=True)
        taken = []
        if name == "original":
            sampler._tree_fast_ok = lambda *a, **k: False
            sampler._lean_draft_ok = lambda *a, **k: False
        else:
            lean = sampler._draft_lean
            sampler._draft_lean = lambda *a, **k: (taken.append(1), lean(*a, **k))[1]
        gen = torch.Generator().manual_seed(21)
        x0 = torch.full((batch, DIM), 1.5, dtype=torch.float64)
        finals = torch.cat([sampler.sample(x0, rng=gen, record=False).samples for _ in range(reps)])
        if name == "fast":
            assert taken, "lean drafting was not taken"
        out[name] = finals
    a, b = out["fast"], out["original"]
    n = a.numel()
    assert abs(a.mean().item() - b.mean().item()) < 5 * math.sqrt((a.var() + b.var()).item() / n)
    assert abs(a.var().item() / b.var().item() - 1.0) < 0.06


@pytest.mark.parametrize("delta,k", [(0.05, 2), (0.4, 3), (1.0, 2), (1.7, 4), (3.0, 3)])
def test_rejection_residual_matches_inverse_cdf(delta, k):
    """Both RASS residual samplers draw (q - p_omega)_+: two-sample KS test."""
    import numpy as np
    from scipy.stats import ks_2samp
    from specdiff.verifiers.rass import _residual_by_rejection, _residual_cdf, rank_weights
    w = rank_weights(delta, k)
    gen = np.random.default_rng(3)
    rej = np.array([_residual_by_rejection(delta, w, gen)[0] for _ in range(4000)])
    cdf = _residual_cdf(delta, w)
    inv = np.array([cdf.sample(u) for u in gen.random(4000)])
    assert ks_2samp(rej, inv).pvalue > 1e-3


def test_preloaded_weights_equal_solved(tmp_path, monkeypatch):
    from specdiff.verifiers import rass
    full = rass.rank_weight_grid()
    grid = [full[5], full[3000], full[-1]]
    assert all(float(f"{d:.3g}") == d for d in full)
    monkeypatch.setattr(rass, "rank_weight_grid", lambda: grid)
    path = tmp_path / "w.npz"
    rass.save_rank_weights(path, [3])
    rass._WEIGHTS.clear()
    assert rass.preload_rank_weights(path) == len(grid)
    for d in grid:
        assert rass._WEIGHTS[(d, 3)] == rass._solve_weights(d, 3)
