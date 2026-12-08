"""The runtime baseline must preserve the intended stochastic target."""

import numpy as np
import pytest
from types import SimpleNamespace

torch = pytest.importorskip("torch")

from specdiff.models import sd3
from specdiff.timing import standard_sample, summarize_trials
from specdiff.timing import ForwardCounter
from specdiff.timing.trials import edm_image_trial as image_trial
from specdiff.models import edm as pixel
from specdiff.models.toy_edm import GaussianEDMPrecond
from specdiff import BatchedSpeculativeSampler, DelayedDriftProposal, DraftTree, create_verifier


class CurvedVelocity:
    state_shape = (2, 2, 2)

    def velocity(self, states, times, indices=None):
        # Unlike the constant-data toy, the last Euler step cannot erase an
        # incorrect earlier transition, variance, or random-number stream.
        return 0.1 * states + times.sin().view(-1, 1, 1, 1)


@pytest.mark.parametrize("churn", [0., .8])
def test_direct_baseline_matches_explicit_transition_simulation(churn):
    setting = sd3.build(CurvedVelocity(), num_steps=12, eps=churn)
    initial = torch.randn((1, 2, 2, 2), generator=torch.Generator().manual_seed(9))
    expected = initial.clone()
    generator = torch.Generator().manual_seed(17)
    for step in range(setting.num_steps):
        mean, std = setting.target.kernel(expected, [step], [0])
        assert float(std[0]) == pytest.approx(setting.schedule(step), rel=1e-6)
        expected = mean
        if float(std[0]) > 0:
            expected = expected + std[0] * torch.randn(
                expected.shape, generator=generator, dtype=expected.dtype)
    actual = standard_sample(setting, initial, torch.Generator().manual_seed(17))
    # The schedule is constructed in float64; kernel() computes its equivalent
    # scale in the state's float32, so compare at float32 numerical accuracy.
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
    assert setting.target.num_calls == setting.num_steps
    assert setting.target.num_states == setting.num_steps


def test_speedup_is_ratio_of_matched_elapsed_times_with_failures_retained():
    trials = [dict(method=method, prompt_id=prompt, repeat=0, status="ok",
                 generation_seconds=seconds, target_calls=12)
            for method, values in [("standard", [1., 9.]), ("dgrs", [1., 3.])]
            for prompt, seconds in enumerate(values)]
    # An unmatched success must not enter the paired speedup denominator.
    trials.append(dict(method="dgrs", prompt_id=2, repeat=0, status="ok",
                     generation_seconds=100., target_calls=12))
    trials.append(dict(method="dgrs", prompt_id=3, repeat=0, status="out_of_memory"))
    result = summarize_trials(trials)
    assert result["dgrs"]["speedup_vs_standard"] == 2.5
    assert result["dgrs"]["paired_trials_vs_standard"] == 2
    assert result["dgrs"]["n"] == 3
    assert result["standard"]["speedup_vs_standard"] == 1.
    assert np.all(np.isfinite(result["dgrs"]["speedup_prompt_bootstrap_95ci"]))


@pytest.mark.parametrize("speculative", [False, True])
def test_pixel_latency_includes_deterministic_endpoint_calls(speculative):
    denoiser = pixel.EDMDenoiser(GaussianEDMPrecond(img_resolution=8, label_dim=4))
    setting = pixel.build(denoiser, num_steps=6, eps=.3)
    denoiser.benchmark_labels = torch.tensor([3])
    counter = ForwardCounter(denoiser.velocity)
    denoiser.velocity = counter
    sampler = None
    if speculative:
        sampler = BatchedSpeculativeSampler(
            setting.target, DelayedDriftProposal(setting.target), setting.schedule,
            DraftTree.uniform(2, 2), create_verifier("d-grs"), num_steps=setting.num_steps,
        )
    trial = image_trial(SimpleNamespace(device="cpu"), None, setting, denoiser,
                      counter, sampler, 0, 17)
    assert trial["target_calls"] == trial["physical_forwards"]
    assert trial["target_calls"] >= 3
    if not speculative:
        assert trial["target_calls"] == 6
    assert trial["class_label"] == 3
    assert trial["generation_seconds"] >= trial["sampling_seconds"] > 0
