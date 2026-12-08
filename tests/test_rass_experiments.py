"""RASS wiring through every experiment family, without GPUs or checkpoints."""
import json

import numpy as np
import pytest

from specdiff.generate import gaussian_mixture as gm_sweep

from specdiff.generate import lazy

from specdiff.models import gaussian_mixture as models
from specdiff.generate.verifier_options import configured_verifier, parse_verifier_options


OPTIONS = {"rass": {"rank_policy": "max", "residual_complement": "nearest_projection"}}


def test_per_rule_options_do_not_leak_to_other_verifiers():
    options = parse_verifier_options(json.dumps(OPTIONS))
    assert configured_verifier("rass", options).rank_policy == "max"
    assert configured_verifier("rmc", options).requires_chain
    for bad in ['[]', '{"unknown": {}}', '{"rass": {"temperature": 2}}']:
        with pytest.raises((ValueError, TypeError)):
            parse_verifier_options(bad)


@pytest.mark.parametrize("leaves", [False, True])
def test_gm_eager_and_lazy_accept_variant_options(leaves):
    setting = models.build(dimension=4, num_components=2, num_steps=8, eps=.2)
    sampler, tree, _ = gm_sweep.build_sampler(
        setting, "rass", 2, 3, "nearest", leaves, "verification", OPTIONS)
    assert tree.branching == 2 and tree.depth == 3
    assert sampler.verifier.residual_complement == "nearest_projection"
    initial = setting.initial_state(np.random.default_rng(12))
    eager = sampler.sample(initial, rng=np.random.default_rng(13))
    deferred = lazy.simulate(
        setting, "rass", 2, 3, initial, np.random.default_rng(13),
        evaluate_leaves=leaves, verifier_options=OPTIONS)
    assert np.isfinite(eager.sample).all()
    assert np.isfinite(deferred.sample).all()
    assert eager.target_calls >= 1 and deferred.target_calls >= 1


@pytest.mark.parametrize("script", ["edm", "sd3"])
def test_image_cli_topology_options_and_signature(script, tmp_path):
    pytest.importorskip("torch")
    from specdiff.generate import edm as run_edm
    from specdiff.generate import sd3 as run_sd3
    from specdiff.generate.common import IGNORED_IN_SIGNATURE

    runner = run_edm if script == "edm" else run_sd3
    argv = ["--toy", "--out", str(tmp_path), "--rule", "rass",
            "--branching", "2", "--lookahead", "3",
            "--verifier-options", json.dumps(OPTIONS)]
    args = runner.parse_args(argv)
    assert "verifier_options" not in IGNORED_IN_SIGNATURE
    tree = runner.build_tree(args, 30)
    assert tree.branching == 2 and tree.depth == 3
    args.rule = "rmc"
    assert runner.build_tree(args, 30).depth == 7
    args.sampler["evaluate_leaves"] = True
    assert runner.build_tree(args, 30).depth == 14
    args.rule = "target"
    assert runner.build_tree(args, 30).depth == 1
    with pytest.raises(SystemExit):
        runner.parse_args(argv + ["--verifier-options", '{"rass":{"temperature":2}}'])


def test_plot_labels_include_rass():
    from specdiff.plotting import gaussian_mixture as plot_gm
    from specdiff.plotting import speedup as plot_edm
    assert "rass" in plot_gm.RULE_ORDER
    assert plot_edm.RULE_LABEL["rass"] == "RASS"
