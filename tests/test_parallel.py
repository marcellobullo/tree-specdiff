"""The multi-device options of the generation scripts, on two CPU devices.

`--parallel split` must give the same samples as one device: only the device
that computes a node changes, and the toy models compute each node alone.
`--parallel images` must produce one complete run from one shard per device.
Both start real worker processes, so these tests take a few seconds each.
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from specdiff.generate import edm, sd3  # noqa: E402
from specdiff.generate.common import _without_device_options, resolve_devices  # noqa: E402
from specdiff.models import toy_edm  # noqa: E402
from specdiff.parallel import SplitVelocity, check_split  # noqa: E402

EDM = ["--toy", "--toy-resolution", "8", "--toy-classes", "10", "--rule", "d-grs",
       "--branching", "2", "--lookahead", "2", "--num-steps", "12", "--eps", "0.3",
       "--num-samples", "6", "--progress", "none"]
SD3 = ["--toy", "--toy-resolution", "64", "--rule", "rass", "--branching", "2",
       "--lookahead", "2", "--num-steps", "8", "--eps", "0.3", "--num-samples", "4",
       "--guidance-scale", "2.0", "--prompt", "a red cube"]


def _samples(out):
    return torch.load(out / "samples.pt"), json.loads((out / "meta.json").read_text())


def test_split_velocity_matches_one_device():
    local = toy_edm.build_velocity(8, 10, device="cpu")
    with SplitVelocity(local, ["cpu", "cpu", "cpu"], toy_edm.build_velocity, (8, 10),
                       (3, 8, 8), label_dim=10, max_nodes_per_device=16) as split:
        x = torch.randn(17, 3, 8, 8, generator=torch.Generator().manual_seed(0))
        t = torch.rand(17, generator=torch.Generator().manual_seed(1))
        labels = torch.nn.functional.one_hot(torch.arange(17) % 10, 10).float()
        report = check_split(split, x, t, labels)
        assert report["ok"] and report["devices_used"] == 3
        assert split.calls == [2, 1, 1] and split.nodes == [17 + 6, 6, 5]


@pytest.mark.parametrize("module,argv", [(edm, EDM), (sd3, SD3)], ids=["edm", "sd3"])
def test_split_run_equals_one_device_run(module, argv, tmp_path):
    module.main([*argv, "--device", "cpu", "--out", str(tmp_path / "one")])
    module.main([*argv, "--devices", "cpu", "cpu", "--parallel", "split",
                 "--out", str(tmp_path / "split")])
    one, meta_one = _samples(tmp_path / "one")
    split, meta_split = _samples(tmp_path / "split")
    assert torch.equal(one, split)
    assert meta_one["target_calls"] == meta_split["target_calls"]
    assert meta_one["run_signature"] == meta_split["run_signature"]


def test_image_workers_write_one_complete_run(tmp_path):
    edm.main([*EDM, "--devices", "cpu", "cpu", "--parallel", "images",
              "--out", str(tmp_path)])
    samples, meta = _samples(tmp_path)
    assert samples.shape == (6, 3, 8, 8) and samples.dtype == torch.uint8
    assert meta["num_processes"] == 2 and meta["num_samples"] == 6
    assert not list(tmp_path.glob("shard_*.pt"))
    assert not list(tmp_path.glob("progress_rank*"))


def test_device_options_are_removed_before_the_workers_get_them():
    argv = ["--toy", "--devices", "cuda:0", "cuda:1", "--parallel", "images",
            "--device=cpu", "--shard", "0/2", "--out", "x"]
    assert _without_device_options(argv) == ["--toy", "--out", "x"]


@pytest.mark.parametrize("extra,expected", [
    ([], ("none", 1)),
    (["--devices", "cpu", "cpu"], ("images", 2)),
    (["--devices", "cpu", "cpu", "--parallel", "split"], ("split", 1)),
])
def test_default_parallel_mode(extra, expected, tmp_path):
    args = edm.parse_args([*EDM, "--out", str(tmp_path), *extra])
    resolve_devices(args)
    assert (args.parallel, args.world) == expected
    assert args.device == args.devices[0]


def test_parallel_none_with_several_devices_is_an_error(tmp_path):
    args = edm.parse_args([*EDM, "--out", str(tmp_path), "--devices", "cpu", "cpu",
                           "--parallel", "none"])
    with pytest.raises(SystemExit, match="one device"):
        resolve_devices(args)


# ------------------------------------------------------------- the flow-model core
def _toy_flow_model():
    """A FlowModel on the toy SD3 pipeline: the core of the PixelDiT and FLUX.2 scripts."""
    from specdiff.generate.flow import FlowModel, batch_prompt_ids
    from specdiff.generate.common import Param
    from specdiff.models import sd3 as sd3_model
    from specdiff.models.toy_sd3 import ToySD3Pipeline

    prompts = ["a red cube", "a blue ball", "a green tree", "a cat"]

    def build_denoiser(args):
        pipe = ToySD3Pipeline(resolution_px=64, device=args.device)
        return sd3_model.SD3Denoiser(pipe, prompts, guidance_scale=2.0, resolution_px=64)

    def set_batch(args, den, first, n):
        den.batch_ids = list(range(first, first + n))
        den.set_prompt_batch(den.batch_ids)

    def split(args, den, setting, max_nodes_per_device):
        spec = {"toy": True, "prompts": prompts, "negative_prompt": "", "guidance_scale": 2.0,
                "resolution_px": 64, "encode_batch": 16}
        return SplitVelocity(den.velocity, args.devices, sd3_model.build_velocity, (spec,),
                             setting.state_shape, max_nodes_per_device=max_nodes_per_device,
                             meta_map=lambda chunk: [den.batch_ids[int(i)] for i in chunk])

    return FlowModel(
        name="toyflow", params=(Param("prompts", "conditioning", "four", str),),
        num_steps=8, eps=0.3, build_denoiser=build_denoiser,
        build_setting=lambda args, den: sd3_model.build(den, num_steps=args.num_steps,
                                                        eps=args.eps),
        set_batch=set_batch,
        to_uint8=lambda args, den, x: sd3_model.to_uint8(den.decode_pixels(x)).cpu(),
        split=split, describe=lambda args, den: {"prompts": prompts})


def test_flow_core_split_equals_one_device(tmp_path):
    from specdiff.generate import flow

    model = _toy_flow_model()
    argv = ["--rule", "rass", "--branching", "2", "--lookahead", "2", "--num-samples", "4",
            "--sample-batch", "2"]
    flow.main(model, "unused", [*argv, "--device", "cpu", "--out", str(tmp_path / "one")])
    flow.main(model, "unused", [*argv, "--devices", "cpu", "cpu", "--parallel", "split",
                                "--out", str(tmp_path / "split")])
    one, meta_one = _samples(tmp_path / "one")
    split, meta_split = _samples(tmp_path / "split")
    assert one.shape == (4, 3, 64, 64)
    assert torch.equal(one, split)
    assert meta_one["target_calls"] == meta_split["target_calls"]
