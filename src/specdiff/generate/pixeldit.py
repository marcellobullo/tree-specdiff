"""Generate class-conditional ImageNet images with PixelDiT through specdiff.

PixelDiT (NVlabs) is a rectified-flow model in pixel space. It needs its own
code: give a checkout of https://github.com/NVlabs/PixelDiT with
``--pixeldit-repo`` (or set SPECDIFF_PIXELDIT_REPO) and the checkpoint with
``--ckpt``.

    python -m specdiff.generate.pixeldit \\
        --ckpt /path/pixeldit_xl_256.pt --pixeldit-repo /path/PixelDiT \\
        --rule rass --branching 6 --lookahead 2 --num-steps 100 --eps 0.8 \\
        --num-samples 100 --devices cuda:0 cuda:1 cuda:2 cuda:3 --parallel split \\
        --out results/pixeldit/rass_K6_L2

``--labels random`` (the default) gives image ``i`` the class drawn from seed
``--seed + i``; a class index gives every image that class. Classifier-free
guidance is applied only inside ``--guidance-interval``, as in the reference
sampler. See :mod:`specdiff.generate.flow` for the output and the device options.
"""

from __future__ import annotations

from specdiff.generate.common import Param, at_least_one, file_identity, positive
from specdiff.generate.flow import FlowModel, class_label, main as flow_main
from specdiff.models import pixeldit as pm
from specdiff.models import sd3
from specdiff.parallel import SplitVelocity

PARAMS = (
    Param("ckpt", "model", None, str, help="PixelDiT checkpoint (.pt state dict)"),
    Param("pixeldit_repo", "model", None, str,
          help="checkout of NVlabs/PixelDiT (default: $SPECDIFF_PIXELDIT_REPO)"),
    Param("shift", "schedule", 1.0, float, check=positive,
          help="time shift of the grid; 1 at 256 px"),
    Param("labels", "conditioning", "random", str,
          help="'random': image i gets the class drawn from seed (--seed + i); "
               "or a class index for every image"),
    Param("guidance_scale", "conditioning", 3.25, float),
    Param("guidance_interval", "conditioning", "0.1,1.0", str,
          help="guidance is applied for lo < t < hi (PixelDiT time, 0 = noise)"),
    Param("nodes_per_forward", "execution", 96, int, check=at_least_one,
          help="nodes per network forward (each node runs twice with guidance); larger calls are divided"),
)


def _interval(args):
    lo, hi = (float(v) for v in args.guidance_interval.split(","))
    return lo, hi


def build_denoiser(args) -> pm.PixelDiTDenoiser:
    if not args.ckpt:
        raise SystemExit("--ckpt is required")
    return pm.PixelDiTDenoiser(args.ckpt, args.device, pixeldit_repo=args.pixeldit_repo,
                               guidance_scale=args.guidance_scale, interval=_interval(args),
                               nodes_per_forward=args.nodes_per_forward)


def build_setting(args, denoiser) -> sd3.Setting:
    return pm.build(denoiser, num_steps=args.num_steps, eps=args.eps, shift=args.shift)


def set_batch(args, denoiser, first: int, n: int) -> None:
    if args.labels == "random":
        labels = [class_label(args.seed, i, denoiser.num_classes) for i in range(first, first + n)]
    else:
        labels = [int(args.labels)] * n
    denoiser.set_class_batch(labels)


def to_uint8(args, denoiser, states):
    return sd3.to_uint8(states).cpu()


def split(args, denoiser, setting, max_nodes_per_device: int) -> SplitVelocity:
    spec = {"ckpt": args.ckpt, "pixeldit_repo": args.pixeldit_repo,
            "guidance": args.guidance_scale, "interval": _interval(args)}
    # The nodes carry indices into the current class batch; the workers get the classes.
    return SplitVelocity(denoiser.velocity, args.devices, pm.build_velocity, (spec,),
                         setting.state_shape, max_nodes_per_device=max_nodes_per_device,
                         meta_map=lambda chunk: [int(denoiser.labels[int(i)]) for i in chunk])


def describe(args, denoiser) -> dict:
    return {"ckpt": file_identity(args.ckpt), "labels": args.labels,
            "guidance_scale": args.guidance_scale, "guidance_interval": list(_interval(args)),
            "num_classes": denoiser.num_classes}


MODEL = FlowModel(name="pixeldit", params=PARAMS, num_steps=100, eps=0.8,
                  build_denoiser=build_denoiser, build_setting=build_setting,
                  set_batch=set_batch, to_uint8=to_uint8, split=split, describe=describe)


def main(argv=None) -> None:
    flow_main(MODEL, "specdiff.generate.pixeldit", argv, description=__doc__)


if __name__ == "__main__":
    main()
