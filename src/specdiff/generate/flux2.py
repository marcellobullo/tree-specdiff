"""Generate text-to-image samples with FLUX.2 [klein] base 9B through specdiff.

FLUX.2 is a rectified-flow model in latent space with one text encoder
(Qwen3-8B). The captions are encoded once into a table on disk
(``--prompt-cache``, default ``<out>/prompt-cache``); the transformer processes
never load the text encoder, so the split workers of ``--parallel split`` only
read that table.

    python -m specdiff.generate.flux2 \\
        --model-dir /path/FLUX.2-klein-base-9B --prompts coco30k_val2014.txt \\
        --rule rass --branching 6 --lookahead 2 --num-steps 50 --eps 0.8 \\
        --num-samples 100 --devices cuda:0 cuda:1 cuda:2 cuda:3 --parallel split \\
        --out results/flux2/rass_K6_L2

``--model-dir`` is a local diffusers directory (default: $SPECDIFF_FLUX2_DIR).
With ``--prompts FILE`` image ``i`` uses line ``i``; ``--prompt`` gives one
caption to every image. See :mod:`specdiff.generate.flow` for the output and
the device options.
"""

from __future__ import annotations

from pathlib import Path

import torch

from specdiff.generate.common import Param, at_least_one, file_identity
from specdiff.generate.flow import FlowModel, batch_prompt_ids, main as flow_main
from specdiff.generate.sd3 import load_prompts
from specdiff.models import flux2 as fm
from specdiff.models import sd3
from specdiff.parallel import SplitVelocity

PARAMS = (
    Param("model_dir", "model", fm.MODEL_DIR, str,
          help="local diffusers directory of FLUX.2 [klein] base 9B"),
    Param("resolution_px", "model", 512, int, check=at_least_one),
    Param("prompt", "conditioning", "a photo of a cat", str,
          help="one caption for the whole run"),
    Param("prompts", "conditioning", None, str,
          help="file of captions, one per line; image i uses line i. Overrides --prompt"),
    Param("guidance_scale", "conditioning", 4.0, float),
    Param("nodes_per_forward", "execution", 32, int, check=at_least_one,
          help="latents per transformer forward (x2 with guidance)"),
    Param("decode_batch", "execution", 4, int, check=at_least_one,
          help="latents decoded by the VAE per call"),
    Param("prompt_cache", "", None, str, where="cli",
          help="directory of the encoded caption table (default: <out>/prompt-cache)"),
)


def _prompts(args):
    return load_prompts(args.prompts, args.num_samples) if args.prompts else [args.prompt]


def _table(args) -> str:
    cache = args.prompt_cache or str(Path(args.out) / "prompt-cache")
    return str(fm.encode_prompts(args.model_dir, _prompts(args), cache, args.device))


def build_denoiser(args) -> fm.Flux2Denoiser:
    if not args.model_dir:
        raise SystemExit("--model-dir is required (or set SPECDIFF_FLUX2_DIR)")
    table = _table(args)
    denoiser = fm.Flux2Denoiser(args.model_dir, table, args.device,
                                resolution=args.resolution_px, guidance_scale=args.guidance_scale,
                                nodes_per_forward=args.nodes_per_forward, load_vae=True)
    denoiser.prompt_table = table
    return denoiser


def build_setting(args, denoiser) -> sd3.Setting:
    sigmas = fm.sigma_grid(args.model_dir, args.num_steps, args.resolution_px)
    return fm.build(denoiser, sigmas, eps=args.eps)


def set_batch(args, denoiser, first: int, n: int) -> None:
    ids = batch_prompt_ids(args, first, n)
    denoiser.batch_ids = ids
    denoiser.set_prompt_batch(ids)


def to_uint8(args, denoiser, states):
    return torch.cat([
        sd3.to_uint8(denoiser.decode_pixels(states[i:i + args.decode_batch])).cpu()
        for i in range(0, states.shape[0], args.decode_batch)
    ])


def split(args, denoiser, setting, max_nodes_per_device: int) -> SplitVelocity:
    spec = {"model_dir": args.model_dir, "prompt_table": denoiser.prompt_table,
            "resolution": args.resolution_px, "guidance": args.guidance_scale,
            "nodes_per_forward": args.nodes_per_forward}
    # The nodes carry indices into the current prompt batch; the workers get global ids.
    return SplitVelocity(denoiser.velocity, args.devices, fm.build_velocity, (spec,),
                         setting.state_shape, max_nodes_per_device=max_nodes_per_device,
                         meta_map=lambda chunk: [denoiser.batch_ids[int(i)] for i in chunk])


def describe(args, denoiser) -> dict:
    return {"model_dir": str(args.model_dir), "prompts_file": file_identity(args.prompts),
            "prompt": None if args.prompts else args.prompt,
            "guidance_scale": args.guidance_scale, "resolution_px": args.resolution_px}


MODEL = FlowModel(name="flux2", params=PARAMS, num_steps=50, eps=0.8,
                  build_denoiser=build_denoiser, build_setting=build_setting,
                  set_batch=set_batch, to_uint8=to_uint8, split=split, describe=describe)


def main(argv=None) -> None:
    flow_main(MODEL, "specdiff.generate.flux2", argv, description=__doc__)


if __name__ == "__main__":
    main()
