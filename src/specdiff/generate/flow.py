"""Shared generation code for the rectified-flow models in the SD3 convention.

PixelDiT and FLUX.2 use the churn target of :mod:`specdiff.models.sd3`; they
differ only in how the model is loaded, how each image is conditioned and how
the final states become pixels. Each of them describes this in a
:class:`FlowModel`, and :func:`main` does the rest: options and run config,
the image loop, shards, resume, the devices (``--devices``, ``--parallel``) and
``meta.json``. The layout of the output is the same as for the EDM and SD3
scripts, so the same scoring code reads it:

    samples.pt   uint8 (N, 3, H, W)
    meta.json    protocol + NFE accounting
    grid.png     preview montage

Image ``i`` starts from the noise of seed ``--seed + i``, so every rule starts
from the same states, whatever the number of devices or ``--sample-batch``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import torch

from specdiff import available_verifiers, create_verifier
from specdiff.generate.common import (
    Param, add_arguments, add_device_arguments, add_metrics, apply_config, at_least_one,
    load_shards, merged_metrics, metric_totals, non_negative, print_config_template,
    print_sampler_template, resolve_devices, run_signature, save_grid, start_image_workers,
    stop_workers, summarise_metrics, validate_reusable_shard, wait_for_workers,
)
from specdiff.generate.sd3 import build_sampler, build_tree
from specdiff.generate.verifier_options import check_verifier_options, parse_verifier_options
from specdiff.models import sd3
from specdiff.parallel import SplitVelocity, shard_bounds

REPORT_EVERY_S = 60.0


@dataclass
class FlowModel:
    """What one model adds to the shared generation code.

    ``params`` are the options of the model (sections ``model``,
    ``conditioning`` and ``execution``). The functions take the parsed
    ``args``:

    * ``build_denoiser(args)``: load the model on ``args.device``.
    * ``build_setting(args, denoiser)``: the :class:`specdiff.models.sd3.Setting`.
    * ``set_batch(args, denoiser, first, n)``: condition images
      ``first .. first + n - 1``.
    * ``to_uint8(args, denoiser, states)``: final states to uint8 pixels on the CPU.
    * ``split(args, denoiser, setting, max_nodes_per_device)``: a :class:`SplitVelocity`
      for ``--parallel split``.
    * ``describe(args, denoiser)``: the model fields of ``meta.json`` and of
      the run signature.
    """

    name: str
    params: tuple
    num_steps: int
    eps: float
    build_denoiser: Callable
    build_setting: Callable
    set_batch: Callable
    to_uint8: Callable
    split: Callable
    describe: Callable


def shared_params(model: FlowModel) -> tuple:
    """The options that every flow model has."""
    return (
        Param("num_steps", "schedule", model.num_steps, int, help="the horizon T",
              check=at_least_one),
        Param("eps", "schedule", model.eps, float, help="churn", check=non_negative),

        Param("rule", "method", "d-grs", str, choices=available_verifiers() + ("target",)),
        Param("verifier_options", "method", "{}", str, check=check_verifier_options,
              help="JSON object of per-rule constructor options, e.g. rass rank_policy"),
        Param("branching", "method", 2, int, help="K", check=at_least_one),
        Param("lookahead", "method", 3, int, help="L", check=at_least_one),
        Param("match", "method", "verification", str,
              choices=("verification", "budget"),
              help="how an rmc chain is sized against the (K, L) tree"),

        Param("seed", "sampling", 0, int),
        Param("num_samples", "sampling", 16, int, check=at_least_one),
        Param("sample_batch", "sampling", 1, int, check=non_negative,
              help="images per batched run; 0 = all at once"),

        Param("out", "", None, str, where="cli", required=True),
        Param("device", "", None, str, where="cli",
              help="the device of a one-device run (default: cuda:0 when one is "
                   "visible, else cpu); see --devices for several"),
        Param("overwrite", "", False, bool, where="cli",
              help="regenerate shards that already exist"),
        Param("check_contract", "", False, bool, where="cli"),
        Param("print_sampler_config", "", False, bool, where="cli",
              help="write a complete sampler config (every option at its "
                   "default) to stdout and exit"),
    )


def all_params(model: FlowModel) -> tuple:
    return model.params + shared_params(model)


def parse_args(model: FlowModel, argv=None, description: str = "") -> argparse.Namespace:
    params = all_params(model)
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(p, params)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--config",
                        help="JSON run configuration; see --print-config. "
                             "Explicit command-line flags override it")
    source.add_argument("--sampler-config",
                        help="JSON file or inline object of sampler options (prefetch, "
                             "evaluate_leaves) -- the `sampler` section of --config")
    p.add_argument("--print-config", action="store_true",
                   help="write a complete run configuration (every option at "
                        "its default) to stdout and exit")
    add_device_arguments(p)
    args = p.parse_args(argv)
    return apply_config(args, params, script=model.name)


def initial_noise(args, setting, first: int, n: int, generator) -> torch.Tensor:
    """The noise of images ``first .. first + n - 1``: image ``i`` uses seed ``--seed + i``."""
    noise = torch.stack([
        torch.randn(setting.state_shape, device=args.device, dtype=torch.float32,
                    generator=torch.Generator(device=args.device).manual_seed(args.seed + i))
        for i in range(first, first + n)
    ])
    # The shared stream (churn, accept and reject) restarts at every batch, so it
    # also does not depend on how the images are divided.
    generator.manual_seed(args.seed + 1_000_003 * first)
    return noise


def signature(model: FlowModel, args, setting, tree, denoiser) -> dict:
    return run_signature(model.name, args, setting, tree,
                         extra={**model.describe(args, denoiser), "endpoint_policy": "in_sampler"})


def generate_shard(model, args, setting, sampler, denoiser, start, count, out, rank):
    """Generate images ``start .. start + count - 1`` and write them as one shard."""
    shard = out / f"shard_{rank:03d}.pt"
    sig = signature(model, args, setting, sampler.tree, denoiser)
    if shard.exists() and not args.overwrite:
        validate_reusable_shard(shard, signature=sig, rank=rank, start=start, count=count)
        print(f"worker {rank}: reusing {shard.name}")
        return
    batch = args.sample_batch or count
    generator = torch.Generator(device=args.device)
    chunks, metrics = [], {}
    t0, done, last_report = time.time(), 0, 0.0
    while done < count:
        n = min(batch, count - done)
        first = start + done
        model.set_batch(args, denoiser, first, n)
        y0 = initial_noise(args, setting, first, n, generator)
        states, result = sd3.sample_trajectory(setting, sampler, y0, rng=generator,
                                               generator=generator)
        chunks.append(model.to_uint8(args, denoiser, states))
        add_metrics(metrics, metric_totals(result, num_steps=setting.num_steps,
                                           deterministic_steps=0))
        done += n
        now = time.time()
        if now - last_report > REPORT_EVERY_S or done == count:
            print(f"  worker {rank}: {done}/{count}  {done / max(now - t0, 1e-9):.2f} img/s  "
                  f"speedup {result.speedup:.2f}x  acc {result.acceptance_rate:.3f}",
                  flush=True)
            last_report = now
    summary = summarise_metrics(metrics)
    torch.save({"samples": torch.cat(chunks), "rank": rank, "start": start, "count": count,
                "run_signature": sig, "metric_totals": metrics,
                "target_calls": metrics["target_calls"],
                "target_states_evaluated": metrics["target_states_evaluated"],
                **summary, "seconds": time.time() - t0},
               str(shard) + ".tmp")
    os.replace(str(shard) + ".tmp", shard)


def merge_shards(model, args, setting, tree, denoiser, out, world):
    """Validate and concatenate the shards into one completed run."""
    sig = signature(model, args, setting, tree, denoiser)
    shards, parts = load_shards(out, signature=sig, num_samples=args.num_samples, world=world)
    samples = torch.cat([part["samples"] for part in parts])
    totals, summary = merged_metrics(parts)
    chain = args.rule != "target" and create_verifier(args.rule).requires_chain
    meta = {
        "model": model.name,
        "rule": args.rule,
        **model.describe(args, denoiser),
        "num_samples": int(samples.shape[0]),
        "image_shape": list(samples.shape[1:]),
        "state_shape": list(setting.state_shape),
        "total_steps": setting.total_steps,
        "speculative_steps": setting.num_steps,
        "deterministic_steps": list(setting.deterministic_steps),
        "endpoint_policy": "in_sampler",
        "eps": args.eps,
        "branching": args.branching if args.rule != "target" else 1,
        "lookahead": args.lookahead if args.rule != "target" else 1,
        "match": args.match if chain else None,
        "chain_depth": tree.depth if chain else None,
        "requires_chain": chain,
        "proposal_budget": tree.budget,
        "verification_budget": tree.verification_budget(
            evaluate_leaves=args.sampler["evaluate_leaves"]),
        "sample_batch": args.sample_batch or args.num_samples,
        "seed": args.seed,
        "noise_seed_rule": "image i: noise seed = seed + i",
        "num_processes": len(parts),
        **summary,
        "target_calls": totals["target_calls"],
        "target_states_evaluated": totals["target_states_evaluated"],
        "metric_totals": totals,
        "seconds": max(part["seconds"] for part in parts),
        "seconds_per_rank": [part["seconds"] for part in parts],
        "sampler": dict(args.sampler),
        "verifier_options": parse_verifier_options(args.verifier_options),
        "run_signature": sig,
    }
    torch.save(samples, out / "samples.pt.tmp")
    os.replace(out / "samples.pt.tmp", out / "samples.pt")
    for path in shards:
        path.unlink()
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    save_grid(samples, out / "grid.png")
    return meta


def main(model: FlowModel, module: str, argv=None, description: str = "") -> None:
    """Run one ``(rule, K, L, eps)`` configuration of ``model``."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--print-config" in argv:
        print_config_template(all_params(model), script=model.name)
        return
    if "--print-sampler-config" in argv:
        print_sampler_template()
        return
    args = parse_args(model, argv, description)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if args.device is None and not args.devices:
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    resolve_devices(args)
    rank, world = args.rank, args.world
    out = Path(args.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    workers = start_image_workers(args, module, argv)
    split = None
    try:
        with torch.inference_mode():
            denoiser = model.build_denoiser(args)
            setting = model.build_setting(args, denoiser)
            tree = build_tree(args, setting.num_steps)
            sampler = build_sampler(setting, tree, args)
            start, count = shard_bounds(args.num_samples, rank, world)
            if args.parallel == "split" and len(args.devices) > 1:
                nodes = (args.sample_batch or count) * tree.size
                split = model.split(args, denoiser, setting, -(-nodes // len(args.devices)))
                denoiser.velocity = split
            if rank == 0:
                print(f"{model.name} {args.rule}: {args.num_samples} images, "
                      f"states {setting.state_shape}, T={setting.total_steps}, eps={args.eps}")
                print(f"devices : {' '.join(args.devices)} (--parallel {args.parallel})")
                print(f"tree {tree}: proposal budget B={tree.budget}, "
                      f"verification budget |I|={tree.verification_budget()} nodes per round")
            print(f"worker {rank} on {args.device}: images {start}..{start + count - 1}",
                  flush=True)
            generate_shard(model, args, setting, sampler, denoiser, start, count, out, rank)
    except BaseException:
        stop_workers(workers)
        raise
    finally:
        if split is not None:
            split.close()
    wait_for_workers(workers)
    if rank == 0:
        print(json.dumps(merge_shards(model, args, setting, tree, denoiser, out, world),
                         indent=2))


def class_label(seed: int, image: int, num_classes: int) -> int:
    """The class of image ``image`` for ``--labels random``: from seed ``seed + image``."""
    import numpy as np

    return int(np.random.default_rng(seed + image).integers(num_classes))


def batch_prompt_ids(args, first: int, n: int) -> Sequence[int]:
    """Global prompt ids of images ``first .. first + n - 1`` (all 0 for one --prompt)."""
    return list(range(first, first + n)) if args.prompts else [0] * n
