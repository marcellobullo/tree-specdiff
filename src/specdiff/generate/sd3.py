"""Generate images from Stable Diffusion 3.5 through specdiff.

This is the latent-space counterpart of ``specdiff.generate.edm``. Sharding and
accounting follow the same structure, while conditioning, memory use, and
scoring differ.

    python -m specdiff.generate.sd3 \\
        --devices cuda:0 cuda:1 cuda:2 cuda:3 --parallel images \\
        --network stabilityai/stable-diffusion-3.5-medium \\
        --prompts prompts/coco30k.txt --guidance-scale 7.0 \\
        --rule d-grs --branching 2 --lookahead 3 \\
        --num-samples 256 --num-steps 28 --eps 0.25 \\
        --sample-batch 4 --forward-batch 16 --out results/sd3/dgrs

``--parallel split`` instead divides each target call between the GPUs, so each
image is faster. Its workers read the encoded captions from ``--prompt-cache``
(default ``<out>/prompt-cache``) and never load the text encoders.

Prompts
-------
`--prompt` fixes one caption for the whole run; `--prompts FILE` gives one per
line, and image ``i`` uses line ``i`` with seed ``--seed + i``. This produces a
paired comparison in which every rule receives the same prompt and starting
noise. Results are reproducible independently of GPU count.

Output (`--out`), identical in layout to the EDM script, so scoring is shared:
    samples.pt   uint8 (N, 3, H, W) -- decoded pixels, not latents
    meta.json    protocol + NFE accounting
    grid.png     preview montage

Memory
------
Classifier-free guidance **doubles every forward**, so a round asking for
`sample_batch x |I|` latents pushes twice that through the transformer. At
512px, use ``--forward-batch`` to bound activation memory without changing the
algorithm. Freeing the text
encoders after pre-encoding (the default) is what leaves room for a deep tree:
11.2 of the 16.3 GiB an SD3.5-medium pipeline holds is T5-XXL plus the CLIPs.

There is no FID here. These are samples of a *text conditional*, not of a
dataset distribution, so FID against real images is not the measurement; the
NFE and acceptance figures in `meta.json` are, and CLIP score is the quality
side.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

from specdiff import (  # noqa: E402
    BatchedSpeculativeSampler,
    DelayedDriftProposal,
    DraftTree,
    IdentityProposal,
    ResampleVerifier,
    create_verifier,
    available_verifiers,
)

from specdiff.models import sd3  # noqa: E402
from specdiff.generate.common import (  # noqa: E402
    Param, add_arguments, add_device_arguments, add_metrics, apply_config,
    at_least_one, file_identity, load_shards, merged_metrics, metric_totals,
    non_negative, positive, print_config_template, print_sampler_template,
    resolve_devices, run_signature, save_grid, split_max_nodes,
    start_image_workers, stop_workers, summarise_metrics,
    validate_reusable_shard, wait_for_workers,
)
from specdiff.parallel import SplitVelocity, shard_bounds  # noqa: E402,F401

from specdiff.generate.verifier_options import (
    configured_verifier, check_verifier_options, parse_verifier_options,
)

REPORT_EVERY_S = 60.0
DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


# The mirror of the EDM script's PARAMS; a test pins the shared names to the same
# section, kind and `where`, and the deliberate default differences to an
# explicit list. `where="cli"` is placement and is exactly what run_signature
# ignores.
PARAMS = (
    Param("network", "model", "stabilityai/stable-diffusion-3.5-medium", str,
          help="hub id or a local diffusers directory"),
    Param("toy", "model", False, bool,
          help="closed-form stand-in pipeline; no download, runs on CPU"),
    Param("toy_resolution", "model", 64, int, check=at_least_one),
    Param("resolution_px", "model", 512, int, check=at_least_one),
    Param("dtype", "model", "bfloat16", str, choices=tuple(sorted(DTYPES)),
          help="transformer/VAE dtype; the coupling math stays float32"),

    Param("num_steps", "schedule", 28, int, help="the horizon T",
          check=at_least_one),
    Param("eps", "schedule", 0.25, float, help="churn", check=non_negative),
    Param("s_noise", "schedule", 1.0, float, check=positive,
          help="EDM's S_noise: scales the transition std and not the churn "
               "mean, so it is not a reparameterisation of --eps"),
    Param("shift", "schedule", sd3.DEFAULT_SHIFT, float, check=positive,
          help="timestep shift; SD3.5 ships 3.0"),

    Param("rule", "method", "d-grs", str, choices=available_verifiers() + ("target",)),
    Param("verifier_options", "method", "{}", str, check=check_verifier_options,
          help="JSON object of per-rule constructor options, e.g. rass rank_policy"),
    Param("branching", "method", 2, int, help="K", check=at_least_one),
    Param("lookahead", "method", 3, int, help="L", check=at_least_one),
    Param("match", "method", "verification", str,
          choices=("verification", "budget"),
          help="how an rmc chain is sized against the (K, L) tree"),

    Param("seed", "sampling", 0, int),
    Param("num_samples", "sampling", 256, int, check=at_least_one),
    Param("sample_batch", "sampling", 0, int, check=non_negative,
          help="0 = all at once"),

    Param("prompt", "conditioning", "a photo of a cat", str,
          help="one caption for the whole run"),
    Param("prompts", "conditioning", None, str,
          help="file of captions, one per line. Image i uses line i at "
               "seed (--seed + i). Overrides --prompt"),
    Param("negative_prompt", "conditioning", "", str,
          help="used only when --guidance-scale > 1"),
    Param("guidance_scale", "conditioning", 7.0, float,
          help=">1 enables CFG, which doubles every forward"),

    Param("forward_batch", "execution", 0, int, check=non_negative,
          help="latents per transformer forward (0 = the whole tree in "
               "one call). Exact -- same RNG, accept/reject and NFE -- "
               "but not bit-reproducible across values, so keep it "
               "fixed across a comparison set"),
    Param("encode_batch", "execution", 16, int,
          help="captions encoded per text-encoder call"),
    Param("decode_batch", "execution", 8, int, check=at_least_one,
          help="latents VAE-decoded per call; the decode peaks higher "
               "than the transformer at 1024px"),
    Param("keep_text_encoders", "execution", False, bool,
          help="keep the text encoders resident after pre-encoding. They "
               "are 11.2 of 16.3 GiB and never called again"),
    Param("encode_device", "execution", None, str,
          help="where the text encoders run, e.g. `cpu`. Unset keeps them "
               "with the transformer, which needs all 16.3 GiB resident "
               "at once; `cpu` leaves only the transformer and the VAE on "
               "the GPU and drops the peak to ~4.8 GiB, at a few minutes "
               "of CPU encoding per run. Required below ~16 GiB of VRAM"),

    Param("prompt_cache", "", None, str, where="cli",
          help="directory to cache the encoded captions in. Every cell of "
               "a sweep encodes the same caption set, so this turns one "
               "encode per cell into one for the grid. Placement, not "
               "protocol: the key covers the model, the captions, the "
               "negative prompt, the dtype, --encode-device and "
               "--encode-batch, so a hit is the same computation and not "
               "merely the same text. Ignored with --toy"),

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


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_arguments(p, PARAMS)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--config",
                        help="JSON run configuration; see --print-config. "
                             "Explicit command-line flags override it")
    source.add_argument("--sampler-config",
                        help="JSON file or inline object of sampler options (prefetch, "
                             "evaluate_leaves) -- the `sampler` section of "
                             "--config, which supersedes this")
    p.add_argument("--print-config", action="store_true",
                   help="write a complete run configuration (every option at "
                        "its default) to stdout and exit")
    add_device_arguments(p)
    args = p.parse_args(argv)
    # Resolved here, not in main(), so `args` carries the settings actually in
    # force: run_signature reads them straight out of vars(args).
    return apply_config(args, PARAMS, script="sd3")


def load_prompts(path: str, num_samples: int) -> list[str]:
    """Load the first ``num_samples`` lines of a caption file.

    Prefix selection ensures that smaller sweeps and later full runs share
    captions for their common indices.
    """
    lines = Path(path).read_text().splitlines()
    prompts = [ln.strip() for ln in lines if ln.strip()]
    if len(prompts) != len(lines):
        raise SystemExit(f"{path}: blank lines would break the index-to-line map")
    if num_samples > len(prompts):
        raise SystemExit(
            f"--num-samples {num_samples} exceeds the {len(prompts)} captions in "
            f"{path}; each image needs its own"
        )
    return prompts[:num_samples]


def build_denoiser(args) -> sd3.SD3Denoiser:
    prompt = load_prompts(args.prompts, args.num_samples) if args.prompts else args.prompt
    if args.toy:
        from specdiff.models.toy_sd3 import ToySD3Pipeline

        pipe = ToySD3Pipeline(resolution_px=args.toy_resolution, device=args.device)
        return sd3.SD3Denoiser(
            pipe, prompt, negative_prompt=args.negative_prompt,
            guidance_scale=args.guidance_scale, resolution_px=args.toy_resolution,
            encode_batch=args.encode_batch,
            free_text_encoders=not args.keep_text_encoders,
        )
    return sd3.SD3Denoiser.from_pretrained(
        args.network, device=args.device, dtype=DTYPES[args.dtype],
        encode_device=args.encode_device, prompt_cache=args.prompt_cache,
        prompt=prompt, negative_prompt=args.negative_prompt,
        guidance_scale=args.guidance_scale, resolution_px=args.resolution_px,
        encode_batch=args.encode_batch,
        free_text_encoders=not args.keep_text_encoders,
    )


def matched_chain_depth(tree: DraftTree, num_steps: int, match: str) -> int:
    """Depth of the rmc chain matching `tree`; see `specdiff.generate.edm.matched_chain_depth`."""
    return create_verifier("rmc").matched_tree(
        tree, num_steps=num_steps, match=match
    ).depth


def build_setting(args, denoiser) -> sd3.Setting:
    """The one place the schedule is assembled from the parsed arguments.

    Extracted so a schedule parameter cannot be threaded here and silently
    defaulted in the tests that rebuild the same object.
    """
    return sd3.build(denoiser, num_steps=args.num_steps, eps=args.eps,
                     shift=args.shift, s_noise=args.s_noise,
                     forward_batch=args.forward_batch)


def build_tree(args, num_steps: int) -> DraftTree:
    if args.rule == "target":
        return DraftTree.chain(1)
    uniform = DraftTree.uniform(branching=args.branching, lookahead=args.lookahead)
    return create_verifier(args.rule).matched_tree(
        uniform, num_steps=num_steps, match=args.match,
        evaluate_leaves=getattr(args, "sampler", {}).get("evaluate_leaves", False)
    )


def build_sampler(setting, tree, args):
    if args.rule == "target":
        return BatchedSpeculativeSampler(
            target=setting.target, proposal=IdentityProposal(),
            schedule=setting.schedule, tree=tree, verifier=ResampleVerifier(),
            num_steps=setting.num_steps, **args.sampler,
        )
    return BatchedSpeculativeSampler(
        target=setting.target, proposal=DelayedDriftProposal(setting.target),
        schedule=setting.schedule, tree=tree, verifier=configured_verifier(
            args.rule, getattr(args, "verifier_options", None)),
        num_steps=setting.num_steps, check_contract=args.check_contract,
        **args.sampler,
    )




def initial_latents(args, setting, denoiser, first: int, n: int, generator):
    """Starting noise for images `first .. first + n - 1`.

    With a prompt set each image's noise comes from its **own** seed, so the
    pair (caption i, noise i) is reproducible from `--seed` alone -- whatever
    the process count or `--sample-batch` was. Every rule then starts from
    identical states, which is what makes the comparison paired rather than two
    marginals. The shared stream is re-seeded per batch so churn and
    accept/reject draws stay deterministic too.
    """
    device = args.device
    if not denoiser.per_sample_prompts:
        return torch.randn((n, *setting.state_shape), generator=generator,
                           device=device, dtype=torch.float32)
    latents = torch.stack([
        torch.randn(setting.state_shape, device=device, dtype=torch.float32,
                    generator=torch.Generator(device=device).manual_seed(args.seed + i))
        for i in range(first, first + n)
    ])
    generator.manual_seed(args.seed + 1_000_003 * first)
    return latents


def decode(denoiser, latents: torch.Tensor, decode_batch: int) -> torch.Tensor:
    """Latents -> uint8 pixels on the CPU, chunked: the VAE peaks above the
    transformer at high resolution."""
    return torch.cat([
        sd3.to_uint8(denoiser.decode_pixels(latents[i : i + decode_batch])).cpu()
        for i in range(0, latents.shape[0], decode_batch)
    ])


def split_velocity(args, denoiser, setting, tree, count: int) -> SplitVelocity:
    """``--parallel split``: divide each target call between ``args.devices``.

    The nodes carry indices into the current prompt batch; the workers need
    global prompt ids, so the prompt batch of the main process is recorded.
    """
    prompts = load_prompts(args.prompts, args.num_samples) if args.prompts else args.prompt
    spec = {"toy": args.toy, "network": args.network, "dtype": args.dtype,
            "prompt_cache": args.prompt_cache, "prompts": prompts,
            "negative_prompt": args.negative_prompt, "guidance_scale": args.guidance_scale,
            "resolution_px": args.toy_resolution if args.toy else args.resolution_px,
            "encode_batch": args.encode_batch}
    current = {"ids": [0]}
    set_batch = denoiser.set_prompt_batch

    def set_prompt_batch(ids):
        current["ids"] = [int(i) for i in ids]
        set_batch(ids)

    denoiser.set_prompt_batch = set_prompt_batch
    return SplitVelocity(
        denoiser.velocity, args.devices, sd3.build_velocity, (spec,), setting.state_shape,
        max_nodes_per_device=split_max_nodes(args, tree, count),
        meta_map=lambda chunk: [current["ids"][int(i)] for i in chunk])


def experiment_signature(args, setting, tree, denoiser):
    return run_signature(
        "sd3", args, setting, tree,
        extra={
            "network": file_identity(args.network),
            "prompts": file_identity(args.prompts),
            "per_sample_prompts": denoiser.per_sample_prompts,
            "endpoint_policy": "in_sampler",
            "nfe_accounting": "logical_calls_per_image_v2",
        },
    )


def generate_shard(args, setting, sampler, denoiser, start, count, out, rank):
    if count < 1:
        raise SystemExit("each process must receive at least one sample")
    shard = out / f"shard_{rank:03d}.pt"
    signature = experiment_signature(args, setting, sampler.tree, denoiser)
    if shard.exists() and not args.overwrite:
        validate_reusable_shard(
            shard, signature=signature, rank=rank, start=start, count=count
        )
        print(f"rank {rank}: reusing {shard.name}")
        return shard

    batch = args.sample_batch or count
    generator = torch.Generator(device=args.device).manual_seed(args.seed + rank)
    # All endpoints now run inside the sampler and its NFE counters.
    n_endpoints = 0
    chunks, metrics = [], {}
    t0, done, last_report = time.time(), 0, 0.0

    while done < count:
        n = min(batch, count - done)
        first = start + done
        denoiser.set_prompt_batch(range(first, first + n))
        y0 = initial_latents(args, setting, denoiser, first, n, generator)
        latents, result = sd3.sample_trajectory(
            setting, sampler, y0, rng=generator, generator=generator
        )
        chunks.append(decode(denoiser, latents, args.decode_batch))
        add_metrics(metrics, metric_totals(
            result, num_steps=setting.num_steps, deterministic_steps=n_endpoints
        ))
        done += n

        now = time.time()
        if now - last_report > REPORT_EVERY_S or done == count:
            rate = done / max(now - t0, 1e-9)
            with open(out / f"progress_rank{rank:03d}.json", "w") as f:
                json.dump({"rule": args.rule, "rank": rank, "done": done, "of": count,
                           "img_per_s": round(rate, 4),
                           "elapsed_s": round(now - t0, 1)}, f)
            if rank == 0:
                print(f"  rank 0: {done}/{count}  {rate:.2f} img/s  "
                      f"speedup {result.speedup:.2f}x  acc {result.acceptance_rate:.3f}",
                      flush=True)
            last_report = now

    summary = summarise_metrics(metrics)
    torch.save(
        {
            "samples": torch.cat(chunks),
            "rank": rank,
            "start": start,
            "count": count,
            "run_signature": signature,
            "metric_totals": metrics,
            "target_calls": metrics["target_calls"],
            "target_states_evaluated": metrics["target_states_evaluated"],
            **summary,
            "seconds": time.time() - t0,
        },
        str(shard) + ".tmp",
    )
    os.replace(str(shard) + ".tmp", shard)
    return shard


def merge_shards(args, setting, tree, denoiser, out, world=None):
    signature = experiment_signature(args, setting, tree, denoiser)
    shards, parts = load_shards(
        out, signature=signature, num_samples=args.num_samples, world=world
    )
    samples = torch.cat([part["samples"] for part in parts])
    totals, summary = merged_metrics(parts)

    meta = {
        "rule": args.rule,
        "network": "toy" if args.toy else args.network,
        "num_samples": int(samples.shape[0]),
        "image_shape": list(samples.shape[1:]),
        "latent_shape": list(setting.state_shape),
        "total_steps": setting.total_steps,
        "speculative_steps": setting.num_steps,
        "stochastic_steps": setting.num_steps - len(setting.deterministic_steps),
        "endpoint_policy": "in_sampler",
        "nfe_accounting": "logical_calls_per_image_v2",
        "deterministic_steps": list(setting.deterministic_steps),
        "eps": args.eps,
        "s_noise": args.s_noise,
        "shift": args.shift,
        "branching": args.branching if args.rule != "target" else 1,
        "lookahead": args.lookahead if args.rule != "target" else 1,
        "match": args.match if args.rule != "target" and create_verifier(args.rule).requires_chain else None,
        "chain_depth": tree.depth if args.rule != "target" and create_verifier(args.rule).requires_chain else None,
        "requires_chain": args.rule != "target" and create_verifier(args.rule).requires_chain,
        "proposal_budget": tree.budget,
        "verification_budget": tree.verification_budget(
            evaluate_leaves=args.sampler["evaluate_leaves"]),
        "sample_batch": args.sample_batch or args.num_samples,
        "forward_batch": args.forward_batch,
        "decode_batch": args.decode_batch,
        "seed": args.seed,
        "num_processes": len(parts),
        "prompt": None if args.prompts else args.prompt,
        "prompts_file": args.prompts,
        "prompt_seed_rule": ("image i = line i of prompts_file, noise seed = seed + i"
                             if args.prompts else None),
        "negative_prompt": args.negative_prompt,
        "guidance_scale": args.guidance_scale,
        "resolution_px": args.toy_resolution if args.toy else args.resolution_px,
        "dtype": args.dtype,
        **summary,
        "target_calls": totals["target_calls"],
        "target_states_evaluated": totals["target_states_evaluated"],
        "metric_totals": totals,
        "seconds": max(part["seconds"] for part in parts),
        "seconds_per_rank": [part["seconds"] for part in parts],
        "sampler": dict(args.sampler),
        "verifier_options": parse_verifier_options(args.verifier_options),
        "run_signature": signature,
    }

    torch.save(samples, out / "samples.pt.tmp")
    os.replace(out / "samples.pt.tmp", out / "samples.pt")
    for path in shards:
        path.unlink()
    with open(out / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    save_grid(samples, out / "grid.png")
    for path in out.glob("progress_rank*.json"):
        path.unlink()

    secs = meta["seconds_per_rank"]
    if len(secs) > 1 and min(secs) > 0.0 and max(secs) > 1.15 * min(secs):
        print(f"per-rank seconds: {secs}")
        print(f"  note: slowest rank took {max(secs) / min(secs):.2f}x the fastest; "
              "wall clock is the slowest rank.")
    return meta

def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    if args.print_sampler_config:
        print_sampler_template()
        return
    if args.print_config:
        print_config_template(PARAMS, script="sd3")
        return
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if args.device is None and not args.devices:
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    resolve_devices(args)
    rank, world = args.rank, args.world
    split_run = args.parallel == "split" and len(args.devices) > 1
    if split_run and not args.toy and not args.prompt_cache:
        # The split workers read the encoded captions from the cache that the
        # main process writes; they never load the text encoders.
        args.prompt_cache = str(Path(args.out) / "prompt-cache")

    out = Path(args.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    workers = start_image_workers(args, "specdiff.generate.sd3", argv)
    split = None
    try:
        denoiser = build_denoiser(args)
        setting = build_setting(args, denoiser)
        tree = build_tree(args, setting.num_steps)
        sampler = build_sampler(setting, tree, args)
        start, count = shard_bounds(args.num_samples, rank, world)
        if split_run:
            split = split_velocity(args, denoiser, setting, tree, count)
            denoiser.velocity = split

        if rank == 0:
            px = args.toy_resolution if args.toy else args.resolution_px
            print(f"{args.rule}: {args.num_samples} samples, "
                  f"{px}px from {setting.state_shape} latents, T={setting.total_steps} "
                  f"({setting.num_steps} sampler transitions, "
                  f"{len(setting.deterministic_steps)} deterministic), eps={args.eps}"
                  + (f", s_noise={args.s_noise}" if args.s_noise != 1.0 else ""))
            print(f"devices : {' '.join(args.devices)} (--parallel {args.parallel})")
            print(f"tree {tree}: proposal budget B={tree.budget}, "
                  f"verification budget |I|={tree.verification_budget()} nodes per round")
            eff = args.sample_batch or count
            latents = eff * tree.verification_budget()
            cfg = 2 if args.guidance_scale > 1.0 else 1
            print(f"memory  : {eff} trajectories x |I|={tree.verification_budget()} "
                  f"= {latents} latents per target call"
                  + (f", x{cfg} for CFG = {latents * cfg} network inputs" if cfg > 1 else "")
                  + (f", split into forwards of {args.forward_batch}"
                     if args.forward_batch > 0 else " (one forward)")
                  + (f", divided between {len(args.devices)} devices" if split else ""))
            print(f"prompts : "
                  + (f"{args.prompts} (first {args.num_samples}, noise seed i = "
                     f"{args.seed} + i)" if args.prompts
                     else f'"{args.prompt}" for all {args.num_samples} images'))
        print(f"worker {rank} on {args.device}: images {start}..{start + count - 1}",
              flush=True)

        generate_shard(args, setting, sampler, denoiser, start, count, out, rank)
    except BaseException:
        stop_workers(workers)
        raise
    finally:
        if split is not None:
            split.close()

    wait_for_workers(workers)
    if rank == 0:
        print(json.dumps(merge_shards(args, setting, tree, denoiser, out, world=world), indent=2))


if __name__ == "__main__":
    # Handled here rather than inside main(): asking what the options are is not
    # asking to run anything, so it must not require --out.
    if "--print-sampler-config" in sys.argv[1:]:
        print_sampler_template()
        raise SystemExit(0)
    if "--print-config" in sys.argv[1:]:
        print_config_template(PARAMS, script="sd3")
        raise SystemExit(0)
    main()
