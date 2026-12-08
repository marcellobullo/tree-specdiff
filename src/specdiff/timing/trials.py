"""Time the generation of one image, the unit of the wall-clock tables.

Each trial synchronizes the device at the start and the end of every measured
phase. It records the generation time (conditioning, initial noise, sampling,
decoding and the copy of the pixels to the CPU; model loading is excluded), the
logical target calls of the sampler, the physical forwards counted by
:class:`specdiff.timing.ForwardCounter` and the peak memory. ``sampler=None``
times the standard sampler (:func:`specdiff.timing.standard_sample`).

``bench`` holds the options of the benchmark script; the trials read only
``bench.online_text`` (SD3.5: encode the caption inside the timed region).
"""

from __future__ import annotations

import gc
import time

import torch

from specdiff.models import edm, sd3
from specdiff.timing import memory_result, memory_start, standard_sample, synchronize


def edm_image_trial(args, bench, setting, denoiser, counter, sampler, image_id, seed):
    device = torch.device(args.device)
    gc.collect()
    synchronize(device)
    initial_memory = memory_start(device)
    counter.reset()
    start = time.perf_counter()
    labels = denoiser.benchmark_labels
    label = None if labels is None else labels[image_id:image_id + 1].to(device)
    setting.target.set_class_labels(label)
    generator = torch.Generator(device=device).manual_seed(seed)
    initial = torch.randn((1, *setting.state_shape), generator=generator,
                          device=device, dtype=torch.float32)
    synchronize(device)
    sampling_start = time.perf_counter()
    lo = setting.target.step_offset
    hi = lo + setting.num_steps
    y = edm.euler_steps(setting.target, initial, range(lo), generator)
    if sampler is None:
        y = standard_sample(setting, y, generator)
    else:
        y = sampler.sample(y, rng=generator, record=False).samples
    y = edm.euler_steps(setting.target, y, range(hi, setting.total_steps), generator)
    synchronize(device)
    sampling_end = time.perf_counter()
    pixels = edm.to_uint8(y).cpu()
    synchronize(device)
    end = time.perf_counter()
    if not torch.isfinite(y).all().item():
        raise RuntimeError("non-finite generated pixels")
    endpoints = lo + setting.total_steps - hi
    return {"generation_seconds": end - start,
            "sampling_seconds": sampling_end - sampling_start,
            "conditioning_and_initialization_seconds": sampling_start - start,
            "decode_and_transfer_seconds": end - sampling_end,
            "target_calls": setting.target.num_calls + endpoints,
            "target_states": setting.target.num_states + endpoints,
            "physical_forwards": counter.calls,
            "transformer_nodes": counter.nodes,
            "class_label": None if label is None else int(label[0]),
            "pixel_sum": int(pixels.sum()), **memory_result(device, initial_memory)}


def sd3_image_trial(args, bench, setting, denoiser, counter, sampler, prompt_id, seed):
    device = torch.device(args.device)
    gc.collect()
    synchronize(device)
    initial_memory = memory_start(device)
    counter.reset()
    start = time.perf_counter()
    if bench.online_text:
        tables = denoiser._encode(denoiser.pipe, [denoiser.prompts[prompt_id]],
                                 args.negative_prompt, 1)
        pos, pool, negative, negative_pool = tables
        denoiser._pos_table[prompt_id:prompt_id + 1].copy_(pos)
        denoiser._pool_table[prompt_id:prompt_id + 1].copy_(pool)
        if negative is not None:
            denoiser.neg = negative.to(device)
            denoiser.neg_pool = negative_pool.to(device)
    denoiser.set_prompt_batch([prompt_id])
    generator = torch.Generator(device=device).manual_seed(seed)
    initial = torch.randn((1, *setting.state_shape), generator=generator,
                          device=device, dtype=torch.float32)
    synchronize(device)
    sampling_start = time.perf_counter()
    if sampler is None:
        latents = standard_sample(setting, initial, generator)
    else:
        latents = sampler.sample(initial, rng=generator, record=False).samples
    synchronize(device)
    sampling_end = time.perf_counter()
    pixels = sd3.to_uint8(denoiser.decode_pixels(latents)).cpu()
    synchronize(device)
    end = time.perf_counter()
    if not torch.isfinite(latents).all().item():
        raise RuntimeError("non-finite generated latents")
    return {"generation_seconds": end - start,
            "sampling_seconds": sampling_end - sampling_start,
            "conditioning_and_initialization_seconds": sampling_start - start,
            "decode_and_transfer_seconds": end - sampling_end,
            "target_calls": setting.target.num_calls,
            "target_states": setting.target.num_states,
            "physical_forwards": counter.calls,
            "transformer_nodes": counter.nodes,
            "pixel_sum": int(pixels.sum()), **memory_result(device, initial_memory)}
