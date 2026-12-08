"""FLUX.2 [klein] base 9B, 512^2: NFE and wall-clock grid, protocol of the PixelDiT job.

Same protocol as benchmark_pixeldit_multi_gpu.py (whose grid stage is reused): every
speculative method splits its verification nodes across all devices; the standard
sampler (one node per step) runs on devices[0]. One image per generation; image i uses
COCO caption i (as the SD3.5 runtime runs) and noise from seed + i. Prompt embeddings
are encoded once before timing (text encoding excluded, as for SD3.5). Timing covers
noise + sampling + VAE decode + uint8 CPU pixels; model loading is excluded.

Stages (each writes OUT/<stage>/..., resumable):

  check   adapter check: deterministic (eps = 0) standard sampler against
          diffusers Flux2KleinPipeline from the same noise and embeddings; churn sample
  probe   latency per call against nodes per call, one GPU and split (+ split numerical check)
  L2, L3  K in 2..6 at L = 2 / 3: standard, RMC (matched chain), D-GRS, RASS

    CUDA_VISIBLE_DEVICES=0,1,2,3 python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e4-wall-clock/benchmark_flux2_multi_gpu.py \\
        --devices cuda:0 cuda:1 cuda:2 cuda:3 --affinity cuda:0=0-5 ... --images 0:100 --out OUT
"""
import argparse, gc, json, os, random, statistics, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
from specdiff.models import flux2 as fm  # noqa: E402
import benchmark_pixeldit_multi_gpu as pix  # noqa: E402
from specdiff.timing import ForwardCounter, gpu_snapshot, memory_result, memory_start, save_report
from specdiff.timing import parse_method  # noqa: E402
from specdiff.parallel import SplitVelocity, check_split  # noqa: E402
from specdiff import BatchedSpeculativeSampler, DelayedDriftProposal, create_verifier  # noqa: E402
import specdiff.verifiers.rass as rass_mod  # noqa: E402

STAGES = ("check", "probe", "L2", "L3")


def load_prompts(path, n):
    lines = [x.strip() for x in Path(path).read_text().splitlines() if x.strip()]
    return lines[:n]


class Run:
    """Model, dispatcher and one-image trials (interface of pix.Run for pix.run_grid)."""

    def __init__(self, a):
        self.a = a
        self.dev = torch.device(a.devices[0])
        self.affinity = {k: pix.cpus(v) for k, v in (x.split("=", 1) for x in a.affinity)}
        if a.devices[0] in self.affinity:
            os.sched_setaffinity(0, self.affinity[a.devices[0]])
        first, stop = map(int, a.images.split(":"))
        self.prompts = load_prompts(a.prompts, stop)
        t0 = time.perf_counter()
        self.table = str(fm.encode_prompts(a.model_dir, self.prompts, a.prompt_cache, str(self.dev)))
        print(f"prompt table {self.table} ({time.perf_counter() - t0:.0f}s)", flush=True)
        self.den = fm.Flux2Denoiser(a.model_dir, self.table, self.dev, resolution=a.resolution,
                                    guidance_scale=a.guidance, nodes_per_forward=a.nodes_per_forward, load_vae=True)
        self.sigmas = fm.sigma_grid(a.model_dir, a.num_steps, a.resolution)
        self.setting = fm.build(self.den, self.sigmas, eps=a.eps)
        self.ids = [0]
        spec = dict(model_dir=a.model_dir, prompt_table=self.table, resolution=a.resolution,
                    guidance=a.guidance, nodes_per_forward=a.nodes_per_forward)
        self.dispatch = SplitVelocity(
            self.den.velocity, a.devices, fm.build_velocity, (spec,),
            self.setting.state_shape, label_dim=0, max_nodes_per_device=a.max_nodes_per_device, cpu_affinity=self.affinity,
            meta_map=lambda chunk: [self.ids[int(i)] for i in chunk])
        self.counter = ForwardCounter(self.dispatch)
        self.den.velocity = self.counter

    def set_prompt(self, pid):
        self.ids = [int(pid)]
        self.den.set_prompt_batch([int(pid)])

    def sampler(self, spec):
        rule, tree, leaves = parse_method(spec)
        prefetch = spec.split("@")[1] if "@" in spec else "nearest"
        s = BatchedSpeculativeSampler(self.setting.target, DelayedDriftProposal(self.setting.target),
                                      self.setting.schedule, tree, create_verifier(rule),
                                      num_steps=self.setting.num_steps, prefetch=prefetch,
                                      evaluate_leaves=leaves)
        meta = dict(rule=rule, prefetch=prefetch, evaluate_leaves=leaves, drafted_budget=tree.budget,
                    evaluated_budget=tree.verification_budget(evaluate_leaves=leaves),
                    tree_depth=tree.depth, num_gpus=len(self.a.devices))
        return s, meta

    def trial(self, sampler, image, seed, keep=False):
        dev = self.dev
        gc.collect()
        torch.cuda.synchronize(dev)
        mem0 = memory_start(dev)
        self.counter.reset()
        self.dispatch.reset()
        self.dispatch.split = sampler is not None
        start = time.perf_counter()
        self.set_prompt(image)
        gen = torch.Generator(device=dev).manual_seed(seed)
        init = torch.randn((1, *self.setting.state_shape), generator=gen, device=dev)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        x = (pix.standard_sample(self.setting, init, gen) if sampler is None
             else sampler.sample(init, rng=gen, record=False).samples)
        torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        img = self.den.decode_pixels(x)
        pixels = img.clamp(-1, 1).mul(127.5).add(127.5).round().to(torch.uint8).cpu()
        end = time.perf_counter()
        if not torch.isfinite(x).all().item():
            raise RuntimeError("non-finite sample")
        row = {"generation_seconds": end - start, "sampling_seconds": t1 - t0,
               "initialization_seconds": t0 - start, "decode_transfer_seconds": end - t1,
               "prompt_id": image, "target_calls": self.setting.target.num_calls,
               "target_states": self.setting.target.num_states,
               "physical_forwards": self.counter.calls, "velocity_nodes": self.counter.nodes,
               "gpu_calls": list(self.dispatch.calls), "gpu_nodes": list(self.dispatch.nodes),
               "pixel_sum": int(pixels.sum()), **memory_result(dev, mem0)}
        if keep:
            row["_pixels"] = pixels
        return row


def save_png(pixels, path):
    from PIL import Image
    Image.fromarray(pixels[0].permute(1, 2, 0).numpy()).save(path)


# --------------------------------------------------------------------------- check
def run_check(run, a, out):
    path = out / "check" / "check.json"
    if path.exists():
        print("skip check (exists)", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    from diffusers import FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline
    rep = {"config": vars(a), "sigmas": run.sigmas.tolist(), "images": []}
    det = fm.build(run.den, run.sigmas, eps=0.0)
    for image in range(a.check_images):
        seed = a.seed + image
        run.set_prompt(image)
        gen = torch.Generator(device=run.dev).manual_seed(seed)
        init = torch.randn((1, *det.state_shape), generator=gen, device=run.dev)
        run.dispatch.split = False
        ours = pix.standard_sample(det, init.clone(), gen)
        ours_px = run.den.decode_pixels(ours).clamp(-1, 1).add(1).div(2)
        pipe = Flux2KleinPipeline(
            scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(a.model_dir, subfolder="scheduler"),
            vae=run.den.vae, text_encoder=None, tokenizer=None, transformer=run.den.transformer)
        pipe.set_progress_bar_config(disable=True)
        ref = pipe(prompt_embeds=run.den.pos, negative_prompt_embeds=run.den.neg, height=a.resolution,
                   width=a.resolution, num_inference_steps=a.num_steps, guidance_scale=a.guidance,
                   latents=init.to(torch.bfloat16), output_type="pt").images.float().to(run.dev)
        mse = float(((ours_px - ref) ** 2).mean())
        psnr = 10 * np.log10(1.0 / max(mse, 1e-20))
        churn = run.trial(None, image, seed, keep=True)
        to8 = lambda p: p.mul(255).round().to(torch.uint8).cpu()  # noqa: E731
        save_png(to8(ours_px), out / "check" / f"ours_eps0_{image}.png")
        save_png(to8(ref), out / "check" / f"diffusers_{image}.png")
        save_png(churn.pop("_pixels"), out / "check" / f"ours_eps{a.eps}_{image}.png")
        rep["images"].append({"image": image, "prompt": run.prompts[image], "psnr_db": psnr,
                              "max_abs": float((ours_px - ref).abs().max()),
                              "standard_seconds": churn["generation_seconds"],
                              "standard_calls": churn["target_calls"]})
        print(f"check image {image}: PSNR ours(eps=0) vs diffusers {psnr:.1f} dB; "
              f"standard eps={a.eps} {churn['generation_seconds']:.2f}s", flush=True)
    save_report(path, rep)
    worst = min(r["psnr_db"] for r in rep["images"])
    if worst < a.check_min_psnr:            # adapter disagrees with diffusers: do not time it
        path.rename(path.with_suffix(".failed.json"))
        raise RuntimeError(f"adapter check failed: PSNR {worst:.1f} dB < {a.check_min_psnr} dB")


# --------------------------------------------------------------------------- probe
def run_probe(run, a, out):
    path = out / "probe" / "runtime.json"
    if path.exists():
        print("skip probe (exists)", flush=True)
        return
    rep = pix.new_report(a, "probe", {"probe": {}, "numerical_checks": []})
    path.parent.mkdir(parents=True, exist_ok=True)
    d, st = run.dispatch, run.setting
    run.set_prompt(0)
    gen = torch.Generator(device=run.dev).manual_seed(a.seed + 7)
    sig = st.sigmas.to(run.dev, torch.float32)
    inputs = {}
    for b in a.probe_batches:
        x = torch.randn((b, *st.state_shape), device=run.dev, generator=gen)
        t = sig[torch.arange(1, b + 1, device=run.dev) % (st.num_steps - 2) + 1]
        inputs[b] = (x, t, [0] * b)
        if b <= a.probe_one_gpu_max:
            rep["numerical_checks"].append(check_split(d, *inputs[b], atol=5e-2))
    save_report(path, rep)
    cells = [(b, s) for b in a.probe_batches for s in (False, True) if s or b <= a.probe_one_gpu_max]
    times = {c: [] for c in cells}
    order = random.Random(0)
    for _ in range(a.probe_blocks):
        order.shuffle(cells)
        for b, s in cells:
            d.split = s
            for _ in range(2):
                d(*inputs[b])
            samples = []
            for _ in range(a.probe_calls):
                d.synchronize()
                t0 = time.perf_counter()
                d(*inputs[b])
                d.synchronize()
                samples.append(time.perf_counter() - t0)
            times[(b, s)].append(1000 * statistics.median(samples))
    for b in a.probe_batches:
        one = statistics.median(times[(b, False)]) if (b, False) in times else None
        many = statistics.median(times[(b, True)])
        rep["probe"][str(b)] = {"one_gpu_ms": one, f"{len(a.devices)}_gpu_ms": many}
        print(f"probe nodes={b:3d}  1 GPU {'-' if one is None else f'{one:8.1f} ms'}  "
              f"{len(a.devices)} GPUs {many:8.1f} ms", flush=True)
    rep["final_gpu_snapshot"] = gpu_snapshot()
    save_report(path, rep)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices", nargs="+", required=True)
    p.add_argument("--affinity", nargs="*", default=[])
    p.add_argument("--stages", nargs="+", default=["check", "probe", "L2", "L3"], choices=STAGES)
    p.add_argument("--images", default="0:100")
    p.add_argument("--eps", type=float, default=0.8)
    p.add_argument("--num-steps", type=int, default=50)
    p.add_argument("--guidance", type=float, default=4.0)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--order-seed", type=int, default=0)
    p.add_argument("--max-nodes-per-device", type=int, default=288, help="most nodes per device in one call")
    p.add_argument("--nodes-per-forward", type=int, default=32, help="images per transformer forward (x2 CFG)")
    p.add_argument("--ks", type=int, nargs="+", default=None,
                   help="branching factors of the L2/L3 grids (default 2..6)")
    p.add_argument("--check-images", type=int, default=2)
    p.add_argument("--check-min-psnr", type=float, default=25.0)
    p.add_argument("--probe-batches", type=int, nargs="+",
                   default=[1, 2, 4, 7, 13, 15, 21, 31, 40, 43, 64, 85, 128, 156, 259])
    p.add_argument("--probe-one-gpu-max", type=int, default=64)
    p.add_argument("--probe-blocks", type=int, default=3)
    p.add_argument("--probe-calls", type=int, default=3)
    p.add_argument("--model-dir", default=fm.MODEL_DIR)
    p.add_argument("--prompts", default=str(ROOT / "data/coco30k_val2014.txt"))
    p.add_argument("--prompt-cache", default=str(ROOT / "results/flux2_runtime/prompt_cache"))
    p.add_argument("--rank-weights", default=str(ROOT / "results" / "rank_weights.npz"))
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.rank_weights and Path(a.rank_weights).exists():
        print(f"rank weights: {rass_mod.preload_rank_weights(a.rank_weights)} preloaded", flush=True)
    if a.ks:
        for stage, depth in (("L2", 2), ("L3", 3)):
            pix.GRID[stage] = [(k, depth) for k in a.ks]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        run = Run(a)
        try:
            for stage in a.stages:
                t0 = time.perf_counter()
                print(f"=== stage {stage} start {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
                if stage == "check":
                    run_check(run, a, out)
                elif stage == "probe":
                    run_probe(run, a, out)
                else:
                    pix.run_grid(run, a, out, stage)
                print(f"=== stage {stage} done {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
        finally:
            run.dispatch.close()


if __name__ == "__main__":
    main()
