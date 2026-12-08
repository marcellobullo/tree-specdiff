"""PixelDiT-XL ImageNet-256: NFE, wall-clock and RASS overhead breakdown in one job.

Protocol of benchmark_sd3_multi_gpu.py: every speculative method splits its verification
nodes across all devices; the standard sampler (one node per step) runs on devices[0].
One image per generation, class label and noise from seed + image id. Timing covers noise + sampling + uint8 CPU pixels; model loading
is excluded. Each trial logs target calls, so the NFE grid comes from the same runs.

Stages, in order (each writes OUT/<stage>/..., and resumes from what it finds):

  probe      latency per call vs nodes per call, one GPU and split (+ split numerical check)
  breakdown  synchronised per-phase timing on a few images: target calls, drafting,
             projection (rank-1 statistics on the GPU), transfer/commit, and the
             scalar rule split into rank weights (cache hit / LP solve), ranking,
             acceptance test, residual correction (breakdown_phases.py). Methods: RASS
             (table preloaded), RASS (empty cache every image), D-GRS, RMC.
  L2, L3     K in 2..6 at L = 2 / 3: standard, RMC (matched chain), D-GRS, RASS
  block      block@parent at the same 10 budgets (optional, not in the default stages)

    CUDA_VISIBLE_DEVICES=0,1,2,3 python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e4-wall-clock/benchmark_pixeldit_multi_gpu.py \\
        --devices cuda:0 cuda:1 cuda:2 cuda:3 --affinity cuda:0=0-5 ... --images 0:100 --out OUT
"""
import argparse, gc, json, random, statistics, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
from specdiff.models import pixeldit as pm  # noqa: E402
from specdiff.timing import ForwardCounter, gpu_snapshot, memory_result, memory_start, save_report, summarize_trials
from specdiff.timing import parse_method  # noqa: E402
from specdiff.parallel import SplitVelocity, check_split  # noqa: E402
from specdiff.timing import phases as bp  # noqa: E402
from specdiff import BatchedSpeculativeSampler, DelayedDriftProposal, DraftTree, create_verifier  # noqa: E402
import specdiff.verifiers.rass as rass_mod  # noqa: E402

GRID = {"L2": [(k, 2) for k in range(2, 7)], "L3": [(k, 3) for k in range(2, 7)]}
STAGES = ("probe", "breakdown", "L2", "L3", "block")


def cpus(spec):
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def stage_methods(stage):
    if stage in GRID:
        methods = []
        for k, depth in GRID[stage]:
            b = DraftTree.uniform(k, depth).budget
            methods += [f"rmc:1:{b}:1", f"d-grs:{k}:{depth}:1", f"rass:{k}:{depth}:1"]
        return methods
    if stage == "block":
        return [f"block:1:{DraftTree.uniform(k, d).budget}:1@parent" for k, d in GRID["L2"] + GRID["L3"]]
    raise ValueError(stage)


def label_of(seed, image):
    return int(np.random.default_rng(seed + image).integers(1000))


def standard_sample(setting, initial, generator):
    setting.target.reset_stats()
    y = initial
    for step in range(setting.num_steps):
        y = setting.target([0], y, [step])
        sigma = setting.schedule(step)
        if sigma > 0:
            y = y + sigma * torch.randn(y.shape, device=y.device, dtype=y.dtype, generator=generator)
    return y


class Run:
    """Model, dispatcher and one-image trials."""

    def __init__(self, a):
        self.a = a
        self.dev = torch.device(a.devices[0])
        self.affinity = {k: cpus(v) for k, v in (x.split("=", 1) for x in a.affinity)}
        if a.devices[0] in self.affinity:
            import os
            os.sched_setaffinity(0, self.affinity[a.devices[0]])
        spec = dict(ckpt=a.ckpt, pixeldit_repo=a.pixeldit_repo, guidance=a.guidance,
                    interval=a.interval)
        self.den = pm.PixelDiTDenoiser(a.ckpt, self.dev, pixeldit_repo=a.pixeldit_repo,
                                       guidance_scale=a.guidance,
                                       interval=tuple(a.interval))
        self.setting = pm.build(self.den, num_steps=a.num_steps, eps=a.eps)
        self.labels = [0]
        self.dispatch = SplitVelocity(
            self.den.velocity, a.devices, pm.build_velocity, (spec,),
            self.setting.state_shape, label_dim=0, max_nodes_per_device=a.max_nodes_per_device, cpu_affinity=self.affinity,
            meta_map=lambda chunk: [self.labels[int(i)] for i in chunk])
        self.counter = ForwardCounter(self.dispatch)
        self.den.velocity = self.counter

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

    def trial(self, sampler, image, seed):
        dev = self.dev
        gc.collect()
        torch.cuda.synchronize(dev)
        mem0 = memory_start(dev)
        self.counter.reset()
        self.dispatch.reset()
        self.dispatch.split = sampler is not None
        start = time.perf_counter()
        label = label_of(self.a.seed, image)
        self.labels = [label]
        self.den.set_class_batch([label])
        gen = torch.Generator(device=dev).manual_seed(seed)
        init = torch.randn((1, *self.setting.state_shape), generator=gen, device=dev)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        x = (standard_sample(self.setting, init, gen) if sampler is None
             else sampler.sample(init, rng=gen, record=False).samples)
        torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        pixels = x.clamp(-1, 1).mul(127.5).add(127.5).round().to(torch.uint8).cpu()
        end = time.perf_counter()
        if not torch.isfinite(x).all().item():
            raise RuntimeError("non-finite sample")
        return {"generation_seconds": end - start, "sampling_seconds": t1 - t0,
                "initialization_seconds": t0 - start, "transfer_seconds": end - t1,
                "label": label, "target_calls": self.setting.target.num_calls,
                "target_states": self.setting.target.num_states,
                "physical_forwards": self.counter.calls, "velocity_nodes": self.counter.nodes,
                "gpu_calls": list(self.dispatch.calls), "gpu_nodes": list(self.dispatch.nodes),
                "pixel_sum": int(pixels.sum()), **memory_result(dev, mem0)}


def new_report(a, stage, extra=None):
    return {"schema": 1, "stage": stage, "config": vars(a), "torch": torch.__version__,
            "num_gpus": len(a.devices), "initial_gpu_snapshot": gpu_snapshot(),
            "timing_boundary": "initial noise + sampling + uint8 CPU pixels; model loading excluded",
            **(extra or {})}


def load_or_new(path, a, stage, extra=None):
    if path.exists():
        rep = json.loads(path.read_text())
        print(f"resume {path}: {len(rep.get('trials', []))} trials", flush=True)
        return rep
    path.parent.mkdir(parents=True, exist_ok=True)
    return new_report(a, stage, extra)


# --------------------------------------------------------------------------- probe
def run_probe(run, a, out):
    path = out / "probe" / "runtime.json"
    if path.exists():
        print("skip probe (exists)", flush=True)
        return
    rep = new_report(a, "probe", {"probe": {}, "numerical_checks": []})
    path.parent.mkdir(parents=True, exist_ok=True)
    d, st = run.dispatch, run.setting
    run.labels = [label_of(a.seed, 0)]
    run.den.set_class_batch(run.labels)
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
    cells = [(b, s) for b in a.probe_batches for s in (False, True)
             if s or b <= a.probe_one_gpu_max]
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


# ----------------------------------------------------------------------- breakdown
def run_breakdown(run, a, out):
    path = out / "breakdown" / "breakdown.json"
    rep = load_or_new(path, a, "breakdown", {"trials": []})
    images = list(range(a.breakdown_images))
    bp.run_breakdown(rep, lambda r: save_report(path, r), bp.breakdown_methods(a.breakdown_configs),
                     images, run.sampler, run.trial, run.setting.target, run.dev,
                     a.seed, a.seed + 10_000_000)
    rep["final_gpu_snapshot"] = gpu_snapshot()
    save_report(path, rep)


# ---------------------------------------------------------------------- full grid
def run_grid(run, a, out, stage):
    path = out / stage / "runtime.json"
    rep = load_or_new(path, a, stage, {"trials": [], "telemetry": [], "methods": {}})
    done = {(r["method"], r["image_id"]) for r in rep["trials"]}
    methods = {"standard": (None, {"num_gpus": 1, "evaluated_budget": 1, "drafted_budget": 1})}
    for spec in stage_methods(stage):
        rule = spec.split(":")[0].replace("-", "")
        name = f"{rule}_{spec.split('@')[0].split(':', 1)[1].replace(':', '_')}"
        if "@" in spec:
            name += "_" + spec.split("@")[1]
        methods[name] = run.sampler(spec)
    rep["methods"] = {n: m for n, (_, m) in methods.items()}
    for name, (s, _) in methods.items():             # warm-up, untimed (also after a resume)
        run.trial(s, 0, a.seed + 10_000_000)
    first, stop = map(int, a.images.split(":"))
    order = random.Random(a.order_seed)
    for image in range(first, stop):
        names = list(methods)
        order.shuffle(names)                       # same shuffle sequence on resume
        todo = [n for n in names if (n, image) not in done]
        if not todo:
            continue
        snap = {"image_id": image, "order": todo, "before": gpu_snapshot()}
        for name in todo:
            row = {"method": name, "image_id": image, "seed": a.seed + image}
            row.update(run.trial(methods[name][0], image, a.seed + image))
            row["status"] = "ok"
            rep["trials"].append(row)
            print(f"{stage} {name} image={image} {row['generation_seconds']:.3f}s "
                  f"calls={row['target_calls']}", flush=True)
        snap["after"] = gpu_snapshot()
        rep["telemetry"].append(snap)
        save_report(path, rep)
    rep["summary"] = summarize_trials([dict(r, prompt_id=r["image_id"], repeat=0) for r in rep["trials"]])
    rep["final_gpu_snapshot"] = gpu_snapshot()
    save_report(path, rep)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices", nargs="+", required=True)
    p.add_argument("--affinity", nargs="*", default=[])
    p.add_argument("--stages", nargs="+", default=["probe", "breakdown", "L2", "L3"], choices=STAGES)
    p.add_argument("--images", default="0:100")
    p.add_argument("--eps", type=float, default=0.8)
    p.add_argument("--num-steps", type=int, default=100)
    p.add_argument("--guidance", type=float, default=3.25)
    p.add_argument("--interval", type=float, nargs=2, default=[0.1, 1.0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--order-seed", type=int, default=0)
    p.add_argument("--max-nodes-per-device", type=int, default=160)
    p.add_argument("--probe-batches", type=int, nargs="+",
                   default=[1, 2, 4, 7, 13, 15, 21, 31, 40, 43, 64, 85, 128, 156, 259])
    p.add_argument("--probe-one-gpu-max", type=int, default=128)
    p.add_argument("--probe-blocks", type=int, default=3)
    p.add_argument("--probe-calls", type=int, default=5)
    p.add_argument("--breakdown-configs", nargs="+", default=["2:2", "3:2", "4:2", "2:3", "3:3"])
    p.add_argument("--breakdown-images", type=int, default=50)
    p.add_argument("--ckpt", required=True, help="PixelDiT-XL ImageNet-256 checkpoint")
    p.add_argument("--pixeldit-repo", default=None,
                   help="checkout of NVlabs/PixelDiT (default: $SPECDIFF_PIXELDIT_REPO)")
    p.add_argument("--rank-weights", default=str(ROOT / "results" / "rank_weights.npz"))
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.rank_weights and Path(a.rank_weights).exists():
        print(f"rank weights: {rass_mod.preload_rank_weights(a.rank_weights)} preloaded", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        run = Run(a)
        try:
            for stage in a.stages:
                t0 = time.perf_counter()
                print(f"=== stage {stage} start {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
                if stage == "probe":
                    run_probe(run, a, out)
                elif stage == "breakdown":
                    run_breakdown(run, a, out)
                else:
                    run_grid(run, a, out, stage)
                print(f"=== stage {stage} done {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
        finally:
            run.dispatch.close()


if __name__ == "__main__":
    main()
