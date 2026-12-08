"""Per-phase overhead breakdown of the speculative samplers (experiment-only hooks).

The timers patch library methods only inside ``Phases.installed``; the library code
is unchanged and the wall-clock grids never run with them. GPU phases are timed
between ``torch.cuda.synchronize`` calls, so a breakdown trial is slower than an
untimed trial; only its split into phases is used.

Phases (seconds per image; ``@level_loop`` suffix = inside the level-by-level loop
that the sampler uses for rounds with sigma = 0 steps):

  target_calls             target.means (the model, split across the GPUs)
  projection               TorchBackend.rank1_stats: delta and the K projections (GPU)
  scalar_rule              verifier.tree_decision for every node (CPU), which contains
    rank_weights_hit         RASS weights from the table / cache
    rank_weights_solve       RASS weights solved by the LP (cache miss)
    rank_weights_trivial     closed form (delta > 12, delta < 1e-7 or K = 1), no LP
    ranking                  RASS rank selection
    residual                 residual (rejection) correction
    acceptance_test          scalar_rule minus the five above
  accept_other             accept_fast - projection - scalar_rule: host transfer, commit
  drafting_and_bookkeeping sampling - target_calls - accept_fast - accept_level_loop
"""
import math
import time
from collections import defaultdict
from contextlib import contextmanager

import torch

import specdiff.ops as ops_mod
import specdiff.verifiers.rass as rass_mod
from specdiff import BatchedSpeculativeSampler, DraftTree, create_verifier


class Phases:
    """Synchronised per-phase timers, installed only inside the breakdown stage."""

    def __init__(self, dev):
        self.dev = dev
        self.sec = defaultdict(float)
        self.cnt = defaultdict(int)
        self.path = None              # "fast" inside _accept_tree, "level" inside _accept

    def add(self, name, seconds):
        key = name if self.path in ("fast", None) else f"{name}@level_loop"
        self.sec[key] += seconds
        self.cnt[key] += 1

    def sync(self):
        torch.cuda.synchronize(self.dev)

    @contextmanager
    def installed(self, target):
        P, S, T = self, BatchedSpeculativeSampler, ops_mod.TorchBackend
        V = [rass_mod.RankSelectionCoupling, type(create_verifier("d-grs")), type(create_verifier("rmc"))]
        saved = [(S, "_accept_tree", S._accept_tree), (S, "_accept", S._accept),
                 (T, "rank1_stats", T.rank1_stats), (rass_mod, "rank_weights", rass_mod.rank_weights),
                 (rass_mod.RankSelectionCoupling, "_select", rass_mod.RankSelectionCoupling._select),
                 (rass_mod.RankSelectionCoupling, "_residual", rass_mod.RankSelectionCoupling._residual)]
        saved += [(v, "tree_decision", v.tree_decision) for v in V]
        orig_means = target.means

        def gpu_timed(name, fn, path=None):
            def wrapper(*args, **kw):
                P.sync()
                outer, P.path = P.path, (path or P.path)
                t = time.perf_counter()
                try:
                    r = fn(*args, **kw)
                    P.sync()
                finally:
                    dt = time.perf_counter() - t
                    P.path = outer
                if path:                       # an acceptance path: its own total
                    P.sec[name] += dt
                    P.cnt[name] += 1
                else:
                    P.add(name, dt)
                return r
            return wrapper

        def cpu_timed(name, fn):
            def wrapper(*args, **kw):
                t = time.perf_counter()
                r = fn(*args, **kw)
                P.add(name, time.perf_counter() - t)
                return r
            return wrapper

        orig_rw = rass_mod.rank_weights

        def rank_weights(delta, k, policy="optimized"):
            key = float(f"{delta:.3g}") if math.isfinite(delta) else delta
            if policy != "optimized" or (key, k) in rass_mod._WEIGHTS:
                name = "rank_weights_hit"
            elif key > 12 or key < 1e-7 or k == 1:   # closed-form fallback, no LP
                name = "rank_weights_trivial"
            else:
                name = "rank_weights_solve"
            t = time.perf_counter()
            r = orig_rw(delta, k, policy)
            P.add(name, time.perf_counter() - t)
            return r

        S._accept_tree = gpu_timed("accept_fast", S._accept_tree, "fast")
        S._accept = gpu_timed("accept_level_loop", S._accept, "level")
        T.rank1_stats = gpu_timed("projection", T.rank1_stats)
        rass_mod.rank_weights = rank_weights
        rass_mod.RankSelectionCoupling._select = cpu_timed("ranking", rass_mod.RankSelectionCoupling._select)
        rass_mod.RankSelectionCoupling._residual = cpu_timed("residual", rass_mod.RankSelectionCoupling._residual)
        for v in V:
            v.tree_decision = cpu_timed("scalar_rule", v.tree_decision)
        target.means = gpu_timed("target_calls", orig_means)
        try:
            yield self
        finally:
            for obj, name, fn in saved:
                setattr(obj, name, fn)
            del target.means

    def take(self):
        sec, cnt = dict(self.sec), dict(self.cnt)
        self.sec.clear()
        self.cnt.clear()
        return sec, cnt


def derive(sec, sampling_seconds):
    fast = sec.get("accept_fast", 0.0)
    sec["accept_other"] = fast - sec.get("projection", 0.0) - sec.get("scalar_rule", 0.0)
    sec["acceptance_test"] = sec.get("scalar_rule", 0.0) - sum(
        sec.get(n, 0.0) for n in ("rank_weights_hit", "rank_weights_solve", "rank_weights_trivial",
                                  "ranking", "residual"))
    sec["drafting_and_bookkeeping"] = (sampling_seconds - sec.get("target_calls", 0.0)
                                       - fast - sec.get("accept_level_loop", 0.0))
    return sec


def breakdown_methods(configs):
    """(name, spec, cold) for each 'K:L': RASS (table), RASS (empty table), D-GRS, RMC."""
    methods = []
    for cfg in configs:
        k, depth = map(int, cfg.split(":"))
        b = DraftTree.uniform(k, depth).budget
        methods += [(f"rass_{k}_{depth}", f"rass:{k}:{depth}:1", False),
                 (f"rass_{k}_{depth}_cold", f"rass:{k}:{depth}:1", True),
                 (f"dgrs_{k}_{depth}", f"d-grs:{k}:{depth}:1", False),
                 (f"rmc_1_{b}", f"rmc:1:{b}:1", False)]
    return methods


def run_breakdown(rep, save, methods, images, make_sampler, trial, target, dev, seed, warm_seed):
    """Fill rep["trials"] (resumable). ``trial(sampler, image, seed)`` returns a record with
    ``sampling_seconds``. A cold method starts every image with an empty weight cache, so
    its rank_weights_solve is the per-image LP cost without the precomputed table."""
    done = {(r["method"], r["image_id"]) for r in rep["trials"]}
    ph = Phases(dev)
    snapshot = dict(rass_mod._WEIGHTS)

    def restore():
        rass_mod._WEIGHTS.clear()
        rass_mod._WEIGHTS.update(snapshot)
    try:
        for name, spec, cold in methods:
            if all((name, i) in done for i in images):
                continue
            sampler, meta = make_sampler(spec)
            trial(sampler, images[0], warm_seed)                  # warm-up, untimed
            for image in images:
                if (name, image) in done:
                    continue
                if cold:
                    rass_mod._WEIGHTS.clear()
                with ph.installed(target):
                    record = trial(sampler, image, seed + image)
                restore()
                sec, cnt = ph.take()
                derive(sec, record["sampling_seconds"])
                rep["trials"].append({"method": name, "spec": spec, "cold_cache": cold, "image_id": image,
                                      **meta, **record, "phase_seconds": sec, "phase_counts": cnt})
                print(f"breakdown {name} image={image} {record['generation_seconds']:.2f}s "
                      f"calls={record['target_calls']} rule={sec.get('scalar_rule', 0) * 1e3:.1f}ms "
                      f"proj={sec.get('projection', 0) * 1e3:.1f}ms "
                      f"solve={sec.get('rank_weights_solve', 0) * 1e3:.1f}ms", flush=True)
                save(rep)
    finally:
        restore()
