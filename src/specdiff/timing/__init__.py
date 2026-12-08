"""Timing helpers for wall-clock measurements of speculative sampling.

GPU work is asynchronous, so every measured region starts and ends with
:func:`synchronize`. :class:`ForwardCounter` wraps a velocity function and
counts the physical network calls and nodes, which can differ from the logical
target calls of the sampler (a split call or a chunked forward is one logical
call). :func:`standard_sample` is the plain Euler-Maruyama baseline with no tree
or verifier overhead. :func:`summarize_trials` compares timed methods with that
baseline on the same images.

:mod:`specdiff.timing.phases` divides the time of a speculative round into its
phases (drafting, target call, verification).
"""

from __future__ import annotations

import json
import statistics
import subprocess
import time
from collections import defaultdict

import numpy as np
import torch

from specdiff import DraftTree, create_verifier


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def gpu_snapshot():
    try:
        result = subprocess.run([
            "nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu,"
            "power.draw,clocks.sm,temperature.gpu", "--format=csv",
        ], capture_output=True, text=True, timeout=5)
        return result.stdout.strip() if result.returncode == 0 else result.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as error:
        return str(error)


def memory_start(device):
    if device.type != "cuda":
        return 0
    torch.cuda.reset_peak_memory_stats(device)
    return torch.cuda.memory_allocated(device)


def memory_result(device, initial):
    if device.type != "cuda":
        return {}
    peak = torch.cuda.max_memory_allocated(device)
    return {"peak_allocated_bytes": peak, "incremental_peak_bytes": peak - initial,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}


class ForwardCounter:
    """One adapter velocity invocation performs one physical transformer call."""

    def __init__(self, velocity):
        self.velocity = velocity
        self.reset()

    def reset(self):
        self.calls = 0
        self.nodes = 0

    def __call__(self, states, times, indices=None):
        self.calls += 1
        self.nodes += len(states)
        return self.velocity(states, times, indices)


def time_call(fn, *args, repeats: int = 20, sync=None) -> float:
    """Median seconds of fn(*args), synchronised with `sync()`."""
    times = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        fn(*args)
        sync()
        times.append(time.perf_counter() - start)
    times.sort()
    return times[len(times) // 2]


def save_report(path, report):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def standard_sample(setting, initial, generator):
    """Direct Euler-Maruyama baseline: no speculative tree/verifier overhead."""
    setting.target.reset_stats()
    y = initial
    for step in range(setting.num_steps):
        y = setting.target([0], y, [step])
        sigma = setting.schedule(step)
        if sigma > 0:
            y = y + sigma * torch.randn(y.shape, device=y.device, dtype=y.dtype,
                                        generator=generator)
    return y


def summarize_trials(trials):
    grouped = defaultdict(list)
    for trial in trials:
        if trial["status"] == "ok":
            grouped[trial["method"]].append(trial)
    summary = {}
    baseline = {(r["prompt_id"], r["repeat"]): r for r in grouped["standard"]}
    for name, records in grouped.items():
        values = [r["generation_seconds"] for r in records]
        entry = {"n": len(values), "mean_seconds": statistics.mean(values),
                 "median_seconds": statistics.median(values),
                 "p95_seconds": float(np.quantile(values, .95)),
                 "mean_target_calls": statistics.mean(r["target_calls"] for r in records)}
        pairs = [(baseline[(r["prompt_id"], r["repeat"])], r) for r in records
                 if (r["prompt_id"], r["repeat"]) in baseline]
        if pairs:
            entry["paired_trials_vs_standard"] = len(pairs)
            entry["speedup_vs_standard"] = sum(a["generation_seconds"] for a, _ in pairs) / sum(
                b["generation_seconds"] for _, b in pairs)
            # Cluster repeated timing observations by prompt rather than treating
            # them as extra independent prompts. Tiny pilots remain descriptive.
            clusters = defaultdict(list)
            for a, b in pairs:
                clusters[b["prompt_id"]].append((a["generation_seconds"], b["generation_seconds"]))
            sums = np.array([np.sum(v, axis=0) for v in clusters.values()])
            if len(sums) >= 2:
                rng = np.random.default_rng(20261024)
                draws = rng.integers(len(sums), size=(2000, len(sums)))
                totals = sums[draws].sum(axis=1)
                entry["speedup_prompt_bootstrap_95ci"] = np.quantile(
                    totals[:, 0] / totals[:, 1], [.025, .975]).tolist()
        summary[name] = entry
    return summary


def parse_method(spec):
    spec = spec.split("@")[0]    # rule:...:leaves[@prefetch]
    rule, shape, leaves = spec.split(":")[0], spec.split(":")[1:-1], spec.split(":")[-1]
    if len(shape) == 1:            # rule:w1-w2-..:leaves
        tree = DraftTree.from_widths([int(w) for w in shape[0].split("-")])
    else:                          # rule:K:L:leaves
        k, depth = map(int, shape)
        tree = (DraftTree.chain(depth) if create_verifier(rule).requires_chain
                else DraftTree.uniform(k, depth))
    return rule, tree, bool(int(leaves))
