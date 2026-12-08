"""Use several devices in one sampling run.

There are two ways to use several devices, and the generation scripts offer
both through ``--devices ... --parallel {images,split,none}``:

* **Images across devices** (``--parallel images``). Each device generates a
  contiguous block of the images; :func:`shard_bounds` gives the block of each
  device. This makes more images in the same time. Each image does not become
  faster.
* **One target call across devices** (``--parallel split``).
  :class:`SplitVelocity` replaces a velocity function ``velocity(x, t, labels)``
  and divides the nodes of each call between the devices. This makes each image
  faster when one call has more nodes than one device can process at full speed,
  which is the case for a large draft tree.

How :class:`SplitVelocity` keeps the cost of a call low:

* one persistent worker *process* for each extra device, so that each device
  gets its kernel launches from its own CPU core (eager PyTorch at these sizes
  is launch-bound, and threads would wait on the GIL);
* input and output buffers that each worker allocates once on its own device
  and shares with the main process (CUDA IPC on a GPU, shared memory on the
  CPU). A call is: copy the chunk in, signal, compute, signal, copy the chunk
  out. There is no allocation and no pickling of tensors;
* the main process computes its own chunk on ``devices[0]`` while the workers
  compute theirs.

The workers build their own copy of the model with ``build(*build_args,
device=...)``. ``build`` must be a module-level function, because the workers
start with ``spawn``. The model modules supply one each, for example
:func:`specdiff.models.edm.build_velocity`.

The velocity is pointwise in the batch, so the outputs do not depend on the split,
except for batch-size-dependent kernel selection. :func:`check_split` measures
that difference.
"""

from __future__ import annotations

import os
import time
from typing import Callable, List, Optional, Sequence

import torch
import torch.multiprocessing as mp


def shard_bounds(num_samples: int, rank: int, world: int):
    """The contiguous block ``(start, count)`` of images for worker ``rank``.

    The blocks are contiguous and in rank order, so the concatenation of the
    blocks gives the global order: image ``i`` is entry ``i`` of the result. The
    first ``num_samples % world`` workers get one more image.
    """
    per_rank, remainder = divmod(num_samples, world)
    count = per_rank + (1 if rank < remainder else 0)
    start = rank * per_rank + min(rank, remainder)
    return start, count


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


# --------------------------------------------------------------------------- worker
def _worker(rank: int, device: str, build: Callable, build_args: tuple, max_nodes_per_device: int,
            state_shape: Sequence[int], label_dim: int, conn, cpus: Optional[List[int]]):
    """Own one device: build the model there, share buffers, then serve calls."""
    if cpus:
        try:
            os.sched_setaffinity(0, cpus)
        except OSError:
            pass
    torch.set_num_threads(1)
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    with torch.inference_mode():
        velocity = build(*build_args, device=device)
        x = torch.zeros((max_nodes_per_device, *state_shape), device=dev)
        t = torch.zeros((max_nodes_per_device,), device=dev)
        lab = torch.zeros((max_nodes_per_device, label_dim), device=dev) if label_dim else None
        out = torch.zeros((max_nodes_per_device, *state_shape), device=dev)
    if dev.type == "cpu":
        for buffer in (x, t, lab, out):
            if buffer is not None:
                buffer.share_memory_()
    conn.send((x, t, lab, out))      # IPC handles; valid while this process lives
    with torch.inference_mode():
        while True:
            msg = conn.recv()
            if msg is None:
                break
            n, has_labels, meta = msg
            start = time.perf_counter()
            cond = meta if meta is not None else (lab[:n] if has_labels else None)
            out[:n] = velocity(x[:n], t[:n], cond)
            _synchronize(dev)
            conn.send((n, time.perf_counter() - start))
    conn.close()


# ---------------------------------------------------------------------- dispatcher
class SplitVelocity:
    """A drop-in ``velocity(x, t, labels)`` that divides the nodes between devices.

    ``local_velocity`` is the velocity function on ``devices[0]``, in the main
    process. Each other device gets a worker process that builds its own model
    with ``build(*build_args, device=...)``.

    ``labels`` can be a tensor (one label per node, for example EDM's one-hot
    classes) or a Python sequence (for example SD3's indices into the current
    prompt batch). A sequence goes to the workers through ``meta_map``, which
    converts a chunk into what the worker needs (for example global prompt
    ids). The local chunk does not go through ``meta_map``.

    ``max_nodes_per_device`` is the largest number of nodes that one device receives in
    one call. A call with fewer than ``min_nodes_per_device`` nodes per device uses
    fewer devices. ``split = False`` sends every call to ``devices[0]``, which
    gives the one-device result with the same loaded models.
    """

    def __init__(self, local_velocity: Callable, devices: Sequence[str], build: Callable,
                 build_args: tuple, state_shape: Sequence[int], label_dim: int = 0,
                 max_nodes_per_device: int = 512, min_nodes_per_device: int = 1,
                 cpu_affinity: Optional[dict] = None,
                 meta_map: Optional[Callable] = None, sync_local: bool = True) -> None:
        if len(devices) < 1:
            raise ValueError("need at least one device")
        self.local = local_velocity
        self.devices = [torch.device(d) for d in devices]
        self.max_nodes_per_device = int(max_nodes_per_device)
        self.min_nodes = max(1, int(min_nodes_per_device))
        self.meta_map = meta_map or (lambda chunk: list(chunk))
        self.split = True
        # Wait for devices[0]'s own chunk before the gather. No effect in eager
        # mode (measured within noise); with compiled or CUDA-graph replays it
        # removes about 3 ms of stalls per round.
        self.sync_local = bool(sync_local)
        # Optional timing of the phases of each call (seconds), off by default.
        self.profile = False
        self.phase_log: List[dict] = []
        self.reset()
        ctx = mp.get_context("spawn")
        self.workers = []
        for rank, device in enumerate(devices[1:], start=1):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker, daemon=True, args=(
                rank, device, build, build_args, self.max_nodes_per_device, tuple(state_shape),
                int(label_dim), child, (cpu_affinity or {}).get(device)))
            proc.start()
            self.workers.append({"proc": proc, "conn": parent, "device": torch.device(device)})
        for w in self.workers:                      # wait until every copy is loaded
            w["x"], w["t"], w["lab"], w["out"] = w["conn"].recv()

    @property
    def num_devices(self) -> int:
        return len(self.devices)

    def reset(self) -> None:
        """Set the per-device counters of calls and nodes to zero."""
        self.calls = [0] * len(self.devices)
        self.nodes = [0] * len(self.devices)

    def synchronize(self) -> None:
        for d in self.devices:
            _synchronize(d)

    def plan(self, n: int) -> List[int]:
        """Nodes per device for a call on ``n`` nodes (``devices[0]`` first)."""
        if not self.split:
            return [n]
        k = max(1, min(self.num_devices, n // self.min_nodes))
        base, extra = divmod(n, k)
        return [base + (1 if i < extra else 0) for i in range(k)]

    def __call__(self, x: torch.Tensor, t: torch.Tensor, labels=None):
        n = int(x.shape[0])
        sizes = self.plan(n)
        if len(sizes) == 1:
            self.calls[0] += 1
            self.nodes[0] += n
            return self.local(x, t, labels)
        if max(sizes) > self.max_nodes_per_device:
            raise ValueError(f"{max(sizes)} nodes per device exceeds max_nodes_per_device="
                             f"{self.max_nodes_per_device}")
        clock = [time.perf_counter()]
        bounds = [0]
        for s in sizes:
            bounds.append(bounds[-1] + s)
        t = t.reshape(-1)
        active = self.workers[:len(sizes) - 1]
        meta = labels is not None and not torch.is_tensor(labels)
        if meta:
            labels = list(labels)
        # 1) Put each worker's chunk on its device. The sources are made
        # contiguous first: a strided copy between devices (for example a
        # broadcast label view) runs a kernel that reads the other GPU's memory
        # directly, which fails between GPUs without peer access. Contiguous
        # copies use cudaMemcpyPeer, which goes through the host when it must.
        for w, lo, hi in zip(active, bounds[1:-1], bounds[2:]):
            m = hi - lo
            w["x"][:m].copy_(x[lo:hi].contiguous(), non_blocking=True)
            w["t"][:m].copy_(t[lo:hi].to(w["t"].dtype).contiguous(), non_blocking=True)
            if labels is not None and not meta:
                w["lab"][:m].copy_(labels[lo:hi].to(w["lab"].dtype).contiguous(), non_blocking=True)
        # The copies are ordered on the stream of the source device; one
        # synchronization makes them visible to the workers.
        _synchronize(x.device)
        clock.append(time.perf_counter())
        # 2) Release the workers, then compute the local chunk at the same time.
        for w, lo, hi in zip(active, bounds[1:-1], bounds[2:]):
            w["conn"].send((hi - lo, labels is not None and not meta,
                            self.meta_map(labels[lo:hi]) if meta else None))
        clock.append(time.perf_counter())
        local = self.local(x[:sizes[0]], t[:sizes[0]],
                           None if labels is None else labels[:sizes[0]])
        if self.profile or self.sync_local:
            _synchronize(x.device)
        clock.append(time.perf_counter())
        # 3) Gather in the order of the nodes. torch.cat copies, so the shared output
        # buffers can be written again by the next call.
        parts = [local]
        worker_compute = []
        for w, lo, hi in zip(active, bounds[1:-1], bounds[2:]):
            reply = w["conn"].recv()
            worker_compute.append(reply[1] if isinstance(reply, tuple) else float("nan"))
            parts.append(w["out"][:hi - lo].to(x.device, non_blocking=True))
        clock.append(time.perf_counter())
        for i, s in enumerate(sizes):
            self.calls[i] += 1
            self.nodes[i] += s
        result = torch.cat(parts)
        if self.profile:
            _synchronize(x.device)
            clock.append(time.perf_counter())
            d = [b - a for a, b in zip(clock[:-1], clock[1:])]
            self.phase_log.append({"nodes": n, "devices": len(sizes), "stage": d[0], "signal": d[1],
                                   "local": d[2], "wait_workers": d[3], "gather": d[4],
                                   "total": clock[-1] - clock[0],
                                   "worker_compute_max": max(worker_compute) if worker_compute else 0.0,
                                   "worker_compute": list(worker_compute)})
        return result

    def close(self) -> None:
        """Stop the worker processes."""
        for w in self.workers:
            try:
                w["conn"].send(None)
            except (BrokenPipeError, OSError):
                pass
        for w in self.workers:
            w["proc"].join(timeout=30)
            if w["proc"].is_alive():
                w["proc"].terminate()
        self.workers = []

    def __enter__(self) -> "SplitVelocity":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def check_split(dispatch: SplitVelocity, x, t, labels=None, atol=1e-5) -> dict:
    """Compare the split output with the same chunks of nodes computed on ``devices[0]``.

    The correct reference is the *chunked* one-device output: a full-batch call
    can differ from chunked calls because cuDNN selects kernels by batch size
    (about 1e-4 relative), which is not a split error. On identical GPU models
    the split reproduces the chunked output to rounding.
    """
    dispatch.split = False
    full = dispatch(x, t, labels)
    dispatch.split = True
    sizes = dispatch.plan(int(x.shape[0]))
    got = dispatch(x, t, labels)
    bounds = [0]
    for s in sizes:
        bounds.append(bounds[-1] + s)
    t = t.reshape(-1)
    chunked = torch.cat([dispatch.local(x[a:b], t[a:b], None if labels is None else labels[a:b])
                         for a, b in zip(bounds[:-1], bounds[1:])])
    scale = float(full.abs().max())
    return {"nodes": int(x.shape[0]), "devices_used": len(sizes),
            "split_vs_chunked_max_abs": float((got - chunked).abs().max()),
            "split_vs_full_batch_max_abs": float((got - full).abs().max()),
            "chunked_vs_full_batch_max_abs": float((chunked - full).abs().max()),
            "output_scale": scale,
            "ok": bool(float((got - chunked).abs().max()) <= atol * max(1.0, scale))}
