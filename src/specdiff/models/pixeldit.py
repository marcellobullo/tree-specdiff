"""PixelDiT (NVlabs, CVPR 2026) class-to-image behind specdiff, in pixel space.

PixelDiT is rectified flow with velocity prediction, like SD3.5, so the churn
target of ``specdiff.models.sd3`` applies unchanged. Only the conventions differ:

* PixelDiT time ``t`` runs from 0 (noise) to 1 (data), ``x_t = t x + (1 - t) e``
  and the network predicts ``v = x - e``. specdiff/SD3 use ``sigma = 1 - t`` and
  ``v = e - x``, so ``velocity(x, sigma) = -net(x, 1 - sigma, y)``.
* CFG as in ``c2i/src/diffusion.py``: ``[uncond, cond]`` in one forward, null
  class ``num_classes``, guidance applied only for ``lo < t < hi`` (interval).
* The grid is PixelDiT's: ``t = linspace(0, 1 - 1/N, N)`` then 1, with the
  time shift ``t / (t + (1 - t) shift)``; shift 1 at 256 px.
* bf16 autocast over fp32 EMA weights, as the reference sampler does.

States are images ``(3, H, W)`` in [-1, 1].
"""
from __future__ import annotations

import os
import sys
from typing import Optional, Sequence

import torch

from specdiff import TabulatedSchedule
from specdiff.models import sd3

# A checkout of https://github.com/NVlabs/PixelDiT; its ``pixdit_core`` package
# holds the network. Pass ``pixeldit_repo`` or set SPECDIFF_PIXELDIT_REPO.
PIXELDIT_REPO_ENV = "SPECDIFF_PIXELDIT_REPO"
XL_256 = dict(in_channels=3, patch_size=16, num_groups=16, hidden_size=1152, patch_depth=26,
              pixel_depth=4, num_classes=1000, pixel_hidden_size=16)


def sigma_grid(num_steps: int, shift: float = 1.0) -> torch.Tensor:
    """``(N + 1,)`` sigmas, 1 -> 0, matching FlowDPMSolverSampler.timesteps."""
    t = torch.linspace(0.0, 1.0 - 1.0 / num_steps, num_steps, dtype=torch.float64)
    t = torch.cat([t, torch.ones(1, dtype=torch.float64)])
    t = t / (t + (1.0 - t) * shift)
    return 1.0 - t


class PixelDiTDenoiser:
    """Guided velocity in the SD3 convention; one class label per image."""

    def __init__(self, ckpt: str, device, *, pixeldit_repo: Optional[str] = None,
                 config=XL_256, resolution: int = 256,
                 guidance_scale: float = 3.25, interval=(0.1, 1.0), autocast: bool = True,
                 nodes_per_forward: int = 96):
        repo = pixeldit_repo or os.environ.get(PIXELDIT_REPO_ENV)
        if not repo:
            raise ValueError(f"pass pixeldit_repo or set {PIXELDIT_REPO_ENV} to a PixelDiT checkout")
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from pixdit_core.pixeldit_c2i import PixDiT
        self.device = torch.device(device)
        self.net = PixDiT(**config)
        self.net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        self.net.to(self.device).eval().requires_grad_(False)
        self.num_classes = config["num_classes"]
        self.state_shape = (3, resolution, resolution)
        self.guidance_scale = float(guidance_scale)
        self.interval = tuple(interval)
        self.autocast = autocast
        self.labels: Optional[torch.Tensor] = None
        self.nodes_per_forward = int(nodes_per_forward)       # nodes per forward (x2 with CFG); larger calls are chunked

    def set_class_batch(self, labels: Sequence[int]) -> None:
        self.labels = torch.as_tensor(list(labels), dtype=torch.long, device=self.device)

    @torch.no_grad()
    def velocity(self, x: torch.Tensor, sigma: torch.Tensor,
                 indices_in_batch: Optional[Sequence[int]] = None) -> torch.Tensor:
        if self.labels is None:
            raise RuntimeError("call set_class_batch() before velocity()")
        n = x.shape[0]
        sel = (torch.zeros(n, dtype=torch.long, device=self.device) if indices_in_batch is None
               else torch.as_tensor(list(indices_in_batch), dtype=torch.long, device=self.device))
        y = self.labels[sel]
        t = (1.0 - sigma.to(self.device, torch.float32)).expand(n)
        g = torch.where((t > self.interval[0]) & (t < self.interval[1]),
                        torch.full_like(t, self.guidance_scale), torch.ones_like(t))
        xin = x.to(self.device, torch.float32)
        parts = []
        for a in range(0, n, self.nodes_per_forward):
            b = min(n, a + self.nodes_per_forward)
            xa, ta, ya = xin[a:b], t[a:b], y[a:b]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.autocast):
                out = self.net(torch.cat([xa, xa]), torch.cat([ta, ta]),
                               torch.cat([torch.full_like(ya, self.num_classes), ya])).float()
            unc, cond = out.chunk(2)
            parts.append(unc + g[a:b].view(-1, 1, 1, 1) * (cond - unc))
        v = parts[0] if len(parts) == 1 else torch.cat(parts)
        return (-v).to(x.device, x.dtype)


def build_velocity(spec: dict, *, device: str):
    """Build the PixelDiT velocity on ``device``, for the workers of ``SplitVelocity``.

    The nodes arrive with their class labels (the ``meta_map`` of the
    dispatcher), so no state for each image is shared."""
    den = PixelDiTDenoiser(spec["ckpt"], device, pixeldit_repo=spec.get("pixeldit_repo"),
                           guidance_scale=spec["guidance"],
                           interval=tuple(spec["interval"]))

    def velocity(x, t, labels):
        den.set_class_batch(labels)
        return den.velocity(x, t, range(len(labels)))
    return velocity


def build(denoiser: PixelDiTDenoiser, *, num_steps: int = 100, eps: float = 0.8,
          shift: float = 1.0, forward_batch: int = 0) -> sd3.Setting:
    sigmas = sigma_grid(num_steps, shift)
    std = sd3.churn_std_grid(sigmas, eps)
    zero = tuple(int(n) for n in torch.nonzero(std == 0.0).flatten())
    target = sd3.SD3ChurnTarget(denoiser, sigmas, eps, forward_batch=forward_batch)
    return sd3.Setting(target=target, schedule=TabulatedSchedule(std.tolist()),
                       state_shape=denoiser.state_shape, num_steps=num_steps,
                       total_steps=num_steps, deterministic_steps=zero, sigmas=sigmas)
