"""FLUX.2 [klein] base 9B text-to-image behind specdiff, in latent space.

FLUX.2 is rectified flow in the SD3 convention: ``x_s = (1 - s) x + s e`` and the
transformer predicts ``v = e - x`` at ``timestep = s`` (the pipeline divides the
scheduler's ``1000 s`` by 1000), so ``specdiff.models.sd3.SD3ChurnTarget`` applies unchanged.
What differs from SD3.5, all reproduced from ``Flux2KleinPipeline`` (diffusers 0.40):

* States are the **patchified, batch-normalised** latents ``(128, H/16, W/16)``;
  the transformer sees them packed as ``(H/16 * W/16, 128)`` tokens with 4-D
  position ids ``(t=0, h, w, l=0)``, which a plain reshape reproduces.
* One text encoder (Qwen3-8B): hidden states of layers 9, 18, 27 stacked to
  ``(512, 3 * 4096)``, padded to 512 tokens; the negative prompt is ``""``.
* Classical CFG, ``uncond + g (cond - uncond)``, ``guidance=None`` (base model,
  not guidance-distilled). Here both halves go through one forward.
* The grid is the pipeline's: ``linspace(1, 1/N, N)`` through the scheduler with
  the empirical ``mu`` of the image sequence length; terminal 0 appended.
* Decode: undo the latent batch norm, unpatchify to ``(32, H/8, W/8)``, VAE.

Prompt embeddings are encoded once (``encode_prompts``) into a CPU table saved
on disk; the transformer processes never load the text encoder.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

from specdiff import TabulatedSchedule
from specdiff.models import sd3

# A local diffusers directory of FLUX.2 [klein] base 9B; set SPECDIFF_FLUX2_DIR
# or pass the directory explicitly.
MODEL_DIR = os.environ.get("SPECDIFF_FLUX2_DIR")
LAYERS = (9, 18, 27)
MAX_SEQ = 512


def sigma_grid(model_dir: str, num_steps: int, resolution: int) -> torch.Tensor:
    """``(N + 1,)`` sigmas 1 -> 0, exactly as Flux2KleinPipeline.__call__ builds them."""
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(model_dir, subfolder="scheduler")
    seq = (resolution // 16) ** 2
    sig = np.linspace(1.0, 1.0 / num_steps, num_steps)
    if getattr(sched.config, "use_flow_sigmas", False):
        sig = None
    sched.set_timesteps(num_steps, sigmas=sig, mu=compute_empirical_mu(seq, num_steps))
    out = sched.sigmas.to(torch.float64)
    if out.shape[0] != num_steps + 1 or float(out[-1]) != 0.0:
        raise RuntimeError(f"unexpected scheduler grid {out.shape} ending {float(out[-1])}")
    return out


# ----------------------------------------------------------------------- prompts
def cache_path(cache_dir: str, model_dir: str, prompts: Sequence[str]) -> Path:
    key = hashlib.sha256(json.dumps({"v": 1, "model": str(model_dir), "layers": LAYERS, "max_seq": MAX_SEQ,
                                     "prompts": list(prompts), "neg": ""}).encode()).hexdigest()[:24]
    return Path(cache_dir) / f"flux2-prompts-{key}.pt"


@torch.no_grad()
def encode_prompts(model_dir: str, prompts: Sequence[str], cache_dir: str, device: str) -> Path:
    """Encode ``prompts`` and ``""`` once with Qwen3-8B; write a CPU bf16 table."""
    path = cache_path(cache_dir, model_dir, prompts)
    if path.exists():
        return path
    from transformers import AutoTokenizer, Qwen3ForCausalLM
    from diffusers import Flux2KleinPipeline
    tok = AutoTokenizer.from_pretrained(model_dir, subfolder="tokenizer")
    enc = Qwen3ForCausalLM.from_pretrained(model_dir, subfolder="text_encoder",
                                           torch_dtype=torch.bfloat16).to(device).eval()
    f = Flux2KleinPipeline._get_qwen3_prompt_embeds
    pos = torch.cat([f(enc, tok, [p], dtype=torch.bfloat16, device=device, max_sequence_length=MAX_SEQ,
                       hidden_states_layers=LAYERS).cpu() for p in prompts])
    neg = f(enc, tok, [""], dtype=torch.bfloat16, device=device, max_sequence_length=MAX_SEQ,
            hidden_states_layers=LAYERS).cpu()
    del enc
    torch.cuda.empty_cache()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    torch.save({"pos": pos, "neg": neg, "prompts": list(prompts)}, tmp)
    os.replace(tmp, path)
    return path


# ---------------------------------------------------------------------- denoiser
class Flux2Denoiser:
    """Guided velocity in the SD3 convention over ``(128, h, w)`` latents."""

    def __init__(self, model_dir: str, prompt_table: str, device, *, resolution: int = 512,
                 guidance_scale: float = 4.0, nodes_per_forward: int = 32, load_vae: bool = False):
        from diffusers import Flux2Transformer2DModel
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        self.transformer = Flux2Transformer2DModel.from_pretrained(
            model_dir, subfolder="transformer", torch_dtype=self.dtype).to(self.device).eval()
        self.transformer.requires_grad_(False)
        table = torch.load(prompt_table, map_location="cpu", weights_only=False)
        self._pos_table = table["pos"]
        self.neg = table["neg"].to(self.device)
        self.h = self.w = resolution // 16
        self.state_shape = (128, self.h, self.w)
        self.guidance_scale = float(guidance_scale)
        self.nodes_per_forward = int(nodes_per_forward)       # nodes per forward (x2 with CFG); larger calls are chunked
        hh, ww = torch.meshgrid(torch.arange(self.h), torch.arange(self.w), indexing="ij")
        z = torch.zeros(self.h * self.w, dtype=torch.long)
        self.img_ids = torch.stack([z, hh.flatten(), ww.flatten(), z], -1).to(self.device)   # (hw, 4)
        L = self.neg.shape[1]
        zl = torch.zeros(L, dtype=torch.long)
        self.txt_ids = torch.stack([zl, zl, zl, torch.arange(L)], -1).to(self.device)        # (L, 4)
        self.pos: Optional[torch.Tensor] = None
        self.vae = None
        if load_vae:
            from diffusers import AutoencoderKLFlux2
            self.vae = AutoencoderKLFlux2.from_pretrained(model_dir, subfolder="vae",
                                                          torch_dtype=self.dtype).to(self.device).eval()

    def set_prompt_batch(self, prompt_ids: Sequence[int]) -> None:
        idx = torch.as_tensor(list(prompt_ids), dtype=torch.long)
        self.pos = self._pos_table[idx].to(self.device)

    @torch.no_grad()
    def velocity(self, x: torch.Tensor, sigma: torch.Tensor,
                 indices_in_batch: Optional[Sequence[int]] = None) -> torch.Tensor:
        if self.pos is None:
            raise RuntimeError("call set_prompt_batch() before velocity()")
        n = x.shape[0]
        sel = (torch.zeros(n, dtype=torch.long, device=self.device) if indices_in_batch is None
               else torch.as_tensor(list(indices_in_batch), dtype=torch.long, device=self.device))
        # pipeline: timestep = (1000 s).to(bf16) / 1000
        ts = (sigma.to(self.device, torch.float32) * 1000.0).to(self.dtype).expand(n) / 1000
        tokens = x.to(self.device, self.dtype).reshape(n, 128, self.h * self.w).permute(0, 2, 1)
        parts = []
        for a in range(0, n, self.nodes_per_forward):
            b = min(n, a + self.nodes_per_forward)
            n = b - a
            out = self.transformer(
                hidden_states=torch.cat([tokens[a:b], tokens[a:b]]),
                timestep=torch.cat([ts[a:b], ts[a:b]]),
                guidance=None,
                encoder_hidden_states=torch.cat([self.neg.expand(n, -1, -1), self.pos[sel[a:b]]]),
                txt_ids=self.txt_ids,              # shared by all nodes (the model keeps ids[0])
                img_ids=self.img_ids,
                return_dict=False)[0][:, : self.h * self.w].float()
            unc, cond = out.chunk(2)
            parts.append(unc + self.guidance_scale * (cond - unc))
        v = parts[0] if len(parts) == 1 else torch.cat(parts)
        v = v.permute(0, 2, 1).reshape(n, 128, self.h, self.w)
        return v.to(x.device, x.dtype)

    @torch.no_grad()
    def decode_pixels(self, latents: torch.Tensor) -> torch.Tensor:
        """``(B, 128, h, w)`` -> ``(B, 3, 16h, 16w)`` float32 in [-1, 1] (before postprocess)."""
        vae = self.vae
        lat = latents.to(self.device, self.dtype)
        mean = vae.bn.running_mean.view(1, -1, 1, 1).to(lat.device, lat.dtype)
        std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(lat.device, lat.dtype)
        lat = lat * std + mean
        B, C, H, W = lat.shape                                     # unpatchify (pipeline order)
        lat = lat.reshape(B, C // 4, 2, 2, H, W).permute(0, 1, 4, 2, 5, 3).reshape(B, C // 4, 2 * H, 2 * W)
        return vae.decode(lat, return_dict=False)[0].float()


def build_velocity(spec: dict, *, device: str):
    """Build the FLUX.2 velocity on ``device``, for the workers of ``SplitVelocity``.

    The nodes arrive with global prompt ids."""
    den = Flux2Denoiser(spec["model_dir"], spec["prompt_table"], device, resolution=spec["resolution"],
                        guidance_scale=spec["guidance"], nodes_per_forward=spec["nodes_per_forward"])
    state = {"ids": None, "pos": {}}

    def velocity(x, t, global_ids):
        ids = sorted(set(int(i) for i in global_ids))
        if ids != state["ids"]:
            den.set_prompt_batch(ids)
            state["ids"], state["pos"] = ids, {g: k for k, g in enumerate(ids)}
        return den.velocity(x, t, [state["pos"][int(g)] for g in global_ids])
    return velocity


def build(denoiser: Flux2Denoiser, sigmas: torch.Tensor, *, eps: float = 0.8) -> sd3.Setting:
    num_steps = sigmas.shape[0] - 1
    std = sd3.churn_std_grid(sigmas, eps)
    zero = tuple(int(n) for n in torch.nonzero(std == 0.0).flatten())
    target = sd3.SD3ChurnTarget(denoiser, sigmas, eps)
    return sd3.Setting(target=target, schedule=TabulatedSchedule(std.tolist()),
                       state_shape=denoiser.state_shape, num_steps=num_steps,
                       total_steps=num_steps, deterministic_steps=zero, sigmas=sigmas)
