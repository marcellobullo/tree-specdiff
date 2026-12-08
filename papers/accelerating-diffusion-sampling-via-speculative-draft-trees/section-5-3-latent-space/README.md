# Section 5.3: high-dimensional latent-space diffusion

| paper item | how to make it |
| --- | --- |
| Figure 5 (NFE speedup of SD3.5 against K, L = 2) | `run.sh`: `figure-5.pdf` |
| Table 1 (CLIP scores for L = 2) | `run.sh`: `clip.json` |

```bash
DEVICES="cuda:0 cuda:1" bash papers/accelerating-diffusion-sampling-via-speculative-draft-trees/section-5-3-latent-space/run.sh
```

- Model: `stabilityai/stable-diffusion-3.5-medium`, sampled with the
  marginal-preserving SDE on the linear path (`specdiff.models.sd3`), in the
  16 x 64 x 64 latent space of the VAE.
- Protocol (`config-sd3.json`): the first 100 captions of
  `data/coco30k_val2014.txt` (COCO 2014 validation, drawn without
  replacement), 512 x 512, T = 50, classifier-free guidance 7.0, timestep shift
  3.0, eps = 0.8, L = 2, K in {2, ..., 7}. RMC runs on the chain (1, B).
- CLIP score: `openai/clip-vit-large-patch14`, with the paired difference to
  the standard sampler (`--baseline`).
- The captions are encoded once into `results/dgrs/section-5-3-latent-space/prompt-cache`.
