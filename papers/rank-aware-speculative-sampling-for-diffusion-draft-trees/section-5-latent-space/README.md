# Section 5: latent-space text-to-image

| paper item | how to make it |
| --- | --- |
| Figure 6 (SD3.5-medium) | `run.sh` (target calls), or the SD3.5 runs of [Appendix E.4](../appendix-e4-wall-clock/README.md) |
| Figure 5, right (FLUX.2) | the FLUX.2 runs of [Appendix E.4](../appendix-e4-wall-clock/README.md), then `plot_pixeldit.py` of [Section 5, pixel space](../section-5-pixel-space/README.md) |

## Figure 6

```bash
DEVICES="cuda:0 cuda:1 cuda:2 cuda:3" bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/section-5-latent-space/run.sh
```

- Model: `stabilityai/stable-diffusion-3.5-medium` (Hugging Face; accept its
  license first), 512 x 512 in a 16 x 64 x 64 latent space.
- Protocol (`config-sd3.json`): the first 100 captions of
  `data/coco30k_val2014.txt`, noise of image i from seed i, N = 50,
  classifier-free guidance 7.0, timestep shift 3.0, eps = 0.8, leaves
  evaluated (B = |V|), RMC on the chain with the same budget, RASS with the
  inverse-CDF residual.
- Grid: K in {2, ..., 6}, L in {2, 3}.
- The captions are encoded once into `results/rass/section-5-latent-space/prompt-cache`.
  The split workers read them from there and never load the text encoders.
- Figures: `figure-6-budget.pdf` (best speedup within the budget is the
  frontier of this plot) and `figure-6-branching.pdf` (speedup against K, one
  curve per L).

The paper took these target calls from the wall-clock runs of Appendix E.4,
which time one image at a time with the same protocol. `run.sh` counts the
target calls only. The random streams of the two scripts differ, so single
images differ, but the law of the target calls is the same.

## Figure 5, right (FLUX.2)

After the FLUX.2 runs of Appendix E.4:

```bash
python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/section-5-pixel-space/plot_pixeldit.py \
    --run results/rass/appendix-e4-wall-clock/flux2 --stage L2 \
    --out results/rass/section-5-latent-space/figure-5-flux2
```

`specdiff.generate.flux2` counts the target calls without the timing protocol,
in the same way as `run.sh` does for SD3.5.
