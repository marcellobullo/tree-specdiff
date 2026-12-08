# Appendix E.5: qualitative assessment of exactness

| paper item | how to make it |
| --- | --- |
| Figure 17 (CIFAR-10, eps 0.3, K = 4, L = 4) | `plot.py --datasets cifar10` |
| Figure 18 (FFHQ, eps 0.3, K = 4, L = 4) | `plot.py --datasets ffhq` |
| Figure 19 (SD3.5-medium, eps 0.8, K = 6, L = 3) | `plot.py --datasets sd3` |

```bash
python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e5-qualitative/plot.py
```

The grids show the same images (same index, seed and label or caption) from
the standard target sampler, RMC, D-GRS and RASS. They read the samples of the
Section 5 runs: [`section-5-pixel-space/run.sh`](../section-5-pixel-space/README.md)
for CIFAR-10 and FFHQ and [`section-5-latent-space/run.sh`](../section-5-latent-space/README.md)
for SD3.5.

The rows are drawn uniformly at random with `numpy.random.default_rng(14)`,
never chosen by visual quality. Where a drawn index was swapped for another
one, the swap is in `REPLACE` in `plot.py`, so the figure stays reproducible.
For SD3.5, two captions with typing errors are skipped (`TYPO_PROMPTS`); this
looks at the caption text only, not at the images.
