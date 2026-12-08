# Section 5: pixel-space diffusion

| paper item | how to make it |
| --- | --- |
| Figure 4 (CIFAR-10 and FFHQ) | `run.sh`, which also draws the figure |
| Figure 5, left and middle (PixelDiT-XL) | the PixelDiT runs of [Appendix E.4](../appendix-e4-wall-clock/README.md), then `plot_pixeldit.py` |

## Figure 4

```bash
DEVICES="cuda:0 cuda:1" bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/section-5-pixel-space/run.sh
```

- Models: the EDM checkpoints of Karras et al. (2022) in `edm/` (run
  `specdiff-download-edm` for the code checkout). CIFAR-10 is class-conditional
  (uniform labels), FFHQ is unconditional.
- Protocol (in `config-cifar10.json` and `config-ffhq.json`): N = 100 steps,
  500 images per configuration, leaves evaluated (B = |V|), RMC on the chain
  with the same budget (`match: budget`), RASS with the inverse-CDF residual.
- Grid: eps in {0.1, 0.3, 0.6}, (K, L) in {(2, 3), (2, 5), (3, 4), (4, 4)}, that
  is B in {15, 63, 121, 341}.
- Output: `results/rass/section-5-pixel-space/<dataset>_n500_eps<eps>_budget/K<K>_L<L>/<rule>/`,
  with `samples.pt` and `meta.json` (target calls of each image). The figure is
  `results/rass/section-5-pixel-space/figure-4.pdf`.

## Figure 5 (PixelDiT-XL)

The target calls of Figure 5 come from the wall-clock runs of Appendix E.4,
because those runs record the target calls of every image as well. After them:

```bash
python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/section-5-pixel-space/plot_pixeldit.py --stage L2
python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/section-5-pixel-space/plot_pixeldit.py --stage L3
```

To count target calls only, without a timing protocol, the generation script
does the same sampling (100 images, eps 0.8, guidance 3.25 on t in (0.1, 1)):

```bash
python -m specdiff.generate.pixeldit --ckpt CKPT --pixeldit-repo PIXELDIT \
    --rule rass --branching 4 --lookahead 3 --num-samples 100 --eps 0.8 \
    --verifier-options '{"rass": {"residual_method": "inverse_cdf"}}' \
    --sampler-config '{"prefetch": "nearest", "evaluate_leaves": true}' --match budget \
    --devices cuda:0 cuda:1 cuda:2 cuda:3 --parallel split --out results/pixeldit/rass_K4_L3
```
