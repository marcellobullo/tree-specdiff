# Appendix E.3: results with internal-node evaluation

| paper item | how to make it |
| --- | --- |
| Figures 8 and 9 (Gaussian mixture, B = \|I\|) | `run.sh`, part `gm`: `gm/internal_eps<eps>/figure1_frontier.pdf` and `figure3_grid_speedup.pdf` |
| Figures 10 and 11 (Gaussian mixture, B = \|V\|) | `run.sh`, part `gm`: `gm/full_eps<eps>/...` |
| Figure 12 (CIFAR-10 and FFHQ, B = \|I\|) | `run.sh`, part `edm`: `figure-12.pdf` |
| Figure 13 (both budget definitions, CIFAR-10 and FFHQ) | the runs of part `edm` and of [Section 5](../section-5-pixel-space/README.md) |
| Figure 14 (SD3.5, B = \|I\|) | `run.sh`, part `sd3`: `figure-14-budget.pdf`, `figure-14-branching.pdf` |
| Figure 15 (SD3.5, both budget definitions) | the runs of part `sd3` and of [Section 5](../section-5-latent-space/README.md) |

```bash
DEVICES="cuda:0 cuda:1" WORKERS=8 bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e3-internal-nodes/run.sh
PARTS=gm WORKERS=8 bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e3-internal-nodes/run.sh   # CPU only
```

With internal-node evaluation, the sampler evaluates only the internal nodes of
the tree, |I| = |V| - K^L, and the leaves are not in the batch
(`"evaluate_leaves": false`). RMC then runs the chain with the same
internal-node budget (`"match": "verification"`). All other settings are
those of Section 5.

- Gaussian mixture: eps in {0.06, 0.1, 0.3, 0.6}, K in {1, ..., 7},
  L in {2, ..., 7}, 100 trajectories, with both budget definitions.
- CIFAR-10 and FFHQ: 500 images, eps in {0.1, 0.3, 0.6}, the four trees of
  Section 5.
- SD3.5-medium: 100 captions, eps = 0.8, K in {2, ..., 6}, L in {2, 3}.

Figures 13 and 15 put the curves of both budget definitions in one panel. The
library plot draws one root at a time; draw the two roots
(`results/rass/appendix-e3-internal-nodes/edm` and
`results/rass/section-5-pixel-space`) with `--x verification` and `--x nodes`.
