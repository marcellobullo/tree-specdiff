# Rank-Aware Speculative Sampling for Diffusion Draft Trees

Example scripts for the experiments of the RASS paper. Each folder holds the
run script, the settings and a README for one part of the paper. All code that
does the work is in the library (`src/specdiff`); these scripts only call it
with the settings of the paper.

| paper item | folder |
| --- | --- |
| Figure 1: Gaussian mixture, speedup and samples | [section-5-gaussian-mixture](section-5-gaussian-mixture/README.md) |
| Figure 3: acceptance of RASS and D-GRS | [section-4-acceptance](section-4-acceptance/README.md) |
| Figure 4: CIFAR-10 and FFHQ | [section-5-pixel-space](section-5-pixel-space/README.md) |
| Figure 5: PixelDiT-XL (left, middle), FLUX.2 (right) | [section-5-pixel-space](section-5-pixel-space/README.md), [section-5-latent-space](section-5-latent-space/README.md) |
| Figure 6: SD3.5-medium | [section-5-latent-space](section-5-latent-space/README.md) |
| Table 1: FID and CLIP score | [section-5-sample-quality](section-5-sample-quality/README.md) |
| Figure 7: optimized rank weights | [appendix-d1-rank-weights](appendix-d1-rank-weights/README.md) |
| Tables 2 and 3: cost of the RASS subroutines on one CPU core | [appendix-d3-d4-overhead](appendix-d3-d4-overhead/README.md) (no script) |
| Tables 4 to 6: overhead within complete generation | [appendix-d3-d4-overhead](appendix-d3-d4-overhead/README.md) |
| Tables 7 to 9: validation of the residual sampler | [appendix-d6-residual-sampler-validation](appendix-d6-residual-sampler-validation/README.md) |
| prefetch policies (Appendix E.1) | [appendix-e1-prefetch](appendix-e1-prefetch/README.md) |
| Table 10: block verification | [appendix-e2-block-verification](appendix-e2-block-verification/README.md) |
| Figures 8 to 15: internal-node evaluation | [appendix-e3-internal-nodes](appendix-e3-internal-nodes/README.md) |
| Figure 16, Tables 11 to 17: wall clock and peak memory | [appendix-e4-wall-clock](appendix-e4-wall-clock/README.md) |
| Figures 17 to 19: qualitative exactness | [appendix-e5-qualitative](appendix-e5-qualitative/README.md) |
| Tables 18 and 19: per-node acceptance and prefetch policy | [appendix-e6-trajectory](appendix-e6-trajectory/README.md) |
| Table 20: contribution of the optimized rank weights | [appendix-e7-rank-weights](appendix-e7-rank-weights/README.md) |

Run every script from the repository root. The scripts write to
`results/rass/<folder>` (the rank and cache ablations to
`results/ablation_rank` and `results/ablation_parent_cache`); set `OUT` to
change this. Figure 2 is a diagram.

Some runs read the output of others:

- Appendix E.4 gives the target calls of Figures 5 and 6 as well.
- Appendices D.4 and E.4 load the precomputed rank weights of Appendix D.1.
- Appendices D.6.2 and E.6 read the logs of the rank ablation (Appendix E.7).
- Appendix E.2 and Appendix E.5 read the runs of Section 5.
