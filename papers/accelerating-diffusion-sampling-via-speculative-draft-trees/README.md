# Accelerating Diffusion Sampling via Speculative Draft Trees

Example scripts for the experiments of the D-GRS paper. Each folder holds the
run script, the settings and a README for one part of the paper. All code that
does the work is in the library (`src/specdiff`); these scripts only call it
with the settings of the paper.

| paper item | folder |
| --- | --- |
| Figure 3: expected speedup over the (K, L) grid, Gaussian mixture | [section-5-1-gaussian-mixture](section-5-1-gaussian-mixture/README.md) |
| Figure 4: NFE speedup against B, CIFAR-10 and FFHQ | [section-5-2-pixel-space](section-5-2-pixel-space/README.md) |
| FID check (50,000 images, K = 2, L = 3, eps = 0.3) | [section-5-2-pixel-space](section-5-2-pixel-space/README.md) |
| Figure 5: NFE speedup against K, SD3.5 | [section-5-3-latent-space](section-5-3-latent-space/README.md) |
| Table 1: CLIP scores, SD3.5 | [section-5-3-latent-space](section-5-3-latent-space/README.md) |

Analyses for the rebuttal (not in the paper PDF):

| analysis | folder |
| --- | --- |
| deterministic ODE against the SDE target, SD3.5 | [rebuttal-ode-vs-sde](rebuttal-ode-vs-sde/README.md) |
| SD3.5 at 1024 x 1024, wall clock | [rebuttal-sd3-1024](rebuttal-sd3-1024/README.md) |
| wall clock and break-even on one GPU | [rebuttal-wall-clock-break-even](rebuttal-wall-clock-break-even/README.md) |
| SD3.5 carry studies | [rebuttal-sd3-carry](rebuttal-sd3-carry/README.md) |

Run every script from the repository root. The scripts write to
`results/dgrs/<folder>`; set `OUT` to change this. Figures 1 and 2 are
diagrams.
