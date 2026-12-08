# Rebuttal: deterministic ODE against the SDE target on SD3.5

The deterministic Euler ODE (eps = 0) against the eps = 0.8 Euler-Maruyama
target that D-GRS samples exactly, at matched NFE, with CLIP scores (not in the
paper PDF).

```bash
GPUS=0,1 bash papers/accelerating-diffusion-sampling-via-speculative-draft-trees/rebuttal-ode-vs-sde/run.sh
PHASES=1 GPUS=0,1 bash .../run.sh        # only the first table
```

The phases run in priority order, and each phase is scored when it ends:

1. ODE at T = 42, 44 and 50, and the SDE target (eps 0.8) at T = 50;
2. the SDE target at T = 42 and 44 (the same NFE without speculation);
3. quality against NFE: ODE and SDE at T in {10, 20, 28, 35};
4. churn: the target and D-GRS (K = 6, L = 2) at eps in {0.25, 0.5}, T = 50;
5. the methods of phase 1 again on the first 1000 captions.

Every method uses caption i and noise seed i, so all cells pair image by image,
also with the D-GRS cell of [Section 5.3](../section-5-3-latent-space/README.md)
(`DGRS_CELLS`). `table.py clip_report.json` prints the table: churn, T, NFE,
CLIP score and the paired difference to the baseline.
