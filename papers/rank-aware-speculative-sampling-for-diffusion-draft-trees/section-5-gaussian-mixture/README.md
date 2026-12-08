# Section 5: Gaussian-mixture target

| paper item | how to make it |
| --- | --- |
| Figure 1, left (speedup against the parallel budget) | `run.sh`, first part |
| Figure 1, right (samples on the target-density contours) | `run.sh`, second part (`plot_samples.py`) |

```bash
WORKERS=8 bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/section-5-gaussian-mixture/run.sh
```

The script runs on the CPU. `--n-workers` divides the trajectories between
processes; the results do not depend on the number of workers.

- Target: an equally weighted mixture of five isotropic Gaussians in R^512, means
  uniform in [-2, 2]^512, standard deviations uniform in [0.1, 0.25], drawn once
  from `--mixture-seed` (default 20260714).
- Protocol: N = 30 steps, eps = 0.3, K, L in {2, ..., 7}, 100 trajectories per
  configuration, leaves evaluated (B = |V|), RMC on the chain with the same
  budget, RASS with the inverse-CDF residual.
- `--lazy` simulates only the committed branch of each tree. It counts the same
  target calls as the full tree (`tests/test_gm_models.py` checks this), and
  it makes the trees with K^L in the hundreds of thousands feasible.

Outputs, under `results/rass/section-5-gaussian-mixture/`:

- `sweep/raw.csv` (one row per trajectory), `sweep/summary.csv` and the figures
  `sweep/figure1_frontier.pdf` (left panel) and `sweep/figure3_grid_speedup.pdf`.
- `samples/samples/K4_L4/<rule>/samples.npz` (terminal samples) and
  `samples/figures/exactness.pdf`. The figure shows the samples of every rule
  on the contours of the target density (panels a to c), their difference to
  the target in standard errors (d) and an energy-distance test for every cell
  (e). `exactness.py` holds the reference sampling and the test statistics.

The ε values of Appendix E.3 use the same command with another `--eps` (see
[Appendix E.3](../appendix-e3-internal-nodes/README.md)).
