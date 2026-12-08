# Section 5.1: Gaussian-mixture target

| paper item | how to make it |
| --- | --- |
| Figure 3 (expected speedup over the (K, L) grid, RMC and D-GRS) | `run.sh`: `figure3_grid_speedup.pdf` |

```bash
WORKERS=8 bash papers/accelerating-diffusion-sampling-via-speculative-draft-trees/section-5-1-gaussian-mixture/run.sh
```

The script runs on the CPU.

- Target: a mixture of five isotropic Gaussians in R^d, d = 200, means uniform
  in [-2, 2]^d and standard deviations uniform in [0.10, 0.25], drawn once
  from a fixed seed (`--mixture-seed`, default 20260714). The velocity is exact.
- Protocol: T = 30 steps, eps = 1.0, K, L in {1, ..., 7}, 100 trajectories per
  (K, L). Each D-GRS tree is compared with the RMC chain of length B
  (`--match budget`). The standard sampler spends 30 target calls.
- `--lazy` simulates only the committed branch of each tree (same target calls,
  checked by `tests/test_gm_models.py`).

Outputs, under `results/dgrs/section-5-1-gaussian-mixture/`: `raw.csv` (one
row per trajectory), `summary.csv`, `figure3_grid_speedup.pdf`,
`figure3_grid_calls.pdf` and the speedup frontier `figure1_frontier.pdf`.

Note: these values are those of the paper text. Earlier documentation of the
sweep gave d = 512 and eps = 0.06 as its defaults, and the script defaults are
still these; the command above sets the paper values explicitly.
