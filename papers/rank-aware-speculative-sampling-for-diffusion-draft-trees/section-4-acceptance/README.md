# Section 4: acceptance of RASS

| paper item | how to make it |
| --- | --- |
| Figure 3 (acceptance against the normalized gap δ, and on the weight simplex W₃) | `run.sh` |

```bash
bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/section-4-acceptance/run.sh
```

Figure 3 is analytic: it needs no diffusion model and runs on the CPU in
about two minutes. After the projection on the direction of the mean gap, the
proposal is N(0, 1) and the target is N(δ, 1).

- `gaussian_acceptance.py`: the per-node acceptance for K i.i.d. children:
  the list-coupling upper bound α_K^up(δ) (Proposition 3), D-GRS, and RASS for
  any rank weights ω, α_K(δ; ω) = ∫ min{N(s; δ, 1), p_ω(s)} ds.
- `figure3_acceptance.py` (top): K in {2, 4, 8}, δ = 0, 0.1, ..., 4, RASS with
  the optimized weights of Algorithm 3 (`specdiff.verifiers.rass.rank_weights`).
  Writes `acceptance-data.csv`.
- `figure3_simplex.py` (bottom): α_3(δ; ω) / α_3^up(δ) over W_3 at
  δ in {0.25, 0.5, 1, 2}, the D-GRS contour and the path of ω*(δ). Writes the
  `rank-simplex-*.csv` files.
- `pgfplots/`: the paper's drawing of the figure (`acceptance.tex`,
  `rank-simplex-plot.tex`) and a standalone document (`figure3.tex`) that
  `run.sh` compiles with `pdflatex`, if it is installed.

Outputs, under `results/rass/section-4-acceptance/`: the CSV files above,
`figure3.pdf`, and the matplotlib previews `figure3-acceptance.pdf` and
`figure3-simplex.pdf`.

In your own code: `specdiff.verifiers.rass.rank_weights(delta, K, policy)`
gives the rank weights (`"optimized"` is Algorithm 3, `"max"` the top rank,
`"uniform"` the weights of RMC), and
`specdiff.testing.check_exactness(verifier, delta=..., num_children=K)`
measures the acceptance of any rule at one gap by Monte Carlo.
