# Appendix D.1: rank weights

| paper item | how to make it |
| --- | --- |
| Figure 7 (optimized rank weights for K = 4 and K = 8) | `figure7_rank_weights.py` |
| the table of precomputed weights that the wall-clock runs use | `precompute.py` |

```bash
python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-d1-rank-weights/figure7_rank_weights.py
```

Figure 7 draws `specdiff.verifiers.rass.rank_weights(delta, K)` for K = 4 and
K = 8 and δ = 0.05, 0.10, ..., 8 (CPU, a few seconds). It writes
`rank-weights-vs-delta.pdf`, `.png` and `.csv` to
`results/rass/appendix-d1-rank-weights/`.

RASS solves one small linear program (Algorithm 3) for each pair
(δ rounded to three digits, K) and caches the result. A timed run should not
solve them inside the timed region, so the wall-clock scripts (Appendices
D.4 and E.4) load a table of all of them first:

```bash
python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-d1-rank-weights/precompute.py \
    --ks 2 3 4 5 6 --out results/rank_weights.npz
```

`results/rank_weights.npz` is the default `--rank-weights` of those scripts.
In your own code: `specdiff.verifiers.rass.preload_rank_weights(path)`.
