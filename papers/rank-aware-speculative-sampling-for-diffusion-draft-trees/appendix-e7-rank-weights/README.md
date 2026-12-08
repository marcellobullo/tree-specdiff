# Appendix E.7: contribution of the optimized rank weights

| paper item | how to make it |
| --- | --- |
| Table 20 (RASS with optimized, top-rank and uniform weights, against D-GRS and RMC) | `run.sh`, then `summarize_ablation_rank.py` |

```bash
GPUS="0 1 2 3" bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e7-rank-weights/run.sh
python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e7-rank-weights/summarize_ablation_rank.py
python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e7-rank-weights/plot_ablation_rank.py
```

- CIFAR-10 and FFHQ: (K, L) in {(2, 3), (2, 5), (3, 4), (4, 4)}, eps in
  {0.1, 0.3, 0.6}, 100 images; RASS with the three weight policies, D-GRS on
  the same tree and RMC on the chain with the same budget.
- SD3.5-medium at 512 x 512: RASS with the three weight policies,
  (K, L) in {(2, 2), ..., (6, 2), (2, 3), (3, 3), (4, 3)}, 100 captions.
- Every method evaluates the leaves, as the wall-clock runs do. The gap δ of
  every verified node is logged with K and the outcome, so the methods can be
  compared where their weights differ.
- Outputs go to `results/ablation_rank`. Appendix E.6 and Appendix D.6.2 read
  these logs.

`summarize_ablation_rank.py` prints the mean speedups with 1.96 standard
errors and the paired differences of RASS with optimized weights against each
other method. `plot_ablation_rank.py` draws the paired gains and the optimized
weight of the top rank against δ.
