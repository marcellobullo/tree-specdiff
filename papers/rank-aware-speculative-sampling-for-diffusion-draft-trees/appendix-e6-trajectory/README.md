# Appendix E.6: from per-node acceptance to trajectory-level speedup

| paper item | how to make it |
| --- | --- |
| Table 18 (per-node acceptance by normalized gap δ, nearest-node prefetch) | `run.sh` and Appendix E.7, then `table18_gap_acceptance.py` |
| Table 19 (effect of the prefetch policy on proposal quality, accepted depth and target calls) | `run.sh`, then `analyze_cache_ablation.py` |

```bash
GPUS="0 1 2 3" bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e6-trajectory/run.sh
```

Run [Appendix E.7](../appendix-e7-rank-weights/README.md) first: its node logs
give the nearest-node columns (`import_rank_logs.py`).

- Settings: CIFAR-10 with (K, L) = (2, 5), eps 0.3, and SD3.5-medium at
  512 x 512 with (K, L) = (6, 2), eps 0.8; 100 inputs each.
- Methods: RASS, D-GRS and RMC under the `nearest` and `parent` prefetch
  policies ([Appendix E.1](../appendix-e1-prefetch/README.md)). The images,
  labels, captions, noise and seeds are those of the rank ablation, so the
  methods are paired.
- `cache_ablation_common.py` logs every verified node (image, step, level, K,
  δ, outcome) on both acceptance paths of the batched sampler.
- `analyze_cache_ablation.py` reads `results/ablation_parent_cache` and prints
  the paired differences in target calls, the speedup gains with bootstrap
  intervals, the accepted depth per round and δ at the next root.
- `table18_gap_acceptance.py` prints, for CIFAR-10, FFHQ and SD3.5, the share
  of the verified nodes of RASS in each range of δ and the acceptance rate of
  each method there. CIFAR-10 and FFHQ ((K, L) = (2, 5)) come from the
  rank-ablation logs of Appendix E.7 (`results/ablation_rank`); SD3.5
  ((K, L) = (6, 2)) from the nearest-node logs of this appendix. It leaves out
  the nodes without a finite δ (the zero-variance steps of SD3.5).

`run.sh` first writes `jobs.txt` (one job per line); one worker per GPU in
`GPUS` then takes the next free job. `DRY=1` writes `jobs.txt` only.
