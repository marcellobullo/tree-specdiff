# Appendix E.2: comparison with block verification

| paper item | how to make it |
| --- | --- |
| Table 10 (block verification under three prefetch policies; RMC and D-GRS under parent-only) | `run.sh`, then `table.py` |

```bash
DEVICES="cuda:0 cuda:1" bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e2-block-verification/run.sh
```

- Block verification is the rule `block` of the library
  (`specdiff.verifiers.block.BlockVerification`, Soen et al., 2026). It
  verifies a chain, so it runs on the chain with the same budget as the tree.
- Protocol: CIFAR-10 and FFHQ, N = 100, eps = 0.3, leaves evaluated, budgets
  B in {15, 63, 121, 341}. The paper used 500 images for block verification on
  CIFAR-10 and 100 images for all other entries (`N_IMAGES`).
- Prefetch policies: `nearest`, `none` and `parent` (Appendix E.1). The
  parent-only runs include RMC and D-GRS, so that all rules use the same
  drafter in that column.
- `table.py` prints the mean target-call speedup s = N / N_c of each column
  with its standard error, and writes `block_summary_n<N>.csv`. Its
  nearest-policy columns of RMC, D-GRS and RASS come from
  [Section 5](../section-5-pixel-space/README.md) (`--baseline-root`).
