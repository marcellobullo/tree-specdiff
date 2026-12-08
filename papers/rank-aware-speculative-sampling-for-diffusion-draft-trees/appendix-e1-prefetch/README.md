# Appendix E.1: delayed-drift proposals and prefetching

This appendix describes how the samplers build the proposal and which target
evaluation they keep for the next round. It has no table or figure of its own;
the effect of the prefetch policy is measured in
[Appendix E.6](../appendix-e6-trajectory/README.md) (Table 19).

In the library:

- `specdiff.DelayedDriftProposal(target)`: the proposal that holds one cached
  target evaluation fixed while it drafts the tree.
- `prefetch=` of `SpeculativeSampler` and `BatchedSpeculativeSampler`, and the
  `sampler` section of a run config (`{"prefetch": ..., "evaluate_leaves": ...}`):
  - `"nearest"`: reuse the evaluated node nearest to the next root (the paper's
    default; with `evaluate_leaves` the committed leaf is the next root itself);
  - `"parent"`: reuse the parent of the next root;
  - `"none"`: evaluate the next root again.
