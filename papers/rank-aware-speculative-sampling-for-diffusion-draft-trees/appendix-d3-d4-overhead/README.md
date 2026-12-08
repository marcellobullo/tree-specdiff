# Appendices D.3 and D.4: computational overhead of RASS

| paper item | how to make it |
| --- | --- |
| Table 2 (cost of the RASS subroutines on one CPU core) | no script in this repository |
| Table 3 (scalar verification time per node on one CPU core) | no script in this repository |
| Tables 4, 5 and 6 (time of each phase within complete generation, CIFAR-10 and PixelDiT-XL) | `run.sh`, then `table.py` |

```bash
DEVICES="cuda:0 cuda:1 cuda:2 cuda:3" PIXELDIT_CKPT=/path/pixeldit_xl_in256.pt \
  bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-d3-d4-overhead/run.sh
```

- `breakdown_edm.py` times every phase of a round (drafting, the target call,
  verification and its parts) with the timers of `specdiff.timing.phases`,
  for RASS with the precomputed weight table, RASS with an empty weight cache
  for each image, D-GRS and RMC on the same 50 images, with paired seeds and labels.
  Each target call is divided between the GPUs (`specdiff.parallel.SplitVelocity`).
- The PixelDiT-XL part is the `breakdown` stage of
  `../appendix-e4-wall-clock/benchmark_pixeldit_multi_gpu.py`.
- `table.py` reads both `breakdown.json` files and writes the values of the
  tables (`rass_overhead.csv`) and a stacked-bar view of them.

The paper ran on four RTX A6000 GPUs on one CPU socket, with each GPU process
pinned to six cores of that socket (`AFFINITY`). Precompute the rank weights
first ([Appendix D.1](../appendix-d1-rank-weights/README.md)).
