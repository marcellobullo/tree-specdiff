# Appendix E.4: wall-clock time and peak memory

| paper item | how to make it |
| --- | --- |
| Table 12 (CIFAR-10, four GPUs) | `run.sh` part `cifar10`, then `make_cifar_runtime_table.py` |
| Table 13 (FFHQ, four GPUs) | `run.sh` part `ffhq`, then `make_cifar_runtime_table.py --dataset ffhq` |
| Table 14 (SD3.5-medium, 512 x 512, eight GPUs) | `run.sh` part `sd3`, then `make_sd3_runtime_table.py` |
| Table 15 (PixelDiT-XL) | `run.sh` part `pixeldit` (`pixeldit/L2`, `pixeldit/L3`) |
| Table 16 (FLUX.2) | `run.sh` part `flux2` (`flux2/L2`) |
| Table 11 (highest wall-clock speedup of each method) | the best rows of Tables 12 to 16 |
| Table 17 (peak GPU memory per image) | the `peak_allocated_bytes` of each trial in the `runtime.json` files |
| Figure 16 (wall-clock speedup as target-call speedup over round cost) | `plot_speedup_decomposition.py` |

```bash
PARTS="cifar10 ffhq" DEVICES="cuda:0 cuda:1 cuda:2 cuda:3" \
  AFFINITY="cuda:0=0-5 cuda:1=6-11 cuda:2=12-17 cuda:3=18-23" \
  bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e4-wall-clock/run.sh
```

## Protocol

- One image at a time. The target call of a speculative method is divided
  between all devices (`specdiff.parallel.SplitVelocity`); every method also
  runs on the first device alone (`--single-gpu-methods`). The standard
  sampler runs on the first device in the same job.
- Paired seeds and labels or captions for all methods, a shuffled method order
  for each image, two warm-up images, 100 images.
- Timing: initial noise, sampling, decoding and the copy of the pixels to the
  CPU. Model loading and text encoding are excluded.
- RASS uses the rejection residual (the library default) and a precomputed
  table of rank weights ([Appendix D.1](../appendix-d1-rank-weights/README.md)).
- The paper used four RTX A6000 GPUs on one CPU socket for CIFAR-10, FFHQ,
  PixelDiT-XL and FLUX.2, each process pinned to six cores of that socket
  (`AFFINITY`), and eight GPUs for SD3.5-medium.

Each part writes one `runtime.json` (all trials, the probes and a summary) to
`results/rass/appendix-e4-wall-clock/<part>`. Because these runs record the
target calls of every image, they also give the target-call results of
Figure 5 (PixelDiT-XL, FLUX.2) and Figure 6 (SD3.5).

## Tables

```bash
P=papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e4-wall-clock
python $P/make_cifar_runtime_table.py results/rass/appendix-e4-wall-clock --out table12.tex
python $P/make_cifar_runtime_table.py results/rass/appendix-e4-wall-clock --dataset ffhq --out table13.tex
python $P/make_sd3_runtime_table.py results/rass/appendix-e4-wall-clock/sd3_512 --out table14.tex
python $P/summarize_rass_runtime.py      # CIFAR-10 and FFHQ, Markdown, with bootstrap intervals
python $P/summarize_sd3_rass.py          # SD3.5, Markdown
python $P/summarize_cifar_breakeven.py results/rass/appendix-e4-wall-clock   # budgets where the speedup crosses 1
python $P/plot_speedup_decomposition.py  # Figure 16
```

For PixelDiT-XL and FLUX.2, the summary of each stage is in
`pixeldit/<stage>/runtime.json` and `flux2/<stage>/runtime.json`;
`../section-5-pixel-space/plot_pixeldit.py --run <folder> --stage <stage>`
draws their target-call and wall-clock speedups.
