# Rebuttal: SD3.5 at 1024 x 1024

Wall-clock and target-call speedup of D-GRS and RMC over the standard sampler
on SD3.5-medium at its native resolution, 1024 x 1024 (not in the paper PDF).

```bash
DEVICES="cuda:0 cuda:1 cuda:2 cuda:3 cuda:4 cuda:5 cuda:6 cuda:7" \
  bash papers/accelerating-diffusion-sampling-via-speculative-draft-trees/rebuttal-sd3-1024/run.sh
```

- Protocol: N = 50, guidance 7, shift 3, eps = 0.8, L = 2, K in {2, ..., 7},
  leaves evaluated, nearest prefetch, the RMC chain matched to the drafted
  budget K + K^2, 100 captions, paired seeds, shuffled method order.
- The script uses the wall-clock harness of the RASS paper
  (`../../rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e4-wall-clock/benchmark_sd3_multi_gpu.py`):
  one image at a time, each target call divided between the devices, and every
  method also on the first device alone.
- `table.py RUN_DIR` prints the Markdown table: seconds per image, wall-clock
  speedup with a prompt-bootstrap 95% interval, NFE and NFE speedup.
