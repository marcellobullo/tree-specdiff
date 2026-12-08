# Section 5.2: pixel-space diffusion

| paper item | how to make it |
| --- | --- |
| Figure 4 (NFE speedup against the proposal budget B, CIFAR-10 and FFHQ) | `run.sh` |
| FID check (50,000 images, K = 2, L = 3, eps = 0.3) | `FID=1 run.sh` |

```bash
DEVICES="cuda:0 cuda:1" bash papers/accelerating-diffusion-sampling-via-speculative-draft-trees/section-5-2-pixel-space/run.sh
FID=1 FFHQ_DATA=/path/ffhq-images DEVICES="cuda:0 cuda:1 cuda:2 cuda:3" \
  bash papers/accelerating-diffusion-sampling-via-speculative-draft-trees/section-5-2-pixel-space/run.sh
```

- Models: the pretrained EDM denoisers of Karras et al. (2022) in `edm/`, as
  velocity fields on the linear interpolant (`specdiff.models.edm`). CIFAR-10
  is conditioned on uniformly drawn labels; FFHQ is unconditional.
- Protocol (`config-cifar10.json`, `config-ffhq.json`): 100 images, 100 steps,
  eps in {0.1, 0.3, 0.6}, (K, L) in {(2, 3), (2, 5), (3, 4), (4, 4)}, that is
  B in {14, 62, 120, 340}. RMC runs on the chain (1, B) (`match: budget`).
  Only the internal nodes are evaluated.
- The devices share the images (`--parallel images`).
- FID: `specdiff.metrics.fid` against 50,000 real images. CIFAR-10 is
  downloaded; for FFHQ, give the real 64 x 64 images with `FFHQ_DATA`.

Outputs: `results/dgrs/section-5-2-pixel-space/<dataset>_n100_eps<eps>_budget/K<K>_L<L>/<rule>/`
(`samples.pt`, `meta.json`) and `figure-4.pdf`; with `FID=1`, `fid/<dataset>_n50000_eps0.3_budget/fid.json`.
