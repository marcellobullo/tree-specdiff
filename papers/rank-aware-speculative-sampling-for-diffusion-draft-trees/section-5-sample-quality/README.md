# Section 5: sample quality

| paper item | how to make it |
| --- | --- |
| Table 1, FID (CIFAR-10, FFHQ) | `run.sh`, first part: `fid.json` of each dataset |
| Table 1, CLIP score (SD3.5) | `run.sh`, second part: `clip.json` |

```bash
DEVICES="cuda:0 cuda:1 cuda:2 cuda:3" FFHQ_DATA=/path/ffhq-images \
  bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/section-5-sample-quality/run.sh
```

- FID: 50,000 images per sampler (standard target sampler, RMC, D-GRS, RASS),
  (K, L) = (2, 3), eps = 0.3, N = 100, leaves evaluated, RASS with the
  inverse-CDF residual. `specdiff.metrics.fid` compares the Inception-v3
  features of the samples with 50,000 real images. CIFAR-10 is downloaded;
  for FFHQ, give the real 64 x 64 images with `FFHQ_DATA`.
- CLIP score: the first 100 captions of `data/coco30k_val2014.txt`, L = 2,
  K in {2, ..., 6}, eps = 0.8, N = 50, guidance 7, shift 3, with
  `openai/clip-vit-large-patch14`. `clip.json` holds the mean and the standard
  error for each sampler and the paired difference to the standard sampler.

The devices share the images (`--parallel images`). On SD3.5, image i uses the
noise of seed i, so the images do not depend on the number of devices. On EDM,
the class labels depend only on the image index, but each device has its own
noise stream: another number of devices gives other single images with the
same law.
