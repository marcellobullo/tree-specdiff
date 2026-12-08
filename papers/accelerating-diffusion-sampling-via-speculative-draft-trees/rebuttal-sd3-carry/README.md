# Rebuttal: SD3.5 carry studies

Controlled experiments on what the next round reuses (the "carry") on SD3.5
(not in the paper PDF).

- `sd3_ablation.py`: an experimental sampler (`ControlledSampler`) with keyed
  random streams for images, round starts, draft nodes and verification levels,
  and several carry policies. It is not the production sampler.
- `sd3_carry_pairing.py`: a paired comparison at K = 2, L = 3 on two GPUs of the
  two budget definitions (verification of the internal nodes against the full
  tree), with everything else fixed: captions, seeds, keyed streams,
  `sample_batch = 1` and the forward chunk. Each image runs both methods on the
  same GPU, so a difference cannot come from bf16 differences between devices.

```bash
python papers/accelerating-diffusion-sampling-via-speculative-draft-trees/rebuttal-sd3-carry/sd3_carry_pairing.py --help
```
