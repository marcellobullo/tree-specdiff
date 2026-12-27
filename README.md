# Speculative Diffusion Sampling over Draft Trees
[![Google Scholar](https://img.shields.io/badge/Marcello_Bullo-4285F4?style=flat&logo=googlescholar&logoColor=white)](https://scholar.google.com/citations?user=k0a9iN8AAAAJ&hl=it&oi=sra)
[![Google Scholar](https://img.shields.io/badge/Yanxiao_Liu-4285F4?style=flat&logo=googlescholar&logoColor=white)](https://scholar.google.com/citations?user=M6u1tgUAAAAJ&hl=it&oi=sra)
[![Google Scholar](https://img.shields.io/badge/Öykü_Sıla_Güner-4285F4?style=flat&logo=googlescholar&logoColor=white)](https://scholar.google.com/citations?user=TJywazYAAAAJ&hl=it&oi=sra)
[![Google Scholar](https://img.shields.io/badge/Arpan_Mukherjee-4285F4?style=flat&logo=googlescholar&logoColor=white)](https://scholar.google.com/citations?user=jAS9pzQAAAAJ&hl=it&oi=sra)
[![Google Scholar](https://img.shields.io/badge/Deniz_Gündüz-4285F4?style=flat&logo=googlescholar&logoColor=white)](https://scholar.google.com/citations?user=MbmKROkAAAAJ&hl=it&oi=ao)

- 📄**Accelerating Diffusion Sampling via Speculative Draft Trees**
[![arXiv](https://img.shields.io/badge/arXiv-2609.17691-B31B1B?style=flat&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2609.17691)

- 📄**Rank-Aware Speculative Sampling for Diffusion Draft Trees**
[![arXiv](https://img.shields.io/badge/arXiv-2610.02251-B31B1B?style=flat&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2610.02251)

<p align="center">
  <img src="assets/tree-specdiff-banner.png" alt="One speculative round: drafting, one batched target call, verification" width="100%">
</p>



This repository holds the code of two papers:

- *Accelerating Diffusion Sampling via Speculative Draft Trees* (D-GRS) —
  [experiments](papers/accelerating-diffusion-sampling-via-speculative-draft-trees/README.md)
- *Rank-Aware Speculative Sampling for Diffusion Draft Trees* (RASS) —
  [experiments](papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/README.md)

A round drafts a tree of candidate states with a cheap proposal, evaluates the
expensive target network on the tree in one batched call, and commits the
longest prefix that a verification rule accepts. The rules are exact: the
committed states follow the law of the standard (target) sampler. The sampler
does not depend on the rule or on the model; applications supply both.

```python
from specdiff import DelayedDriftProposal, DraftTree, SpeculativeSampler, create_verifier

sampler = SpeculativeSampler(
    target=my_target,                           # m^q, the expensive network (a TargetTransition)
    proposal=DelayedDriftProposal(my_target),   # m^p, the frozen drift
    schedule=my_schedule,                       # {sigma_n}
    tree=DraftTree.uniform(branching=4, lookahead=3),
    verifier=create_verifier("rass"),           # or "rmc", "d-grs", "block", or your own rule
    num_steps=100,
)
result = sampler.sample(y0, rng=rng)
print(result.summary())   # speedup, target calls, acceptance rate, batch volume
```

## Installation

```bash
conda create -n specdiff python=3.12 && conda activate specdiff
pip install -e '.[dev]'              # the library, the tests and the plotting stack
python -m pytest -q                  # about 6 minutes on a CPU
```

The core library needs only SciPy (with NumPy). The extras add array backends,
models and metrics:

| extra | for |
| --- | --- |
| `torch` | PyTorch states (CPU or GPU) |
| `plots` | the figures (`specdiff.plotting`, the paper scripts) |
| `edm` | `specdiff.generate.edm`: the EDM checkpoints of Karras et al. (2022) |
| `sd3` | `specdiff.generate.sd3`: Stable Diffusion 3.5 |
| `flux2` | `specdiff.generate.flux2`: FLUX.2 [klein] |
| `pixeldit` | `specdiff.generate.pixeldit`: PixelDiT (also needs a checkout of NVlabs/PixelDiT) |
| `fid`, `clip` | `specdiff.metrics.fid`, `specdiff.metrics.clip` |
| `dev` | tests and plots |
| `all` | everything |

The EDM models need the source of `NVlabs/edm`, which is not a pip package:
`specdiff-download-edm` puts the tested revision in `edm/`, where the
checkpoints (`edm-cifar10-32x32-cond-vp.pkl`, `edm-ffhq-64x64-uncond-vp.pkl`)
also go. On a CUDA machine, install the PyTorch build for your CUDA version
before this package.

## What is in the repository

```
src/specdiff/          the library
  sampler.py batched.py trees.py kernels.py verify.py types.py ops.py chain.py target_reuse.py
  verifiers/           rank1.py rmc.py dgrs.py rass.py block.py
  models/              gaussian_mixture, edm, sd3, pixeldit, flux2, toy_edm, toy_sd3
  generate/            the generation scripts and their shared code
  parallel.py          SplitVelocity: one target call over several devices
  metrics/             fid, clip, coco_prompts
  timing/              wall-clock helpers, phase timers, one-image trials
  plotting/            the speedup figures
  testing/             the exactness test, an independent RASS residual reference
papers/<paper>/<section>/   run scripts, configs and READMEs for each figure and table
tests/                 CPU tests of the library, the generation scripts and the paper folders
docs/                  guides (see below)
notebooks/             one tutorial per component, and the notebook of the paper figures
examples/              gaussian_mixture.py: an end-to-end example with no network
slides/                Manim animations of one round
data/                  coco30k_val2014.txt: COCO 2014 captions for the text-to-image runs
```

All reusable code is in `src/specdiff`. The folders in `papers/` only call it
with the settings of one figure or table: use them as examples for your own
experiments. A test checks that they import nothing but `specdiff`, outside
libraries and files of their own folder.

## Verification rules

| name | rule | topology |
| --- | --- | --- |
| `rmc` | reflection maximal coupling (De Bortoli et al., 2025) | a chain (K = 1) |
| `d-grs` | greedy rejection sampling over the K children (D-GRS paper, Algorithm 2) | any tree |
| `rass` | rank-aware list coupling with optimized rank weights (RASS paper) | any tree |
| `block` | block verification of Soen et al. (2026): the whole chain at once | a chain |

`create_verifier(name, **options)` builds a rule; `register_verifier` adds your
own ([writing-a-verifier.md](docs/writing-a-verifier.md)). RASS draws its
residual by rejection (`residual_method="rejection"`, the default) or by the
inverse CDF (`"inverse_cdf"`, which the RASS paper uses for its target-call and
sample-quality results); see [rass.md](docs/rass.md).

## Generating samples

The generation scripts run one configuration `(rule, K, L, eps)` and write
`samples.pt` and `meta.json` (the settings and the target-call accounting):

```bash
python -m specdiff.generate.edm --toy --rule rass --num-samples 16 --out results/toy   # CPU, no checkpoint
python -m specdiff.generate.edm --network edm/edm-cifar10-32x32-cond-vp.pkl \
    --rule rass --branching 2 --lookahead 3 --eps 0.3 --num-samples 500 --out results/cifar10-rass
python -m specdiff.generate.sd3 --prompts data/coco30k_val2014.txt --rule d-grs --num-samples 100 --out results/sd3
python -m specdiff.generate.gaussian_mixture --out results/gm --lazy --n-workers 8       # CPU
```

`specdiff.generate.pixeldit` and `specdiff.generate.flux2` work in the same way.
All settings that change the samples can go in a JSON run config
(`--print-config` writes a template, `--config` reads one). See
[generation.md](docs/generation.md).

## Several GPUs

Every image generation script takes the same two options:

```bash
python -m specdiff.generate.edm --config cfg.json --devices cuda:0 cuda:1 cuda:2 cuda:3 --parallel images
python -m specdiff.generate.edm --config cfg.json --devices cuda:0 cuda:1 cuda:2 cuda:3 --parallel split
python -m specdiff.generate.edm --config cfg.json --devices cuda:0 --parallel none
```

| `--parallel` | what the devices do | use it for |
| --- | --- | --- |
| `images` | each device generates a block of the images, in its own process; the blocks are merged at the end | many images (for example 50,000 for FID) |
| `split` | the target call of each round is divided between the devices; one model copy per device | the time of one image, with large trees |
| `none` | only the first device | one GPU |

With several devices the default is `images`. A split run samples from the
same distribution as a one-device run, because only the device that computes a
node changes. Single images can differ: a GPU can round a node a little
differently in a batch of another size, and a small difference can change an
accept decision. In your own code, `specdiff.parallel.SplitVelocity` replaces a
velocity function `velocity(x, t, labels)` and divides its nodes between the
devices; the sampler does not change:

```python
from specdiff.parallel import SplitVelocity

velocity = SplitVelocity(load_velocity(device="cuda:0"), ["cuda:0", "cuda:1"],
                         load_velocity, (), state_shape=(3, 64, 64))   # load_velocity(*args, device=...)
```

See [generation.md](docs/generation.md#devices) for the details.

## Notation

| symbol | in code | meaning |
| --- | --- | --- |
| `N` | `num_steps` | denoising steps of the trajectory; the target calls of the standard sampler |
| `L` | `lookahead`, `tree.depth` | levels of the draft tree below the root |
| `K` | `branching`, `tree.branching` | candidate children per node; `K = 1` is a chain |
| `B` | `tree.budget` | states **drafted** per round, `K + ... + K^L` (the D-GRS paper's proposal budget) |
| `\|I\|` | `tree.verification_budget()` | states the **target** evaluates per round when only internal nodes are verified, `B / K` for a uniform tree |
| `\|V\|` | `tree.verification_budget(evaluate_leaves=True)` | all nodes, `B + 1` (the RASS paper's parallel budget `B = \|V\|`) |
| `n` | `step`, `start_step` | the current step, `0 <= n < N` |
| `sigma_n` | `schedule(step)` | the noise scale, shared by proposal and target at step `n` |
| `delta` | `Rank1Frame.delta` | normalized mean gap `\|\|mu_q - mu_p\|\| / sigma`; it sets every acceptance probability |
| — | `batch`, `batch_size` | trajectories (images) sampled at once |

Arrays have the shape `(batch, K, *state_shape)`, where `state_shape` is one
diffusion state: `(d,)`, `(3, 32, 32)`, `(16, 64, 64)` for an SD3.5 latent.
States must be floating point (`float32` or `float64`).

## Documentation

| | |
| --- | --- |
| [docs/models.md](docs/models.md) | sample from your own diffusion model: target, schedule, proposals, trees, backends |
| [docs/writing-a-verifier.md](docs/writing-a-verifier.md) | write a verification rule: the contract, rank-1 coordinates, exactness tests |
| [docs/rass.md](docs/rass.md) | RASS: rank weights, residual sampling, options |
| [docs/generation.md](docs/generation.md) | the generation scripts: run configs, devices, budgets, prefetch, scoring |
| [docs/architecture.md](docs/architecture.md) | how a round works, cost accounting, the batched sampler, design decisions |
| [docs/api-reference.md](docs/api-reference.md) | every exported symbol |
| [notebooks/](notebooks/README.md) | one runnable tutorial per component |
| [papers/](papers) | the experiments of the two papers, by section |

## Writing a rule, in short

```python
from specdiff import Verifier, VerifyRequest, VerifyResult, check_exactness

class MyRule(Verifier):
    max_children = None            # or 1 for a single-proposal coupling

    def verify(self, request: VerifyRequest) -> VerifyResult:
        ...                        # request.proposal_mean, target_mean, sigma, children

report = check_exactness(MyRule(), delta=1.5, num_children=4, seed=0)
assert report.passed, report
```

A rule must return an exact sample of `N(target_mean, sigma^2 I)`; if it
accepts, the state must *be* the accepted child. `check_contract=True` on the
sampler checks the structure of every result while you develop a rule, and
`check_exactness` tests the law with a KS test. The same rule runs in the
single-trajectory sampler and in `BatchedSpeculativeSampler`.

## Citation

If you use this code, please cite our ICLR 2027 paper:

```bibtex
@inproceedings{bullo2027accelerating,
  title     = {Accelerating Diffusion Sampling via Speculative Draft Trees},
  author    = {Bullo, Marcello and Liu, Yanxiao and G{\"u}ner, {\"O}yk{\"u} S{\i}la and Mukherjee, Arpan and G{\"u}nd{\"u}z, Deniz},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  note      = {To appear. arXiv:2609.17691},
  url       = {https://arxiv.org/abs/2609.17691}
}
@inproceedings{bullo2027rankaware,
  title     = {Rank-Aware Speculative Sampling for Diffusion Draft Trees},
  author    = {Bullo, Marcello and Liu, Yanxiao and G{\"u}ner, {\"O}yk{\"u} S{\i}la and Mukherjee, Arpan and G{\"u}nd{\"u}z, Deniz},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=hQhAZ6H4Vc}
}
```
