# Generating samples

The generation scripts in `specdiff.generate` run one sampling configuration
`(rule, K, L, eps)` from the command line and write the samples together with
the target-call accounting. Scoring (FID, CLIP) is a separate step, so one
generation run can be measured in several ways. The scripts of
[`papers/`](../papers) call these scripts with the settings of each figure; they
are good starting points for your own runs.

| script | model | install |
| --- | --- | --- |
| `python -m specdiff.generate.gaussian_mixture` | analytic Gaussian mixture (CPU, NumPy) | core |
| `python -m specdiff.generate.edm` | EDM checkpoints of Karras et al. (2022): CIFAR-10, FFHQ | `.[edm]` and `specdiff-download-edm` |
| `python -m specdiff.generate.sd3` | Stable Diffusion 3.5 (text to image, latent space) | `.[sd3]` |
| `python -m specdiff.generate.pixeldit` | PixelDiT-XL, class-conditional ImageNet 256 (pixel space) | `.[pixeldit]` and a PixelDiT checkout |
| `python -m specdiff.generate.flux2` | FLUX.2 [klein] base 9B (text to image, latent space) | `.[flux2]` |

Every script prints its options with `--help`.

- [Image models](#image-models): run one cell, output, two speedups
- [Devices](#devices): `--devices` and `--parallel`
- [Run configuration](#run-configuration): `--config`, protocol and placement
- [Budgets, matching, leaves and prefetch](#budgets-matching-leaves-and-prefetch)
- [The Gaussian mixture](#the-gaussian-mixture)
- [Scoring](#scoring): FID and CLIP
- [How the models are adapted](#how-the-models-are-adapted)

## Image models

```bash
# No checkpoint, no GPU: the closed-form toy model.
python -m specdiff.generate.edm --toy --rule d-grs --branching 2 --lookahead 3 \
    --num-samples 16 --num-steps 40 --out results/toy

# A pretrained checkpoint. For FFHQ, change --network: resolution and channels
# are read from the checkpoint.
python -m specdiff.generate.edm --network edm/edm-cifar10-32x32-cond-vp.pkl \
    --rule rass --branching 2 --lookahead 3 --num-samples 64 --num-steps 100 \
    --eps 0.3 --device cuda:0 --out results/edm/cifar10-rass
```

`--rule` is a registered verifier (`rmc`, `d-grs`, `rass`, `block`) or `target`,
the standard sampler: one target call per step, `speedup` 1.0, and the reference
that the speculative rules must match in sample quality at the same `eps`.
Per-rule options go in `--verifier-options`, a JSON mapping from rule name to
constructor options, for example
`'{"rass": {"residual_method": "inverse_cdf", "rank_policy": "max"}}'`. Options
of one rule never reach another rule. See [rass.md](rass.md) for the options of RASS.

Output (`--out`):

| file | content |
| --- | --- |
| `samples.pt` | uint8 `(N, 3, H, W)` decoded pixels, the layout that the scorers read |
| `meta.json` | the resolved settings, the run signature and the target-call accounting |
| `grid.png` | a preview |

A run is resumable. Each worker writes its block of images to a
`shard_XXX.pt`, and a crashed run restarts at the shard boundary. Every shard
carries the run signature (the resolved settings that change the samples) and
its global image range; a shard of another configuration is refused instead of
merged (`--overwrite` generates it again).

**Two speedups, and they differ.** `meta.json` reports `speedup`
(`N / target_calls` of the batch, the number on the clock) and
`mean_isolated_speedup` (what each trajectory would reach alone). One batched
call serves every live trajectory, so a batch advances at the pace of its
slowest member and the first is below the second. The gap is the cost of
sharing a batch; it is what you tune `--sample-batch` against. The papers
report the mean per-image speedup, from the per-image target calls in
`metric_totals.target_calls_per_trajectory`.

**Conditioning.**

- EDM: `--labels auto` (the default) reads the checkpoint. An `-uncond-` model
  samples unconditionally; a `-cond-` model draws one class per image,
  uniformly. EDM's conditional networks have no null class, so a `-cond-`
  checkpoint cannot be run without labels; `--labels none` is refused for it,
  and so is the reverse. The labels are drawn for the whole run from `--seed`
  alone, so they do not depend on the number of devices.
- SD3.5 and FLUX.2: `--prompts FILE` gives image `i` line `i` of the file, and
  the noise of image `i` comes from seed `--seed + i`. Every rule then sees the
  same (caption, noise) pairs, so comparisons are paired. `data/coco30k_val2014.txt`
  holds 30,000 COCO 2014 validation captions (`specdiff.metrics.coco_prompts`
  makes such a file). The captions are encoded once; `--prompt-cache DIR` keeps
  the encodings, so the cells of a sweep share one encoding.
- PixelDiT: `--labels random` gives image `i` the class drawn from seed
  `--seed + i`; a class index gives every image that class. Keep the default
  `--num-steps 100`: with churn 0.8 and 30 steps, even the standard sampler
  (`--rule target`) gives noise patterns instead of images.

**Progress.** One bar for the whole job, also with several devices: every
worker writes `progress_rankNNN.json` and worker 0 adds them. Redirected to a
log, the bar becomes one line a minute. `--progress plain|bar|none` forces a
display (EDM).

## Devices

Every image script takes the same two options:

```bash
--devices cuda:0 cuda:1 cuda:2 cuda:3     # the devices; the first is the main device
--parallel images | split | none          # how they share the work
```

| `--parallel` | what it does | use it for |
| --- | --- | --- |
| `images` | each device generates a contiguous block of the images; the script starts one worker process for each device after the first and merges the shards at the end | many images, for example 50,000 for FID |
| `split` | one image (or one batch) at a time; every target call is divided between the devices with `specdiff.parallel.SplitVelocity` | the time of one image, when one call has more nodes than one device processes at full speed (large trees) |
| `none` | the first device only | one device |

The default is `images` with several devices and `none` with one. A split run
samples from the same distribution as a one-device run: only the device that
computes a node changes. On CPU the samples are identical
(`tests/test_parallel.py` checks this on two CPU devices). On a GPU, the output
for a node depends a little on the size of its batch, and a split changes the
batch size of each device. For EDM (float32) the standard sampler
(`--rule target`) then gives images that differ by at most 1/255; in bfloat16
(SD3.5) one transformer output can differ by about 10 % of its scale. In a
speculative run such a difference can change an accept decision, and from
there that image is a different sample of the same distribution.
`specdiff.parallel.check_split` measures the difference for your model. With
`--parallel images`, EDM gives each worker its own noise stream, so another
number of devices gives other single images with the same law; SD3.5, PixelDiT
and FLUX.2 take the noise of image `i` from seed `i`, so their images do not
depend on the number of devices.

For your own model, `SplitVelocity` replaces the velocity function:

```python
from specdiff.parallel import SplitVelocity

def load_velocity(*, device):               # module level: the workers start with spawn
    net = load_my_network().to(device)
    return lambda x, t, labels: net(x, t, labels)

velocity = SplitVelocity(load_velocity(device="cuda:0"), ["cuda:0", "cuda:1", "cuda:2", "cuda:3"],
                         load_velocity, (), state_shape=(3, 64, 64), max_nodes_per_device=512)
target = MyTarget(velocity)                 # the sampler does not change
...
velocity.close()
```

Each extra device gets a persistent worker process with its own copy of the
model and buffers that it shares with the main process. The main process
computes its own chunk on the first device at the same time. Each output
must depend only on its own input node, which is true for a diffusion network
at inference.

## Run configuration

Everything that decides what a run samples can go in one JSON file. The line is
the one the run signature draws: **protocol goes in the file, placement stays
on the command line**. `--out`, `--device`, `--devices`, `--parallel`,
`--progress` and `--prompt-cache` are placement — two runs that differ only
there sample from the same distribution — so the file refuses them, by name.
They do not always give the same images: `--parallel split` can change the
rounding (see [Devices](#devices)), and `--check-contract` replaces the
one-transfer acceptance walk by the level loop, which draws its uniforms in
another order.

```bash
python -m specdiff.generate.edm --print-config > my-run.json     # every option at its default
python -m specdiff.generate.edm --config my-run.json --out results/run
```

```json
{
  "version": 1,
  "script": "edm",
  "model":        {"network": null, "edm_repo": null, "toy": false, "toy_resolution": 16, "toy_classes": 0},
  "schedule":     {"num_steps": 100, "eps": 0.25, "s_noise": 1.0, "shift": 1.0},
  "method":       {"rule": "d-grs", "branching": 2, "lookahead": 3, "match": "verification",
                   "verifier_options": "{}"},
  "sampling":     {"seed": 0, "num_samples": 64, "sample_batch": 0},
  "conditioning": {"labels": "auto"},
  "execution":    {"forward_batch": 0},
  "sampler":      {"prefetch": "nearest", "evaluate_leaves": false}
}
```

- A file may give any subset of the keys; the others keep their defaults.
- **Explicit command-line options beat the file**, also when the option repeats
  the default: `--eps 0.25` wins over a file that says 0.9. The run banner
  prints which settings came from the file and which the command line took back.
- `version` and `script` are required: the scripts have different defaults
  (`num_steps` 100 for EDM, 28 for SD3.5; `shift` 1.0 and 3.0), so a file
  written for one script and read by another would resolve differently.
- An unknown key is an error, and so is a key in the wrong section: a key that
  is read and then ignored would give a `meta.json` that describes a run that
  did not happen.
- The **resolved** settings are what is recorded, in `meta.json` and in the run
  signature. Two runs that resolve to the same values have the same signature,
  whether the values came from a file or from options, so their shards are
  interchangeable.

`--sampler-config FILE_OR_JSON` and `--print-sampler-config` work on the
`sampler` section alone; they cannot be combined with `--config`.

Schedule options:

| option | default | what it does |
| --- | --- | --- |
| `num_steps` | 100 | the horizon `T` |
| `eps` | 0.25 | churn. It is squared in the drift correction and linear in the noise, so it moves where a step goes as well as how far it scatters |
| `s_noise` | 1.0 | EDM's `S_noise`: scales the transition standard deviation and not the churn mean, so it is not a reparameterization of `eps` |
| `shift` | 1.0 (EDM), 3.0 (SD3.5) | timestep shift of the sigma grid |

`forward_batch` divides one target call into network forwards of at most that
many nodes. It limits activation memory and does not change the random draws,
the decisions or the target calls.

## Budgets, matching, leaves and prefetch

`DraftTree` keeps two budgets apart, because they are paid in different ways:

| | | |
| --- | --- | --- |
| `tree.budget` | `B = K + ... + K^L` | states **drafted** per round (eq. 12 of the D-GRS paper) |
| `tree.verification_budget()` | `\|I\| = B / K`, the internal nodes (uniform tree) | states the **target** evaluates: the batch that must fit in memory |
| `tree.verification_budget(evaluate_leaves=True)` | `\|V\| = B + 1` | all nodes, with the root (the RASS paper's `B = \|V\|`) |

Under the delayed drift, drafting a state is a vector addition, so `B` is not
what the hardware sees; the target evaluations are.

**`match` — how the RMC chain is sized.** RMC verifies one proposal per level,
so it has no tree: given `(K, L)` it runs a chain matched to that tree.

- `verification` (default): the same **target batch**, `chain(|I|)`. The
  hardware-matched comparison.
- `budget`: the same **proposal budget**, `chain(B)`. The protocol of both papers.

Both are cut at the horizon: a round at step `n` truncates to
`min(depth, N - n)`, so a chain cannot use a budget deeper than the trajectory
is long, and both choices give `chain(N)` once the matched depth exceeds `N`.
The choice is not a detail: on the Gaussian mixture at `d = 512, eps = 0.06`
it is the difference between 1.27x and 1.77x. It is recorded in every `meta.json`.

**`evaluate_leaves` — what goes in the batch.** Off by default. With it, the
leaf level is evaluated too (`K^L` extra nodes per round), so that under
`prefetch: nearest` a fully accepted round carries an *exact* drift: the
committed leaf is the next root. In that case the next round also drops its
root from the batch, because the committed leaf's target mean is the root's;
this is checked under `check_contract`. Under `parent` and `none`, nothing
reads the leaf evaluations. Measured at `L = 3`, `K = 4`: 1.89x to 2.02x, for
270 to 1000 evaluated nodes per trajectory.

**`prefetch` — which evaluation the next round reuses.** Every mode is exact:
the proposal decides which states are drafted, and the verifier makes the
committed states follow the target law. The mode changes the acceptance rate,
not correctness.

- `nearest` (default): the freshest evaluation at the committed step — the
  committed leaf's own with `evaluate_leaves`, else the nearest drafted sibling
  at that depth, else the parent. No extra evaluation.
- `parent`: the drift of the last verified parent, evaluated one step behind
  the state that the next round starts from.
- `none`: evaluate the target at every root again. The best proposal, at one
  extra target call per round, which costs more than it gains (1.11x against
  1.77x for `nearest` on the Gaussian mixture).

On the Gaussian mixture at `d = 512, eps = 0.06`, `nearest` gives 35–50% more
target-call speedup than `parent` over the whole `(K, L)` grid, with about a
quarter fewer evaluated nodes.

**Deterministic steps.** The first step (`sigma = 1`) and the last
(`sigma_next = 0`) of the churn schedules have no transition noise; proposal
and target are then different point masses and no coupling is possible.
`NoiseSchedule` refuses a zero scale (Remark 3 of the D-GRS paper). The EDM
adapter runs these two steps as Euler steps outside the speculative rounds; the
SD3.5, PixelDiT and FLUX.2 adapters run them inside the sampler. Every method
pays the same steps, so the speedups stay comparable.

## The Gaussian mixture

```bash
python -m specdiff.generate.gaussian_mixture --out results/gm/run --lazy --n-workers 8
python -m specdiff.plotting.gaussian_mixture --out results/gm/run
```

The target is an equally weighted mixture of isotropic Gaussians with an exact
velocity, so the sweep needs no network and no GPU. The defaults are
`d = 512`, 5 components, `T = 30`, `eps = 0.06`, `K, L` in `1..7`, 100
trajectories per cell, `prefetch nearest`, `match verification`, rules
`d-grs rmc rass`. It writes `raw.csv` (one row per trajectory) and
`config.json`; it skips the cells that are already in `raw.csv`, and refuses
to append to a folder of another configuration. `--save-samples` also writes
the terminal samples of each cell.

- **`--lazy`** replaces the full sampler by the cost simulator
  `specdiff.generate.lazy`, which realizes only the committed branch of each
  tree. Eagerly, `(7, 7)` needs about 8 GB and more; lazily it is `K * L = 49`
  states per round, and the full 7 x 7 grid with 100 trajectories takes
  seconds. The simulator counts the same target calls as the sampler
  (`tests/test_gm_models.py` checks this with a z-test), but its `evaluated_nodes`
  is analytic and it says nothing about wall clock. Without `--lazy`, cells
  whose verification batch exceeds `--max-verification-budget` are skipped.
- **`--n-workers`** divides the trajectories of a cell between processes. The
  results are byte-identical at any number of workers, because the random
  streams are keyed by `(K, L, replicate)` with `SeedSequence(spawn_key=...)`,
  not drawn in sequence. The BLAS threads of the workers are set to 1; without
  this, NumPy oversubscribes the cores.
- **Seeds.** The mixture is drawn once from `--mixture-seed`. The trajectory
  streams come from `--seed`, keyed by cell and replicate: all rules of a cell
  share them (a paired comparison), and different cells are independent.
- `summary.csv` and the figures come from `specdiff.plotting.gaussian_mixture`:
  `figure1_frontier` (best speedup within a budget), `figure3_grid_speedup` and
  `figure3_grid_calls` (the `(K, L)` grid, one panel per rule).

## Scoring

```bash
pip install -e '.[fid]'
python -m specdiff.metrics.fid --samples results/edm/*/ --dataset cifar10 --num-real 50000 \
    --device cuda:0 --inception-score --output results/edm/fid.json

pip install -e '.[clip]'
python -m specdiff.metrics.clip --samples results/sd3/*/ --baseline results/sd3/plain-target \
    --prompts data/coco30k_val2014.txt --device cuda:0 --output results/sd3/clip.json
```

- FID uses torchmetrics' `FrechetInceptionDistance(feature=2048)`. FID values
  are not comparable between Inception implementations, so this is a fixed
  choice. The statistics of the real images are cached as exact sufficient
  statistics (sums of the features, sums of their outer products, the count);
  the cache records the source of the real images, so a changed folder is
  featurized again. CIFAR-10 is downloaded; give FFHQ with `--data`.
- CLIP score uses `openai/clip-vit-large-patch14` per image, so cells on the
  same captions are compared image by image (`--baseline` gives the paired
  difference).

## How the models are adapted

`specdiff.models` turns each network into a `TargetTransition` with a
state-independent transition standard deviation, which is what the rank-1
reduction of the verifiers needs (see [models.md](models.md)).

- **EDM** (`specdiff.models.edm`). EDM's network is
  `D(y; s) = E[x0 | y = x0 + s n]`; the trajectory lives on the interpolant
  `x_t = (1 - t) x0 + t xi`. Dividing by `1 - t` gives the velocity
  `v = (x_t - D) / t` with `s = t / (1 - t)`, with no retraining. The noise
  scale is clipped to `[1e-3, 80]`, inside the model's own range. Loading a
  checkpoint needs the code of an NVlabs/edm checkout (`specdiff-download-edm`
  places it in `edm/`; unpickling runs code from the checkpoint, so use
  checkpoints that you trust).
- **SD3.5** (`specdiff.models.sd3`) is a rectified flow, so its native sampler
  is an ODE, where speculation is vacuous. The adapter samples the
  marginal-preserving SDE on the same path with churn `eps`, from the
  velocity, with no retraining. Classifier-free guidance doubles every forward.
- **PixelDiT** and **FLUX.2** (`specdiff.models.pixeldit`, `specdiff.models.flux2`)
  use the SD3.5 churn target with their own conventions (time direction,
  guidance interval, latent packing).
- `specdiff.models.toy_edm` and `specdiff.models.toy_sd3` are closed-form
  stand-ins with the same interfaces, so the whole path is testable on a CPU
  without a checkpoint (`--toy`).

`tests/test_edm_images.py` and `tests/test_sd3.py` run on the CPU. They test
the change of variables against an independently derived velocity, the
clipping at both singular endpoints, the schedule against diffusers'
`FlowMatchEulerDiscreteScheduler`, the state independence of the standard
deviation, `forward_batch`, and a KS test that the speculative sampler gives
the standard sampler's law.
