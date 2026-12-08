# API reference

This reference covers the public symbols exported by `specdiff`. Symbols follow the paper's
notation; see the [notation table](../README.md#notation).

- [Samplers](#samplers) · [Results](#results) · [Draft trees](#draft-trees)
- [Models](#models) · [Proposals](#proposals) · [Proposals and batching](#proposals-and-batching)
- [Verification](#verification) · [Contract types](#contract-types)
- [Rank-1 coordinates](#rank-1-coordinates) · [Testing](#testing) · [Backends](#backends)
- [Subpackages](#subpackages): `parallel`, `models`, `generate`, `metrics`, `timing`, `plotting`

---

## Samplers

### `SpeculativeSampler`

```python
SpeculativeSampler(
    target: TargetTransition,
    proposal: ProposalTransition,
    schedule: NoiseSchedule,
    tree: DraftTree,
    verifier: Verifier,
    *,
    num_steps: int,
    check_contract: bool = False,
    prefetch: str = "nearest",
    evaluate_leaves: bool = False,
    backend: Backend | None = None,
)
```

Runs Algorithm 3 for one trajectory. Verifier topology constraints are checked during
construction.

- `num_steps` — the horizon `N`. Must be `>= 1`.
- `check_contract` — wrap the rule in `CheckedVerifier`; recommended during development.
- `prefetch` — which target evaluation the next round reuses: `"nearest"`, `"parent"` or
  `"none"` (see [generation.md](generation.md#budgets-matching-leaves-and-prefetch)).
- `evaluate_leaves` — evaluate the leaf level too, so that a fully accepted round carries an
  exact drift under `"nearest"`.
- `backend` — only needed for a framework `resolve_backend` does not know.

```python
.sample(init, *, rng=None, on_round=None, record=True) -> SamplingResult
```

Runs from `Y_0 = init`, a single state of shape `state_shape`. The caller draws it from `q_0`,
because the initial distribution is a property of the model, not of the sampler. `init` must be
floating point. `on_round` is a callback receiving each `RoundRecord`; `record=False` skips
retaining them.

### `BatchedSpeculativeSampler`

```python
BatchedSpeculativeSampler(
    target, proposal: ProposalTransition, schedule, tree, verifier,
    *, num_steps: int, check_contract: bool = False,
    keep_trajectories: bool = False, prefetch: str = "nearest",
    evaluate_leaves: bool = False, backend: Backend | None = None,
)
```

Runs the algorithm over `batch_size` independent trajectories. The tree must be
**level-uniform**. Any `ProposalTransition` can be used without an adapter.

- `keep_trajectories` — retain the full `(batch, N+1, *shape)` history rather than terminal
  states only. Costs memory.

```python
.sample(init, *, rng=None, record=True) -> BatchedSamplingResult
```

`init` has shape `(batch, *state_shape)`. Trajectories are independent but share an RNG stream,
so a given trajectory is **not** bit-reproducible across different batch sizes. Its law is
unaffected.

### `standard_sampler`

```python
standard_sampler(target, schedule, *, num_steps) -> SpeculativeSampler
```

Reference non-speculative Euler–Maruyama loop, represented by `K = L = 1` and a verifier that
always resamples. It commits one step per target call for a total of `N` NFEs and serves as the
speedup baseline and distributional reference in tests.

---

## Results

### `SamplingResult`

| attribute | |
| --- | --- |
| `trajectory` | `(N + 1, *state_shape)` — `Y_0` through `Y_N` |
| `sample` | property: the terminal state `Y_N` |
| `rounds` | `tuple[RoundRecord, ...]` |
| `num_steps` | `N` |
| `target_calls` | **NFEs** — measured logical batched target calls, including warm-up |
| `target_states_evaluated` | total nodes evaluated by the target — batch volume, not NFEs |
| `drafted_states` | states the proposal produced |
| `speedup` | property: `num_steps / target_calls` |
| `acceptance_rate` | property: accepted levels / verified levels |
| `summary()` | one-line digest |

### `BatchedSamplingResult`

| attribute | |
| --- | --- |
| `samples` | terminal states, `(batch, *state_shape)` |
| `trajectories` | `(batch, N+1, *shape)` if `keep_trajectories`, else `None` |
| `rounds` | `tuple[BatchedRoundRecord, ...]` |
| `batch_size`, `num_steps` | |
| `target_calls`, `target_states_evaluated`, `drafted_states` | as above |
| `rounds_per_trajectory` | `tuple[int, ...]` |
| `target_calls_per_trajectory` | logical target calls involving each image, including warm-up |
| `target_states_per_trajectory` | nodes evaluated by the target for each image |
| `speedup` | property: `N / target_calls` — logical NFE speedup |
| `mean_isolated_speedup` | property: mean of `N / target_calls_per_trajectory[i]` |
| `occupancy` | property: mean fraction of the batch still live per iteration |
| `acceptance_rate` | property: pooled over every trajectory and round |
| `summary()` | |

`speedup` is no greater than `mean_isolated_speedup`: each call serves all active trajectories,
so progress is limited by the slowest member. Their difference measures straggler overhead.

### `RoundRecord` / `BatchedRoundRecord`

`RoundRecord`: `start_step`, `lookahead` (`L_n`), `committed` (in `[1, L_n]`), `accepted_depth`
(`committed - 1` if rejected, else `committed`), `rejected`, `drafted` (`B_n`), `verified`
(`|I(T_n)|`), `proposals_examined`.
Both records also expose proposal- and verification-owned target calls and
evaluated nodes, `verification_target_means_reused`, and total per-round target work. New
fields default to zero for compatibility.

`BatchedRoundRecord`: `iteration`, `active` (indices in the batch), `start_steps`, `committed`,
`accepted_depth`, `rejected`, `drafted`, `verified` — the per-trajectory fields are tuples
aligned with `active`.

---

## Draft trees

### `DraftTree(parents)`

A finite rooted tree `T = (V, pa)`. `parents[0]` must be `-1`; `parents[u] < u` for `u > 0`,
which prevents cycles and establishes the breadth-first ordering used by the class.

**Constructors**

| | |
| --- | --- |
| `DraftTree.uniform(branching, lookahead)` | the paper's `(K, L)` family, `B = K + ... + K^L` (eq. 12) |
| `DraftTree.chain(lookahead)` | RMC's topology, `K = 1` |
| `DraftTree.from_widths([3, 2])` | depth-dependent widths — 3 children at the root, 2 under each |
| `DraftTree.largest_uniform(budget, branching)` | deepest `(K, L)` tree fitting a proposal budget |

**Inspection**

| | |
| --- | --- |
| `.size` | `\|V\|`, including the root |
| `.budget` | `B = \|V\| - 1`, the states **drafted** — the proposal budget of eq. (12) |
| `.verification_budget(evaluate_leaves=False)` | states the **target** evaluates: `\|I\| = B / K` when uniform, or `B + 1` with `leaves=True` |
| `.depth` | `L`, the lookahead |
| `.branching` | `K` for a uniform tree; the maximum width otherwise |
| `.internal_nodes` | `I(T)` — nodes with children, and **only** these are target-evaluated; see `.verification_budget()` |
| `.parent(u)`, `.children(u)`, `.depth_of(u)` | `children` is in drafting order |
| `.layer(level)` | `V_l`, the nodes of depth `level` |
| `.width_at(level)` | children per node at that depth; raises if the level is not uniform |
| `.is_uniform()`, `.is_level_uniform()` | `from_widths([3,1,2])` is level-uniform but not uniform |
| `.truncate(max_depth)` | `T\|_m` (eq. 27) — a slice, cached per instance |

`ROOT` is `0`.

---

## Models

### `TargetTransition`

Abstract. `m^q` — the expensive map. Override `means`; **call the instance**, since `__call__`
keeps the NFE accounting.

```python
means(indices_in_batch, states, steps) -> Array      # -> (nodes, *shape)
__call__(indices_in_batch, states, steps) -> Array   # counts the call, validates lengths
freeze_drift(states, means, steps) -> Array          # required; see below
apply_drift(drift, states, steps) -> Array           # required; inverse of freeze_drift
num_calls, num_states                                # counters
reset_stats()                                        # called at the start of each sample()
```

`freeze_drift` / `apply_drift` are what `DelayedDriftProposal` stores about a verified node
and how it turns that back into a proposal mean at a drafted node. Freeze the expensive
quantity the mean is built from, not the mean: the churn kernels of `specdiff.models` are affine
in the network velocity, `m = a_n x + b_n v`, so they freeze `v` and re-run the step at the
drafted node's own state and step. Sliding the increment `m - x` of eq. (7) onto the drafted
node is only exact for a translation-like mean. The two must be exact inverses at a fixed
`(state, step)`; there is no default.

`indices_in_batch[i]` is which of the `batch_size` images entry `i` belongs to — the same
convention as `ProposalTransition`. One call carries entries from several images, so a target
that conditions per image (a class label, a text prompt) needs it; one that conditions on
nothing ignores it.

Implement this as a single batched evaluation. `steps` is a tuple of integers, and the nodes may
belong to different steps.

### `NoiseSchedule`

Abstract. Override `sigma(step) -> float`. `__call__` requires a finite non-negative
scale. Both samplers handle zero-variance transitions directly. Concrete: `ConstantSchedule(sigma)`, `TabulatedSchedule(sigmas)` — the latter
needs exactly `N` entries.

---

## Proposals

### `ProposalTransition`

Abstract proposal mean `m^p`, called once per tree level during drafting.

```python
means(indices_in_batch, states, steps) -> Array           # required
on_round_start(indices_in_batch, steps, roots)            # optional hooks
on_verified(indices_in_batch, steps, states, target_means)
configure_prefetch(mode)
exact_target_means()                                     # optional ExactTargetMean records
reset(batch_size)
```

`indices_in_batch[i]` is which of the `batch_size` images entry `i` belongs to. This is the
same interface at every batch size; the single-image sampler passes all zeros. One proposal
object therefore works with either sampler. Stateless proposals may ignore the argument;
stateful proposals should use it as the cache key.

| class | `m^p(y)` |
| --- | --- |
| `IdentityProposal()` | `y` |
| `MirrorProposal(target)` | `m^q(y)` — perfect proposal, `delta = 0` |
| `DelayedDriftProposal(target, *, prefetch=True)` | `target.apply_drift(target.freeze_drift(Y~, m^q(Y~)), y)` — eq. (7) with the target deciding what is frozen |

`prefetch=True` reuses the freshest committed drift, so no extra target call per round;
`prefetch=False` re-evaluates at each round's root, costing one NFE per round for a strictly
better proposal. Exact cached root means are reused in verification and at the
unchanged proposal root, avoiding both a duplicate evaluation and drift round-trip
rounding. Reuse requires matching target identity, image, step and represented state.

---

## Proposals and batching

`ProposalTransition` uses the same interface at every batch size and takes
`indices_in_batch` on every call — `indices_in_batch[i]` is which of the `batch_size` images
entry `i` belongs to, while the single-image sampler passes all zeros. The same proposal
object therefore works with either sampler.

`DelayedDriftProposal` holds a `(batch_size, *state_shape)` buffer of frozen drifts, so
drafting is one gather-and-add regardless of batch size, and the warm-up evaluations are
collected into **one** target call rather than one per image.

---

## Verification

### `Verifier`

Abstract base for verification rules.

```python
name: str = "verifier"
max_children: int | None = None        # largest K this rule supports; None = unbounded

verify(request: VerifyRequest) -> VerifyResult          # required
verify_batch(request: BatchedVerifyRequest) -> BatchedVerifyResult
__call__(request) -> VerifyResult
supports(num_children) -> bool
requires_chain: bool                  # property: max_children == 1
matched_tree(tree, *, num_steps, match="verification", evaluate_leaves=False)
check_topology(tree)                   # called once, by the sampler, at construction
reset()                                # drop per-run state
backend_for(request) -> Backend        # static; a backend without importing ops
```

`verify_batch` defaults to a loop over the nodes with `verify`, so every rule supports batching
without changes. An override must keep **the nodes independent**: node `j` may depend only on
`request.node(j)`.

See [writing-a-verifier.md](writing-a-verifier.md) for the contract and the obligations.

### `ResampleVerifier`

Always rejects and draws a fresh `Y ~ N(mu_q, sigma^2 I)`. It commits one state per target call,
reproducing the standard sampler at `1.00x`. This provides a reference configuration: if
Algorithm 3 with this verifier does not match an Euler–Maruyama loop in distribution, inspect
the sampler independently of the coupling.

### `CheckedVerifier(inner)`

Enforces the checkable half of the contract: output type, state shape, finiteness,
`child_index` bounds, and `accepted=True` implying the state *is* the drafted child. Identical
checks on both samplers. Use `check_contract=True` rather than instantiating it directly.

### Registry

```python
@register_verifier("my-rule")          # class decorator; also sets cls.name
class MyRule(Verifier): ...

create_verifier("my-rule", **kwargs) -> Verifier
available_verifiers() -> tuple[str, ...]
```

Registered by the library: `resample`, `rmc`, `d-grs`, `rass`, `block`, all registered on `import specdiff`.
`rmc` is Algorithm 1 (`max_children = 1`, so pair it with `DraftTree.chain(L)`) and `d-grs` is
Algorithm 2 (any `K`), with `residual_complement="first"` by default. D-GRS also accepts
`"fresh"` and `"nearest_projection"`, using the same perpendicular-noise policies as RASS; see [the paper's two algorithms](writing-a-verifier.md#the-papers-two-algorithms).
`rass` is `RankSelectionCoupling(rank_policy="optimized", residual_complement="first")`,
with any `K`, shared positive Gaussian variance, and no temperature parameter. Rank policies
are `optimized`, `uniform`, `max`, or a callable `(delta, K) -> weights`; complement policies
are `first`, `fresh`, and `nearest_projection`; `residual_method` is `"rejection"` (default)
or `"inverse_cdf"`. See [RASS](rass.md).
`block` is `BlockVerification`, the block verification of Soen et al. (2026): a chain rule
(`max_children = 1`) that implements `verify_chain` (`specdiff.chain.ChainVerifier`), so the
sampler hands it the whole chain of a round at once. On one level it is their sample
verification with the residual `(q - p)_+`.

Experiments use `verifier.requires_chain` and `verifier.matched_tree(...)` instead of
special-casing names. The latter returns the supplied tree for unrestricted rules; for
single-child rules it returns a horizon-clamped chain matching the proposal or verification
budget, accounting for `evaluate_leaves`. It always checks topology compatibility.

---

## Contract types

### `VerifyRequest`

Inputs available to a verifier at one node.

| field | |
| --- | --- |
| `step` | `n + \|u\|` — the transition being verified |
| `proposal_mean`, `target_mean`, `sigma` | `m^p(Y_u)`, `m^q(Y_u)`, `sigma_step` |
| `children` | `(K, *state_shape)`, **in drafting order** |
| `parent_state` | `Y_u`; optional |
| `index_in_batch` | which image this node belongs to — always `0` under the scalar sampler |
| `rng` | the run's generator; rules should use it for reproducibility |
| `backend` | the sampler-selected array backend; custom frameworks receive it explicitly |
| `info` | free-form; carries `"level"` and `"node"` |
| `.num_children`, `.state_shape`, `.child(i)` | properties/helpers |

### `VerifyResult`

`state`, `accepted`, `child_index=None`, `proposals_examined=None`. `__post_init__` rejects
`accepted` without a `child_index`, and a `child_index` on a rejection.

### `BatchedVerifyRequest`

`VerifyRequest` with a leading batch dimension and one substantive difference: **`sigmas` is
per node**, because the nodes belong to different steps. Also carries `indices_in_batch`; `children` is
`(batch, K, *shape)`. All nodes are live — the sampler compacts rather than masks.

`.node(j)` extracts node `j` as a `VerifyRequest`, translating the batch-wide `info["nodes"]`
tuple back into the scalar contract's `info["node"]`.

### `BatchedVerifyResult`

`states` `(batch, *shape)`, `accepted`, `child_index`, `proposals_examined` — tuples, validated
node by node. `BatchedVerifyResult.from_nodes(results, ops)` builds one from a list of
`VerifyResult`.

---

## Rank-1 coordinates

`from specdiff.verifiers.rank1 import Rank1Frame, DEGENERATE_TOL`

```python
Rank1Frame.from_request(request, *, tol=None) -> Rank1Frame
```

| | |
| --- | --- |
| `.delta` | `\|\|mu_q - mu_p\|\| / sigma` — controls every acceptance probability in the paper |
| `.direction` | the unit vector `e` |
| `.tol` | degeneracy tolerance; defaults to `DEFAULT_DEGENERATE_TOL` (`1e-10`), not dtype-derived |
| `.degenerate` | `delta <= tol`, **not** `delta == 0` — see [why](writing-a-verifier.md#degeneracy) |
| `.project(state)` | `Y -> (S, Z_perp)`, eq. (10) |
| `.reconstruct(s, z_perp)` | `(S, Z_perp) -> Y`, eq. (11) |
| `.tau(level)` | `ln(level) / delta`, Appendix B.2. Raises `ZeroDivisionError` on a degenerate frame |

Set the module-level `DEGENERATE_TOL` to override the default globally.

---

## Testing

```python
check_exactness(
    verifier, *, delta=1.0, num_children=2, dim=8,
    num_samples=4000, alpha=0.01, seed=0, array_like=None,
) -> ExactnessReport
```

Runs a rule on a synthetic node `num_samples` times and KS-tests the projection of its output,
which follows `N(delta, 1)` for an exact verifier.

`delta=0.0` is supported and worth testing: the harness projects onto the direction it
constructed the node from, so the statistic stays meaningful where the mean displacement
vanishes. For a sweep over many `(delta, K)` cells, tighten `alpha` — more tests means more
chances for a correct rule to trip one.

`seed` controls every draw, including values consumed through `request.rng`, and makes reports
reproducible. Because this is a level-`alpha` hypothesis test, a correct verifier fails with
probability approximately `alpha`; retain the seed when investigating failures.

`ExactnessReport`: `delta`, `num_children`, `num_samples`, `ks_statistic`, `critical_value`,
`acceptance_rate`, `mean_examined`, `.passed`, `str()`.

---

## Backends

`ops.py` is the only module that touches NumPy or PyTorch.

```python
resolve_backend(reference) -> Backend      # picks NumPy or PyTorch from an example array
```

`Backend` is abstract with 17 methods: `zeros_stack`, `randn_stack`, `uniform`, `make_rng`,
`take`, `put`, `repeat_states`, `stack_states`, `scale_states`, `group_states`, `norm`, `dot`, `copy`,
`is_finite`, `is_floating`, `finfo_eps`, `allclose`. Concrete helpers: `numel`,
`check_state_dtype`.

State arrays are always stacks of shape `(num_nodes, *state_shape)`. Node and step indices are
plain Python ints; nothing framework-specific crosses the public API except the state arrays.

Module-level helpers: `default_state(dim)`, `standard_normal_cdf(x)`, `standard_normal_sf(x)` —
the last two without SciPy; RASS uses SciPy separately for its scalar coupling numerics.

See [models.md](models.md#adding-a-backend) for writing one.

---

## Subpackages

These modules are not imported by `import specdiff`, so the core keeps only its SciPy
dependency. Most need PyTorch.

| module | content |
| --- | --- |
| `specdiff.parallel` | `SplitVelocity(local_velocity, devices, build, build_args, state_shape, *, label_dim=0, max_nodes_per_device=512, min_nodes_per_device=1, cpu_affinity=None, meta_map=None)`: divides each velocity call between devices; `check_split(dispatch, x, t, labels)`; `shard_bounds(num_samples, rank, world)` |
| `specdiff.models` | `gaussian_mixture`, `edm`, `sd3`, `pixeldit`, `flux2`: each has a `build(...)` that returns a `Setting` (target, schedule, state shape, steps); the image models have `build_velocity(...)` for `SplitVelocity` workers. `toy_edm`, `toy_sd3`: closed-form stand-ins |
| `specdiff.generate` | the generation scripts `edm`, `sd3`, `pixeldit`, `flux2`, `gaussian_mixture` (each with `main(argv)`), the shared `common` and `flow` code, and `verifier_options` (`configured_verifier(rule, options)`, `parse_verifier_options(text)`) |
| `specdiff.metrics` | `fid`, `clip`, `coco_prompts` (each also a command) |
| `specdiff.timing` | `ForwardCounter`, `synchronize`, `memory_start`/`memory_result`, `standard_sample`, `summarize_trials`, `time_call`, `parse_method`; `timing.phases` (phase timers of a round); `timing.trials` (one-image wall-clock trials) |
| `specdiff.plotting` | `gaussian_mixture`, `heatmap`, `speedup` (each with a command line) |
| `specdiff.testing.rass_reference` | an independent reference for the RASS residual (no code shared with the verifier) |
| `specdiff.verifiers.rass` | `rank_weights(delta, K, policy)`, `save_rank_weights(path, ks)`, `preload_rank_weights(path)` |
