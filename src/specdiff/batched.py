"""Run Algorithm 3 over a batch of trajectories.

Within-round parallelism and image batching are independent. Combining them
requires explicit scheduling because trajectories can accept prefixes of
different lengths and advance to different steps.

This behavior has three consequences:

1.  ``sigma`` becomes per node. The nodes of one verification batch belong to
    different steps, so :class:`~specdiff.types.BatchedVerifyRequest` carries
    ``sigmas``, not ``sigma``.
2.  The live trajectories shrink as the round descends. A trajectory that
    rejects at level 1 takes no part in level 2. The sampler keeps only the
    active trajectories at each level,
    so verifiers do not require validity masks.
3.  Cost is no longer the mean. One target call serves every live trajectory,
    so the batch advances at the pace of its slowest member and the wall-clock
    speedup is ``N / iterations``, strictly below the mean of what the
    trajectories would achieve alone. :class:`BatchedSamplingResult` reports
    both values and occupancy to support batch-size selection.

Trajectory state is held in flat buffers indexed ``trajectory * tree.size + node``,
so the backend needs no gather beyond the stack indexing it already had.
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Tuple

from .chain import chain_nodes, chain_rule, plan_chain
from .kernels import NoiseSchedule, ProposalTransition, TargetTransition
from .ops import Backend, resolve_backend
from .target_reuse import ExactTargetMean, reusable_exact_target_mean
from .sampler import PREFETCH_MODES
from .trees import ROOT, DraftTree
from .types import (
    BatchedRoundRecord,
    BatchedSamplingResult,
    BatchedVerifyRequest,
    BatchedVerifyResult,
    VerifyRequest,
)
from .verify import CheckedVerifier, Verifier, verify_transitions

Array = Any


# ----------------------------------------------------------------------- sampler
class BatchedSpeculativeSampler:
    """Algorithm 3 run on ``batch_size`` independent trajectories at once.

    Uses the same components as :class:`~specdiff.sampler.SpeculativeSampler`,
    with two additional requirements:

    * the draft tree must be **level-uniform** (every node at a given depth has
      the same number of children), so that one level's candidates form a
      rectangular ``(batch, K, *shape)`` array;
    * the proposal must be level-uniform-safe in the same sense; any
      :class:`~specdiff.kernels.ProposalTransition` works unchanged, since the
      interface is the same one the single-image sampler uses.

    Verifiers need no changes because :meth:`Verifier.verify_batch` defaults to
    a loop over the nodes with :meth:`Verifier.verify`.

    Trajectories are independent, but they share an RNG stream, so a given
    trajectory is *not* bit-reproducible across different batch sizes. Its law
    is unaffected.

    ``prefetch`` and ``evaluate_leaves`` mean exactly what they mean on
    :class:`~specdiff.sampler.SpeculativeSampler` -- the two samplers resolve
    the same three cases against the same tree -- but here every case is
    decided per trajectory, because the trajectories of one batch end the
    round at different nodes and reject at different depths.
    """

    def __init__(
        self,
        target: TargetTransition,
        proposal: ProposalTransition,
        schedule: NoiseSchedule,
        tree: DraftTree,
        verifier: Verifier,
        *,
        num_steps: int,
        check_contract: bool = False,
        keep_trajectories: bool = False,
        prefetch: str = "nearest",
        evaluate_leaves: bool = False,
        backend: Optional[Backend] = None,
    ) -> None:
        if num_steps < 1:
            raise ValueError("num_steps must be >= 1")
        if prefetch not in PREFETCH_MODES:
            raise ValueError(
                f"prefetch must be one of {sorted(PREFETCH_MODES)}; got {prefetch!r}. "
                'Use "nearest" for the freshest drift at the committed step, '
                '"parent" for the verified parent\'s, or "none" to re-evaluate '
                "the root."
            )
        if not tree.is_level_uniform():
            raise ValueError(
                f"{tree} is not level-uniform, so its candidates cannot form a rectangular "
                "batch. Use DraftTree.uniform / from_widths, or the single-trajectory sampler."
            )
        verifier.check_topology(tree)
        self.target = target
        self.proposal = proposal
        self.schedule = schedule
        self.tree = tree
        self.verifier = CheckedVerifier(verifier) if check_contract else verifier
        self.num_steps = int(num_steps)
        self.keep_trajectories = keep_trajectories
        self.prefetch = prefetch
        self.evaluate_leaves = bool(evaluate_leaves)
        self._check_root_mean = bool(check_contract)
        # batch index -> that image's root target mean, carried from the previous
        # round's committed leaf, or supplied by proposal initialization.
        self._exact_root_means: dict = {}
        self._evaluated_cache: dict = {}
        self._backend = backend

    # ------------------------------------------------------------------ public
    def sample(
        self,
        init: Array,
        *,
        rng: Any = None,
        record: bool = True,
        on_round: Optional[Callable[[int, int], None]] = None,
    ) -> BatchedSamplingResult:
        """Run from ``init`` of shape ``(batch, *state_shape)``.

        ``on_round`` is called after every round with ``(steps_taken, steps_total)``
        -- committed steps summed over the batch, against ``batch * num_steps``.
        It is a progress hook only: rounds commit different numbers of steps per
        trajectory, so the ratio advances unevenly but monotonically.
        """
        ops = self._backend or resolve_backend(init)
        ops.check_state_dtype(init, "init")
        batch = int(init.shape[0])
        N = self.num_steps
        size = self.tree.size

        self.target.reset_stats()
        self.proposal.configure_backend(ops)
        self.proposal.reset(batch)
        self.proposal.configure_prefetch(self.prefetch)
        self.verifier.reset()
        self._exact_root_means = {}

        current = ops.copy(init)
        steps_done = [0] * batch
        rounds_per_traj = [0] * batch
        trajectories = None
        if self.keep_trajectories:
            trajectories = ops.zeros_stack(batch * (N + 1), init[0])
            ops.put(trajectories, [i * (N + 1) for i in range(batch)], current)

        records: List[BatchedRoundRecord] = []
        drafted_total = 0
        iteration = 0

        while any(n < N for n in steps_done):
            round_calls_before = self.target.num_calls
            round_states_before = self.target.num_states
            active = [i for i in range(batch) if steps_done[i] < N]
            lookaheads = [min(self.tree.depth, N - steps_done[i]) for i in active]
            roots = ops.take(current, active)

            states = ops.zeros_stack(len(active) * size, init[0])
            proposal_means = ops.zeros_stack(len(active) * size, init[0])
            ops.put(states, [r * size + ROOT for r in range(len(active))], roots)

            self.proposal.on_round_start(active, [steps_done[i] for i in active], roots)
            for cached_root in self.proposal.exact_target_means():
                i = cached_root.index_in_batch
                if i in active and reusable_exact_target_mean(
                    cached_root, target=self.target, index_in_batch=i,
                    step=steps_done[i], state=current[i], ops=ops,
                ) is not None:
                    self._exact_root_means[i] = cached_root

            drafted = None
            if self._lean_draft_ok(active, ops):
                drafted = self._draft_lean(active, lookaheads, states, proposal_means,
                                           steps_done, ops, rng)
            if drafted is None:
                drafted = self._draft(
                    active, lookaheads, states, proposal_means, steps_done, ops, rng,
                )
            verification_calls_before = self.target.num_calls
            verification_states_before = self.target.num_states
            target_means, verified, has_mean, reused_count = self._verify(
                active, lookaheads, states, steps_done, ops
            )
            verification_target_calls = self.target.num_calls - verification_calls_before
            verification_target_states = self.target.num_states - verification_states_before
            fast = None
            if self._tree_fast_ok(trajectories, ops):
                fast = self._accept_tree(
                    active, lookaheads, states, proposal_means, target_means,
                    has_mean, steps_done, current, ops, rng,
                )
            if fast is not None:
                committed, accepted_depth, rejected = fast
            else:
                committed, accepted_depth, rejected = self._accept(
                    active,
                    lookaheads,
                    states,
                    proposal_means,
                    target_means,
                    has_mean,
                    steps_done,
                    trajectories,
                    current,
                    ops,
                    rng,
                )

            round_target_calls = self.target.num_calls - round_calls_before
            round_target_states = self.target.num_states - round_states_before
            proposal_target_calls = round_target_calls - verification_target_calls
            proposal_target_states = round_target_states - verification_target_states
            record_ = BatchedRoundRecord(
                iteration=iteration,
                active=tuple(active),
                start_steps=tuple(steps_done[i] for i in active),
                committed=tuple(committed),
                drafted=drafted,
                verified=verified,
                accepted_depth=tuple(accepted_depth),
                rejected=tuple(rejected),
                proposal_target_calls=proposal_target_calls,
                proposal_target_states_evaluated=proposal_target_states,
                verification_target_calls=verification_target_calls,
                verification_target_states_evaluated=verification_target_states,
                verification_target_means_reused=reused_count,
                target_calls=round_target_calls,
                target_states_evaluated=round_target_states,
            )
            for pos, i in enumerate(active):
                if committed[pos] < 1:
                    raise RuntimeError("a trajectory committed no state; would not terminate")
                steps_done[i] += committed[pos]
                rounds_per_traj[i] += 1
            drafted_total += drafted
            if record:
                records.append(record_)
            iteration += 1
            if on_round is not None:
                on_round(sum(steps_done), batch * N)

        grouped = None
        if trajectories is not None:
            grouped = ops.group_states(trajectories, N + 1)

        return BatchedSamplingResult(
            samples=current,
            trajectories=grouped,
            rounds=tuple(records),
            num_steps=N,
            batch_size=batch,
            target_calls=self.target.num_calls,
            target_states_evaluated=self.target.num_states,
            drafted_states=drafted_total,
            rounds_per_trajectory=tuple(rounds_per_traj),
            target_calls_per_trajectory=tuple(self.target.calls_per_image[i] for i in range(batch)),
            target_states_per_trajectory=tuple(self.target.states_per_image[i] for i in range(batch)),
        )

    # ------------------------------------------------------------ phase 1
    def _lean_draft_ok(self, active, ops) -> bool:
        """Lean drafting needs a delayed-drift proposal over an affine churn target."""
        from .kernels import DelayedDriftProposal
        return (len(active) <= 4
                and type(self.proposal) is DelayedDriftProposal
                and hasattr(self.target, "_coefficients") and hasattr(self.target, "step_offset")
                and hasattr(ops, "_torch"))

    def _host_coefficients(self, ref):
        """Host copies of the target's per-step (a, b) with mean = a x + b v (one transfer)."""
        torch = self.proposal._backend._torch if self.proposal._backend else None
        wide = ref.dtype if ref.dtype.is_floating_point and ref.element_size() >= 4 else None
        import torch as _t
        wide = _t.promote_types(ref.dtype, _t.float32)
        key = (id(self.target), str(ref.device), wide)
        cache = getattr(self, "_coef_cache", {})
        if key not in cache:
            tab = self.target._coefficients(ref.device, wide)
            cache[key] = (tab["a"].cpu().tolist(), tab["b"].cpu().tolist())
            self._coef_cache = cache
        return cache[key]

    def _draft_lean(self, active, lookaheads, states, proposal_means, steps_done, ops, rng):
        """Phase 1 with a handful of tensor ops per level.

        Same transitions as :meth:`_draft`: the root's proposal mean comes from the
        proposal itself (so exact-root reuse still applies); every deeper parent's
        mean is the delayed-drift kernel ``a_s x + b_s v`` with the target's own
        per-step coefficients and the image's frozen velocity ``v``; children are
        that mean plus ``sigma_s`` times fresh Gaussian noise, in tree order.
        """
        torch = ops._torch
        tree, size = self.tree, self.tree.size
        a_tab, b_tab = self._host_coefficients(states)
        offset = self.target.step_offset
        drift = self.proposal._delayed_drift
        drafted = 0
        bounds = [0]
        for level in range(tree.depth + 1):
            bounds.append(bounds[-1] + len(tree.layer(level)))
        for r, lookahead in enumerate(lookaheads):
            image, n, base = active[r], steps_done[active[r]], r * size
            v = drift[image]
            for level in range(1, lookahead + 1):
                lo, hi = base + bounds[level - 1], base + bounds[level]       # parents
                clo, chi = base + bounds[level], base + bounds[level + 1]     # children
                step = n + level - 1
                if level == 1:
                    means = self.proposal.means([image], states[lo:hi], [step])
                else:
                    a, b = a_tab[step + offset], b_tab[step + offset]
                    means = torch.add(v * b, states[lo:hi], alpha=a).to(states.dtype)
                proposal_means[lo:hi] = means
                k = tree.width_at(level - 1)
                kids = chi - clo
                noise = torch.randn((kids, *states.shape[1:]), dtype=states.dtype,
                                    device=states.device, generator=rng)
                sigma = self.schedule(step)
                rep = means if k == 1 else torch.repeat_interleave(means, k, dim=0)
                states[clo:chi] = torch.add(rep, noise, alpha=sigma)
                drafted += kids
        return drafted

    def _draft(
        self, active, lookaheads, states, proposal_means, steps_done, ops, rng
    ) -> int:
        size = self.tree.size
        drafted = 0
        for level in range(1, self.tree.depth + 1):
            live = [r for r, la in enumerate(lookaheads) if la >= level]
            if not live:
                break
            parents = [u for u in self.tree.layer(level - 1) if self.tree.children(u)]
            if not parents:
                break

            parent_ids = [r * size + u for r in live for u in parents]
            parent_indices = [active[r] for r in live for _ in parents]
            parent_steps = [steps_done[active[r]] + level - 1 for r in live for _ in parents]

            means = self.proposal.means(parent_indices, ops.take(states, parent_ids), parent_steps)
            ops.put(proposal_means, parent_ids, means)

            counts = [len(self.tree.children(u)) for _ in live for u in parents]
            child_ids = [
                r * size + v for r in live for u in parents for v in self.tree.children(u)
            ]
            # sigma is per parent node, and a child inherits its parent's scale
            sigmas = [self.schedule(s) for s in parent_steps]
            noise = ops.randn_stack(len(child_ids), states[0], rng)
            scaled = ops.scale_states(noise, [s for s, c in zip(sigmas, counts) for _ in range(c)])
            ops.put(states, child_ids, ops.repeat_states(means, counts) + scaled)
            drafted += len(child_ids)
        return drafted

    # ------------------------------------------------------------ phase 2
    def _evaluated_nodes(self, lookahead: int):
        """Nodes of ``T|_{L_n}`` whose target mean this round computes.

        Without ``evaluate_leaves`` that is the internal nodes alone: leaves are
        never parents, so nothing needs their mean to be *verified* (eq. 26,
        ``|I| = B / K``). With it, the leaf level joins the batch -- not to
        verify anything, but so ``prefetch="nearest"`` has an exact drift to
        carry when a round accepts every level. Costs ``K^L`` extra nodes; see
        :meth:`DraftTree.verification_budget`.

        Cached on the lookahead, because a round asks once per live trajectory and the
        answer depends on nothing else.
        """
        cached = self._evaluated_cache.get(lookahead)
        if cached is None:
            if self.evaluate_leaves:
                nodes = tuple(u for u in range(self.tree.size)
                              if self.tree.depth_of(u) <= lookahead)
            else:
                nodes = tuple(u for u in self.tree.internal_nodes
                              if self.tree.depth_of(u) < lookahead)
            cached = (nodes, frozenset(nodes))
            self._evaluated_cache[lookahead] = cached
        return cached

    def _verify(self, active, lookaheads, states, steps_done, ops):
        """Assemble exact final target means from reused and freshly evaluated nodes."""

        size = self.tree.size
        ids, steps, indices_in_batch = [], [], []
        reused_ids, reused_steps, reused_indices, reused_values = [], [], [], []
        has_mean = []
        for r, lookahead in enumerate(lookaheads):
            known_root = self._exact_root_means.pop(active[r], None)
            nodes, _ = self._evaluated_nodes(lookahead)
            nodes = tuple(u for u in nodes
                          if steps_done[active[r]] + self.tree.depth_of(u) < self.num_steps)
            has_mean.append(frozenset(nodes))
            for u in nodes:
                flat_id = r * size + u
                step = steps_done[active[r]] + self.tree.depth_of(u)
                value = None
                if u == ROOT and known_root is not None:
                    value = reusable_exact_target_mean(
                        known_root, target=self.target, index_in_batch=active[r],
                        step=step, state=states[flat_id], ops=ops,
                    )
                if value is None:
                    ids.append(flat_id)
                    steps.append(step)
                    indices_in_batch.append(active[r])
                else:
                    reused_ids.append(flat_id)
                    reused_steps.append(step)
                    reused_indices.append(active[r])
                    reused_values.append(value)

        buffer = ops.zeros_stack(len(active) * size, states[0])
        if reused_ids:
            ops.put(buffer, reused_ids, ops.stack_states(reused_values))
        if ids:
            means = self.target(tuple(indices_in_batch), ops.take(states, ids), tuple(steps))
            ops.put(buffer, ids, means)
        if self._check_root_mean and reused_ids:
            self._verify_exact_cached(
                ops, states, buffer, tuple(reused_ids),
                tuple(reused_indices), tuple(reused_steps),
            )
        return buffer, len(ids), has_mean, len(reused_ids)

    def _verify_exact_cached(
        self, ops, states, target_means, ids, indices, steps
    ) -> None:
        """Validate all reused target means in one unaccounted debug batch."""

        fresh = self.target.means(indices, ops.take(states, ids), steps)
        for j, flat_id in enumerate(ids):
            if not ops.allclose(fresh[j], target_means[flat_id]):
                raise ValueError(
                    "a reused target mean does not match a fresh evaluation "
                    f"for flat node {flat_id}, image {indices[j]}, step {steps[j]}"
                )

    # ------------------------------------------------------------ phase 3
    def _tree_fast_ok(self, trajectories, ops) -> bool:
        """Whether the one-transfer acceptance walk applies (else the level loop runs)."""
        v = self.verifier
        return (trajectories is None
                and self.prefetch in ("nearest", "none")
                and hasattr(ops, "rank1_stats")
                and hasattr(v, "tree_decision")
                and all(v.tree_uniforms(self.tree.width_at(l)) is not None
                        for l in range(self.tree.depth)))

    def _accept_tree(self, active, lookaheads, states, proposal_means, target_means,
                     has_mean, steps_done, current, ops, rng):
        """Phase 3 for the whole tree with one host transfer per round.

        The level loop (:meth:`_accept`) projects, transfers and commits once per
        level. Here the rank-1 statistics of *every* internal node of the live
        trees, and every node's uniforms, are computed on the device in a few
        batched calls and transferred once; the tree is then walked on the host
        with the verifier's scalar rule (``tree_decision``), and only the
        committed states are materialised. Each node's decision depends on its
        own children and its own uniforms alone, so the coupling -- and hence the
        sampled law -- is the level loop's; only the order in which uniforms are
        drawn differs. Returns None (caller falls back) on a zero-variance step.
        """
        torch = ops._torch
        size = self.tree.size
        tree = self.tree
        # entries: one per (trajectory, internal node) with depth < lookahead
        groups = {}           # K -> lists
        where = {}            # (r, u) -> (K, index in group)
        for r, lookahead in enumerate(lookaheads):
            n = steps_done[active[r]]
            for level in range(1, lookahead + 1):
                parents = [u for u in tree.layer(level - 1) if tree.children(u)]
                sigma = self.schedule(n + level - 1)
                if sigma <= 0.0:
                    return None
                for u in parents:
                    kids = tree.children(u)
                    g = groups.setdefault(len(kids), {"parent": [], "child": [], "sigma": []})
                    where[(r, u)] = (len(kids), len(g["parent"]))
                    g["parent"].append(r * size + u)
                    g["child"].extend(r * size + v for v in kids)
                    g["sigma"].append(sigma)
        stats_parts, frames, layout = [], {}, []
        for K, g in groups.items():
            ch = ops.group_states(ops.take(states, g["child"]), K)
            stats, direction, sigma_t = ops.rank1_stats(
                ops.take(proposal_means, g["parent"]), ops.take(target_means, g["parent"]),
                ch, g["sigma"])
            frames[K] = (ch, direction, sigma_t)
            stats_parts.append(stats.reshape(-1))
            layout.append((K, len(g["parent"])))
        total_entries = sum(len(g["parent"]) for g in groups.values())
        width = max(self.verifier.tree_uniforms(K) for K in groups)
        draw_device = states.device if rng is None else rng.device
        u = torch.rand((total_entries, width), generator=rng, device=draw_device)
        flat = torch.cat([*stats_parts, u.to(stats_parts[0].device, torch.float64).reshape(-1)]).cpu().tolist()
        table, offset = {}, 0
        for K, count in layout:
            table[K] = [flat[offset + i * (1 + K): offset + (i + 1) * (1 + K)] for i in range(count)]
            offset += count * (1 + K)
        uni = [flat[offset + i * width: offset + (i + 1) * width] for i in range(total_entries)]
        base, acc = {}, 0
        for K, count in layout:
            base[K] = acc
            acc += count

        from .verifiers.dgrs import _degenerate_tol
        tol = _degenerate_tol()
        R = len(active)
        committed, accepted_depth, rejected = [0] * R, [0] * R, [False] * R
        cursor, last_parent = [ROOT] * R, [ROOT] * R
        finals = []
        for r in range(R):
            final = None
            for level in range(1, lookaheads[r] + 1):
                K, i = where[(r, cursor[r])]
                entry = table[K][i]
                k, j, shift = self.verifier.tree_decision(entry[0], entry[1:], uni[base[K] + i], tol)
                committed[r] += 1
                last_parent[r] = cursor[r]
                if k is not None:
                    accepted_depth[r] += 1
                    cursor[r] = tree.children(cursor[r])[k]
                    final = ("node", r * size + cursor[r])
                else:
                    rejected[r] = True
                    final = ("resid", K, i, j, shift)
                    break
            finals.append(final)
        out = []
        for r, final in enumerate(finals):
            if final[0] == "node":
                out.append(states[final[1]])
            else:
                _, K, i, j, shift = final
                ch, direction, sigma_t = frames[K]
                sig = sigma_t if isinstance(sigma_t, float) else sigma_t[i, 0]
                state = (ch[i, j].to(direction.dtype).reshape(-1) + (shift * sig) * direction[i])
                out.append(state.reshape(ch.shape[2:]).to(ch.dtype))
        last_state = out
        ops.put(current, [active[r] for r in range(R)], ops.stack_states(out))
        if self.prefetch == "nearest":
            self._carry_nearest(active, states, target_means, has_mean, cursor,
                                last_parent, last_state, committed, rejected,
                                steps_done, ops)
        return committed, accepted_depth, rejected

    def _accept(
        self,
        active,
        lookaheads,
        states,
        proposal_means,
        target_means,
        has_mean,
        steps_done,
        trajectories,
        current,
        ops,
        rng,
    ) -> Tuple[List[int], List[int], List[bool]]:
        size = self.tree.size
        N = self.num_steps
        cursor = {r: ROOT for r in range(len(active))}
        alive = list(range(len(active)))
        committed = [0] * len(active)
        accepted_depth = [0] * len(active)
        rejected = [False] * len(active)
        # Under "nearest" the hand-over is deferred to the end of the round, so
        # each trajectory remembers where it last committed and from which parent.
        last_parent = [ROOT] * len(active)
        last_state = [None] * len(active)
        # A chain rule decides each trajectory's whole chain up front, from the means
        # Phase 2 already holds; the level loop below then replays the plans.
        plans = None
        if chain_rule(self.verifier):
            plans = [self._plan_chain(r, active, lookaheads, states, proposal_means,
                                      target_means, steps_done, ops, rng)
                     for r in range(len(active))]

        for level in range(1, self.tree.depth + 1):
            live = [r for r in alive if lookaheads[r] >= level]
            if not live:
                break
            width = self.tree.width_at(level - 1)
            parent_ids = [r * size + cursor[r] for r in live]
            child_ids = [
                r * size + v for r in live for v in self.tree.children(cursor[r])
            ]
            steps = [steps_done[active[r]] + level - 1 for r in live]

            request = BatchedVerifyRequest(
                steps=tuple(steps),
                indices_in_batch=tuple(active[r] for r in live),
                proposal_mean=ops.take(proposal_means, parent_ids),
                target_mean=ops.take(target_means, parent_ids),
                sigmas=tuple(self.schedule(s) for s in steps),
                children=ops.group_states(ops.take(states, child_ids), width),
                parent_state=ops.take(states, parent_ids),
                rng=rng,
                backend=ops,
                # the trajectories sit at different tree nodes, so the node is a tuple here;
                # BatchedVerifyRequest.node() turns it back into info["node"].
                info={"level": level, "nodes": tuple(cursor[r] for r in live)},
            )
            result: BatchedVerifyResult = (
                BatchedVerifyResult.from_nodes([plans[r][level - 1] for r in live], ops)
                if plans is not None else verify_transitions(self.verifier, request)
            )

            # commit one state per live trajectory
            ops.put(current, [active[r] for r in live], result.states)
            if trajectories is not None:
                ops.put(
                    trajectories,
                    [active[r] * (N + 1) + steps_done[active[r]] + level for r in live],
                    result.states,
                )
            if self.prefetch == "parent":
                # This parent's target mean was paid for in Phase 2 and is the
                # freshest drift in existence -- but it was computed at step
                # n + level - 1 from the parent, while the next round starts at
                # the committed child. Handed over whether or not the child was
                # accepted: the evaluation was made either way, and on a level-1
                # rejection it is the only drift the next round will have.
                self.proposal.on_verified(
                    request.indices_in_batch, steps, request.parent_state,
                    request.target_mean,
                )
            elif self.prefetch == "nearest":
                # Defer: a drift evaluated *at* the committed step only becomes
                # selectable once the round has stopped descending. See
                # `_carry_nearest`.
                for j, r in enumerate(live):
                    last_parent[r] = cursor[r]
                    last_state[r] = result.states[j]

            for j, r in enumerate(live):
                committed[r] += 1
                if result.accepted[j]:
                    accepted_depth[r] += 1
                    cursor[r] = self.tree.children(cursor[r])[result.child_index[j]]
                else:
                    rejected[r] = True
            # Drop the trajectories that just rejected, in one pass. Removing them
            # individually inside the loop above is a list scan per rejection,
            # i.e. quadratic in batch size on the round where most trajectories
            # reject -- which is the common one. Order is preserved, and `live`
            # must keep its ascending order because it indexes the request's nodes.
            alive = [r for r in alive if not rejected[r]]

        if self.prefetch == "nearest":
            self._carry_nearest(active, states, target_means, has_mean, cursor,
                                last_parent, last_state, committed, rejected,
                                steps_done, ops)
        return committed, accepted_depth, rejected

    def _plan_chain(self, r, active, lookaheads, states, proposal_means, target_means,
                    steps_done, ops, rng):
        """One trajectory's per-level results under a chain rule; see :mod:`specdiff.chain`."""
        size = self.tree.size
        nodes = chain_nodes(self.tree, lookaheads[r])
        levels = []
        for level in range(1, lookaheads[r] + 1):
            parent, child = r * size + nodes[level - 1], r * size + nodes[level]
            step = steps_done[active[r]] + level - 1
            levels.append(VerifyRequest(
                step=step,
                proposal_mean=proposal_means[parent],
                target_mean=target_means[parent],
                sigma=self.schedule(step),
                children=ops.take(states, [child]),
                parent_state=states[parent],
                index_in_batch=active[r],
                rng=rng,
                backend=ops,
                info={"level": level, "node": nodes[level - 1]},
            ))
        return plan_chain(self.verifier, levels, rng=rng, backend=ops)

    def _carry_nearest(self, active, states, target_means, has_mean, terminal,
                       last_parent, last_state, committed, rejected, steps_done, ops):
        """Hand every live trajectory the freshest drift available at its committed step.

        The batched mirror of :meth:`SpeculativeSampler._prefetch_nearest`: the
        same three cases, resolved independently per trajectory because the
        trajectories end the round at different nodes and different depths. All
        candidate drifts were evaluated in Phase 2, so this adds no target
        evaluations -- and all trajectories are handed over in one call, so the
        proposal sees one update per round rather than one per trajectory.
        """
        size = self.tree.size
        indices, steps, chosen = [], [], []
        # Case-2 trajectories pick among verified siblings by distance; the
        # distances of every such trajectory are reduced in one batched call below, so a round
        # costs one host transfer here rather than one per sibling.
        nearest: List[Tuple[int, List[int]]] = []  # (position in `chosen`, candidate nodes)
        for r in range(len(active)):
            if not committed[r] or steps_done[active[r]] + committed[r] >= self.num_steps:
                continue
            n = steps_done[active[r]]
            parent = last_parent[r]
            depth = self.tree.depth_of(parent) + 1
            node = terminal[r]

            if not rejected[r] and node in has_mean[r]:
                # Case 1: full acceptance, and the committed leaf's own drift was
                # computed in Phase 2. It is exact at the next root -- same state,
                # same step -- so record it and let that trajectory drop its root from
                # the next batch.
                pick, step = node, n + self.tree.depth_of(node)
                # `states` and `target_means` are allocated afresh every round and
                # never written after Phase 2, so views are safe to carry.
                self._exact_root_means[active[r]] = ExactTargetMean(
                    target=self.target,
                    index_in_batch=active[r],
                    step=step,
                    state=states[r * size + pick],
                    mean=target_means[r * size + pick],
                )
            else:
                usable = [v for v in self.tree.children(parent) if v in has_mean[r]]
                if rejected[r] and usable:
                    # Case 2: the committed state is a residual draw, not a
                    # drafted node, so no exact drift exists. Its siblings do sit
                    # at the same step and were verified in Phase 2; carry the
                    # nearest one's. The residual is drawn close to the drafts by
                    # construction, which is what makes this a useful proxy.
                    pick, step = usable[0], n + depth
                    if len(usable) > 1:
                        nearest.append((len(chosen), [r * size + v for v in usable]))
                else:
                    # Case 3: rejection at the last level (siblings are leaves
                    # and were not evaluated), or anything else unavailable --
                    # the parent's, one step stale.
                    pick, step = parent, n + depth - 1
            indices.append(active[r])
            steps.append(step)
            chosen.append(r * size + pick)

        if nearest:
            candidate_ids = [v for _, ids in nearest for v in ids]
            references = ops.stack_states([
                last_state[flat_id // size] for _, ids in nearest for flat_id in ids
            ])
            distances = ops.state_norms(ops.take(states, candidate_ids) - references)
            offset = 0
            for position, ids in nearest:
                block = distances[offset:offset + len(ids)]
                offset += len(ids)
                # First minimum wins, as the sequential scan did.
                best = min(range(len(ids)), key=lambda i: (block[i], i))
                chosen[position] = ids[best]

        if indices:
            self.proposal.on_verified(
                tuple(indices), tuple(steps), ops.take(states, chosen),
                ops.take(target_means, chosen),
            )
