"""Instrumentation for the cache-policy ablation (results/ablation_parent_cache).

Logs every verified node with its image, step, tree level, branching K, delta and
outcome, on both acceptance paths of BatchedSpeculativeSampler:

* the one-transfer tree walk (``_accept_tree``, used with prefetch "nearest"):
  ``tree_decision`` is wrapped, and ``LoggedSampler._accept_tree`` assigns each
  logged node its image and step from the round's own ``committed`` counts;
* the level loop (``_accept``, used with prefetch "parent" and on zero-variance
  rounds): ``verify_transitions`` and ``plan_chain`` are wrapped in this process
  only, and delta is computed with ``ops.rank1_stats``, the statistic the tree
  walk passes to ``tree_decision``.

The library is not changed. The hooks read tensors the sampler already holds:
they use no random numbers and no target evaluations.
"""
from __future__ import annotations

import numpy as np

import specdiff.batched as batched
from specdiff import BatchedSpeculativeSampler, DraftTree, create_verifier

NODE_FIELDS = ("image", "step", "level", "K", "delta", "accepted", "fast")
ROUND_FIELDS = ("image", "start", "committed", "depth", "rejected", "lookahead")


class NodeLog:
    """Rows of NODE_FIELDS. ``offset`` maps a batch index to a global image id."""

    def __init__(self):
        self.rows, self.pending, self.offset = [], [], 0

    def add(self, index, step, level, k, delta, accepted, fast):
        self.rows.append((self.offset + int(index), int(step), int(level), int(k),
                          float(delta), bool(accepted), bool(fast)))

    def arrays(self):
        a = np.array(self.rows, dtype=np.float64).reshape(-1, len(NODE_FIELDS))
        return dict(image=a[:, 0].astype(np.int32), step=a[:, 1].astype(np.int16),
                    level=a[:, 2].astype(np.int16), K=a[:, 3].astype(np.int16),
                    delta=a[:, 4].astype(np.float32), accepted=a[:, 5].astype(bool),
                    fast=a[:, 6].astype(bool))


def _deltas(ops, proposal_mean, target_mean, children, sigmas):
    """delta per node, as in the tree walk; NaN on zero-variance nodes."""
    nodes = int(children.shape[0])
    sig = [float(s) if s > 0 else 1.0 for s in sigmas]
    stats, _, _ = ops.rank1_stats(proposal_mean.reshape(nodes, -1), target_mean.reshape(nodes, -1),
                                  children.reshape(nodes, int(children.shape[1]), -1), sig)
    return [d if s > 0 else float("nan") for d, s in zip(stats[:, 0].cpu().tolist(), sigmas)]


def install_level_loop_hooks(log: NodeLog):
    """Wrap the level loop's two verification entry points (this process only)."""
    if getattr(batched, "_cache_ablation_hooked", False):
        batched._cache_ablation_log = log
        return
    orig_vt, orig_pc = batched.verify_transitions, batched.plan_chain
    batched._cache_ablation_log = log

    def verify_transitions(verifier, request):
        res = orig_vt(verifier, request)
        lg = batched._cache_ablation_log
        d = _deltas(request.backend, request.proposal_mean, request.target_mean,
                    request.children, request.sigmas)
        k, level = int(request.children.shape[1]), request.info["level"]
        for j, (index, step) in enumerate(zip(request.indices_in_batch, request.steps)):
            lg.add(index, step, level, k, d[j], res.accepted[j], False)
        return res

    def plan_chain(verifier, levels, *, rng=None, backend=None):
        out = orig_pc(verifier, levels, rng=rng, backend=backend)
        lg = batched._cache_ablation_log
        used = levels[:len(out)]   # the level loop replays the plan up to its first rejection
        if used:
            ops = used[0].backend
            stack = ops.stack_states
            d = _deltas(ops, stack([lv.proposal_mean for lv in used]),
                        stack([lv.target_mean for lv in used]),
                        stack([lv.children for lv in used]).reshape(len(used), 1, -1),
                        [lv.sigma for lv in used])
            for lv, res, dj in zip(used, out, d):
                lg.add(lv.index_in_batch, lv.step, lv.info["level"], 1, dj, res.accepted, False)
        return out

    batched.verify_transitions, batched.plan_chain = verify_transitions, plan_chain
    batched._cache_ablation_hooked = True


def wrap_tree_decision(verifier, log: NodeLog):
    inner = verifier.tree_decision

    def tree_decision(delta, s_hats, draws, tol):
        out = inner(delta, s_hats, draws, tol)
        log.pending.append((len(s_hats), float(delta), out[0] is not None))
        return out
    verifier.tree_decision = tree_decision
    return verifier


class LoggedSampler(BatchedSpeculativeSampler):
    """Gives the tree walk's logged nodes their image, step and level."""

    node_log: NodeLog = None

    def _accept_tree(self, active, lookaheads, states, proposal_means, target_means,
                     has_mean, steps_done, current, ops, rng):
        log = self.node_log
        start = len(log.pending)
        out = super()._accept_tree(active, lookaheads, states, proposal_means, target_means,
                                   has_mean, steps_done, current, ops, rng)
        if out is None:
            if len(log.pending) != start:
                raise RuntimeError("tree walk fell back after deciding nodes")
            return out
        committed = out[0]
        entries, i = log.pending[start:], 0
        for r, index in enumerate(active):
            for level in range(1, committed[r] + 1):
                k, delta, accepted = entries[i]
                log.add(index, steps_done[index] + level - 1, level, k, delta, accepted, True)
                i += 1
        if i != len(entries):
            raise RuntimeError(f"tree walk logged {len(entries)} nodes, committed {i}")
        del log.pending[start:]
        return out


def build_method(rule_policy: str, k: int, depth: int):
    """Same trees and verifiers as ablation_rank_policy_edm.build_method."""
    rule, _, policy = rule_policy.partition("@")
    uniform = DraftTree.uniform(k, depth)
    tree = DraftTree.chain(uniform.budget) if rule == "rmc" else uniform
    verifier = create_verifier(rule, **({"rank_policy": policy} if policy else {}))
    return tree, verifier


def make_sampler(setting, proposal, rule_policy, k, depth, prefetch, evaluate_leaves, log):
    tree, verifier = build_method(rule_policy, k, depth)
    install_level_loop_hooks(log)
    if hasattr(verifier, "tree_decision"):
        wrap_tree_decision(verifier, log)
    sampler = LoggedSampler(setting.target, proposal, setting.schedule, tree, verifier,
                            num_steps=setting.num_steps, prefetch=prefetch,
                            evaluate_leaves=evaluate_leaves)
    sampler.node_log = log
    meta = dict(rule=rule_policy, topology="chain" if rule_policy.startswith("rmc") else "tree",
                K=k, L=depth, tree_size=tree.size, tree_depth=tree.depth,
                drafted_budget=tree.budget, prefetch=prefetch, evaluate_leaves=evaluate_leaves,
                verification_budget=tree.verification_budget(evaluate_leaves=evaluate_leaves))
    return sampler, meta


def round_rows(result, offset, lookahead_of):
    """ROUND_FIELDS rows from BatchedSamplingResult.rounds (record=True)."""
    rows, per_round = [], []
    for rec in result.rounds:
        for pos, i in enumerate(rec.active):
            rows.append((offset + i, rec.start_steps[pos], rec.committed[pos],
                         rec.accepted_depth[pos], rec.rejected[pos],
                         lookahead_of(rec.start_steps[pos])))
        per_round.append((len(rec.active), rec.drafted, rec.target_calls, rec.target_states_evaluated))
    return rows, per_round


def round_arrays(rows):
    a = np.array(rows, dtype=np.int64).reshape(-1, len(ROUND_FIELDS))
    return {f: a[:, j].astype(bool if f == "rejected" else np.int32)
            for j, f in enumerate(ROUND_FIELDS)}


def check_consistency(nodes, rounds, num_steps):
    """Every committed transition has one logged node, in step order per image."""
    order = np.lexsort((nodes["step"], nodes["image"]))
    img, step = nodes["image"][order], nodes["step"][order]
    for i in np.unique(rounds["image"]):
        s = step[img == i]
        if len(s) != num_steps or not np.array_equal(s, np.arange(num_steps)):
            raise RuntimeError(f"image {i}: {len(s)} logged nodes, steps not 0..{num_steps - 1}")
    if int(rounds["committed"].sum()) != len(nodes["step"]):
        raise RuntimeError("committed transitions and logged nodes differ")
