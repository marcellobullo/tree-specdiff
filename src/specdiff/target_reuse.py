"""Exact reuse of target means across sampler rounds.

A sampler may skip a target evaluation only when it already holds the exact
value for the same target, image, step and state. Under ``prefetch="nearest"``
with ``evaluate_leaves``, the committed leaf's target mean is the next root's
mean, so the next round reuses it instead of evaluating the root again.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from .kernels import TargetTransition
    from .ops import Backend

Array = Any


@dataclass(frozen=True)
class ExactTargetMean:
    """One exact target value carried across sampler rounds."""

    target: "TargetTransition"
    index_in_batch: int
    step: int
    state: Array
    mean: Array


def reusable_exact_target_mean(
    cache: Optional[ExactTargetMean],
    *,
    target: "TargetTransition",
    index_in_batch: int,
    step: int,
    state: Array,
    ops: "Backend",
) -> Optional[Array]:
    """Return a cross-round target value only when its full identity matches."""

    if (
        cache is None
        or cache.target is not target
        or cache.index_in_batch != index_in_batch
        or cache.step != step
    ):
        return None
    same = ops.equal_states(
        ops.stack_states([cache.state]), ops.stack_states([state])
    )
    return cache.mean if same[0] else None
