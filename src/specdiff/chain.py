"""Chain-level verification: rules that decide a whole chain at once.

The per-node contract of :mod:`specdiff.verify` walks a round from the root and
stops at the first rejection, which is all a *sample verification* rule needs.
Block verification (Sun et al. 2025; Soen et al. 2026, Algorithm 6) cannot be
written that way: it flips one coin per level and keeps the drafts up to the
**last** success, so the decision at level 1 depends on every level below it.

A chain rule therefore implements :meth:`ChainVerifier.verify_chain`, which sees
the whole chain -- every level's proposal mean, target mean, scale and drafted
child, all known once Phase 2 has run -- and returns how many drafts it keeps
and the residual state that replaces the first one it drops. The samplers turn
that into the per-level results the round loop already consumes
(:func:`plan_chain`), so committing, prefetching and NFE accounting are shared
with every other rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

from .types import VerifyRequest, VerifyResult

Array = Any


@dataclass(frozen=True)
class ChainVerifyRequest:
    """One chain, as consecutive single-proposal levels.

    ``levels[j]`` is the ordinary :class:`~specdiff.types.VerifyRequest` for
    level ``j + 1``: the parent's proposal and target means at that step and the
    one drafted child. Every level has ``sigma > 0``; :func:`plan_chain` splits
    the chain at deterministic steps before a rule sees it.
    """

    levels: Tuple[VerifyRequest, ...]
    rng: Any = None
    backend: Any = None

    @property
    def length(self) -> int:
        return len(self.levels)


@dataclass(frozen=True)
class ChainVerifyResult:
    """``accepted`` drafts kept, then ``state`` at level ``accepted + 1``.

    ``state`` is ``None`` exactly when the whole chain is accepted.
    """

    accepted: int
    state: Optional[Array] = None

    def __post_init__(self) -> None:
        if self.accepted < 0:
            raise ValueError("accepted must be non-negative")


class ChainVerifier:
    """Mixin for rules that verify a chain jointly. See the module docstring."""

    def verify_chain(self, request: ChainVerifyRequest) -> ChainVerifyResult:
        raise NotImplementedError


def chain_rule(verifier) -> bool:
    """Whether the sampler should hand this verifier whole chains."""
    return callable(getattr(verifier, "verify_chain", None))


def chain_nodes(tree, lookahead: int) -> List[int]:
    """Node ids along a chain, root first, ``lookahead + 1`` of them."""
    from .trees import ROOT

    nodes = [ROOT]
    for _ in range(lookahead):
        children = tree.children(nodes[-1])
        if len(children) != 1:
            raise ValueError("chain verification needs a K = 1 chain")
        nodes.append(children[0])
    return nodes


def plan_chain(verifier, levels: Sequence[VerifyRequest], *, rng=None, backend=None
               ) -> List[VerifyResult]:
    """Per-level results for one chain, ending at its first rejected level.

    Runs of stochastic levels go to ``verifier.verify_chain`` jointly. A
    deterministic level (``sigma == 0``) between them is resolved by
    :func:`~specdiff.verify.verify_transition`, exactly as for a per-node rule:
    it commits the target mean, and only continues if that *is* the draft. A
    run that is fully accepted ends in a state whose remaining drafts are still
    proposal draws given the committed prefix, so verifying the next run from
    there is again exact.
    """
    from .verify import verify_transition

    out: List[VerifyResult] = []
    i = 0
    while i < len(levels):
        if levels[i].sigma == 0.0:
            result = verify_transition(verifier, levels[i])
            out.append(result)
            if not result.accepted:
                return out
            i += 1
            continue
        end = i
        while end < len(levels) and levels[end].sigma > 0.0:
            end += 1
        run = levels[i:end]
        decided = verifier.verify_chain(
            ChainVerifyRequest(levels=tuple(run), rng=rng, backend=backend)
        )
        if decided.accepted > len(run):
            raise ValueError(
                f"{verifier.name} accepted {decided.accepted} drafts of a {len(run)}-level chain"
            )
        for level in run[:decided.accepted]:
            out.append(VerifyResult(state=level.child(0), accepted=True,
                                    child_index=0, proposals_examined=1))
        if decided.state is not None:
            if decided.accepted == len(run):
                raise ValueError(f"{verifier.name} returned a residual for a fully accepted chain")
            out.append(VerifyResult(state=decided.state, accepted=False,
                                    proposals_examined=1))
            return out
        if decided.accepted != len(run):
            raise ValueError(f"{verifier.name} rejected a level without returning its residual")
        i = end
    return out
