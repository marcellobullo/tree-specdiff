"""Verification rules and the coordinates they share.

:mod:`~specdiff.verifiers.rank1` holds the rank-1 reduction of eqs. (8)-(11),
which belongs to the template rather than to any one rule.
:mod:`~specdiff.verifiers.rmc` is Algorithm 1 and :mod:`~specdiff.verifiers.dgrs`
is Algorithm 2. :mod:`~specdiff.verifiers.rass` implements RASS list coupling.
:mod:`~specdiff.verifiers.block` holds Soen et al.'s block verification.
Importing this package registers ``"rmc"``, ``"d-grs"``, ``"rass"`` and
``"block"``.
"""

from __future__ import annotations

from .block import BlockVerification
from .dgrs import GreedyRejectionSampling
from .rass import RankSelectionCoupling
from .rank1 import DEGENERATE_TOL, Rank1Frame
from .rmc import ReflectionMaximalCoupling

__all__ = [
    "Rank1Frame",
    "DEGENERATE_TOL",
    "ReflectionMaximalCoupling",
    "GreedyRejectionSampling",
    "RankSelectionCoupling",
    "BlockVerification",
]
