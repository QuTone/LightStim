"""Per-shot complementary gap information."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..decoder_backend import SectorResult


@dataclass(frozen=True)
class GapResult:
    """Aligned arrays for a single binary logical target.

    For valid rows, gap is the separation of minimum sector costs in natural
    log units, or a certified lower bound when exact is false. Exactness
    concerns the compiled model, including any weight discretization by
    the solver. Near ties may change sector. Ignore gap and preferred_sector on
    invalid rows. An exact tie has a valid zero gap and favors sector zero.
    """

    gap: np.ndarray
    valid: np.ndarray
    exact: np.ndarray
    preferred_sector: np.ndarray

    @property
    def values(self) -> np.ndarray:
        """The confidence score in natural log units."""
        return self.gap


def compute_gap(sectors: SectorResult) -> GapResult:
    """Compare intervals, retaining exact ties and only certified separations.

    If sector 0 wins, its worst cost is below the best possible cost of
    sector 1. The difference of those endpoints is a lower bound on the
    gap. The reverse case is symmetric. Touching, non-point intervals do
    not prove a winner.
    """
    n = len(sectors.lower)
    gap = np.zeros(n, dtype=np.float64)
    preferred = np.zeros(n, dtype=np.uint8)
    valid = np.zeros(n, dtype=bool)
    exact = np.zeros(n, dtype=bool)
    # Do not subtract unavailable infinities or propagate them into a score.
    ids = np.flatnonzero(sectors.feasible.all(axis=1))
    lo, hi = sectors.lower[ids], sectors.upper[ids]
    solved = sectors.exact[ids].all(axis=1)
    # Compare only the endpoints proving separation. A large opposite
    # endpoint must not hide a small but certified gap.
    first = hi[:, 0] < lo[:, 1]
    a = np.where(first, hi[:, 0], hi[:, 1])
    b = np.where(first, lo[:, 1], lo[:, 0])
    with np.errstate(over="ignore"):
        delta = b - a
        tol = 8 * np.spacing(np.maximum(1.0, np.maximum(np.abs(a), np.abs(b))))
    separated = (delta > tol) & np.isfinite(delta)
    valid[ids] = (solved | separated) & np.isfinite(delta)
    exact[ids] = solved & valid[ids]
    preferred[ids] = separated & ~first
    gap[ids] = np.where(separated, delta, 0.0)
    if sectors.gap_decimals is not None:
        # Never round a certified lower bound upwards.
        gap[exact] = np.round(gap[exact], sectors.gap_decimals)
    return GapResult(gap, valid, exact, preferred)
