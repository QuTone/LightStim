"""Per-shot complementary gap information."""

from dataclasses import dataclass

import numpy as np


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
