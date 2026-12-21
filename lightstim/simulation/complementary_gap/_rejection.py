"""Threshold decisions on complementary gap outputs."""

from collections.abc import Callable
from dataclasses import dataclass, field
from math import isfinite
from numbers import Real

import numpy as np
import stim

from ._model import ComplementaryGap
from ._result import GapResult


@dataclass(frozen=True)
class GapRejection:
    """Keep valid gaps at or above an inclusive threshold in natural log units.

    By default a certified lower bound suffices if it meets the threshold.
    Set require_exact to reject all inexact results. Invalid rows are always
    rejected, including at threshold zero. Omit the rule to disable selection.
    """

    minimum_gap: float
    gap: ComplementaryGap = field(default_factory=ComplementaryGap)
    require_exact: bool = False

    def __post_init__(self):
        value = self.minimum_gap
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("minimum_gap must be a finite real number")
        try:
            value = float(value)
        except OverflowError as exc:
            raise ValueError("minimum_gap must fit in a finite float") from exc
        if not isfinite(value) or value < 0:
            raise ValueError("minimum_gap must be finite and non-negative")
        object.__setattr__(self, "minimum_gap", value)
        if not isinstance(self.gap, ComplementaryGap):
            raise TypeError("gap must be a ComplementaryGap")
        if not isinstance(self.require_exact, bool):
            raise TypeError("require_exact must be a bool")

    def keep(self, result: GapResult) -> np.ndarray:
        """Apply the same rule to a saved batch without decoding again."""
        # Retain threshold precision when reloading a single-precision batch.
        values = np.asarray(result.gap, dtype=np.float64)
        for flags in (result.valid, result.exact):
            if values.ndim != 1 or flags.shape != values.shape or flags.dtype.kind != "b":
                raise ValueError("Expected one boolean validity and exactness flag per gap")
        keep = result.valid & np.isfinite(values) & (values >= self.minimum_gap)
        if self.require_exact:
            keep &= result.exact
        return keep

    def compile(
        self, model: stim.Circuit | stim.DetectorErrorModel, *, allow_gauge_detectors: bool = False,
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Build a detector-only predicate once per worker."""
        solver = self.gap.compile(model, allow_gauge_detectors=allow_gauge_detectors)
        return lambda detectors: self.keep(solver.compute(detectors))
