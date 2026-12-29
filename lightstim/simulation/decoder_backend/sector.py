"""Optional decoder capability for the two values of one logical observable."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import isfinite
from numbers import Integral
from typing import Protocol

import numpy as np
import stim

from .config import DecoderConfig
from .core import DecoderContext, _bits


@dataclass(frozen=True)
class SectorResult:
    """Bounds on minimum costs in natural log units, indexed by (shot, sector).

    A feasible entry has a verified finite interval. False means that no such
    interval is available, including infeasible sectors and exhausted budgets.
    Only a certified optimum may set exact. Costs can share a row-wise offset.
    """

    lower: np.ndarray
    upper: np.ndarray
    feasible: np.ndarray
    exact: np.ndarray
    # Discretized solvers may specify how to report the final difference.
    gap_decimals: int | None = None

    def __post_init__(self):
        lo, hi = (np.asarray(a, dtype=np.float64) for a in (self.lower, self.upper))
        feasible, exact = (np.asarray(a) for a in (self.feasible, self.exact))
        if lo.ndim != 2 or lo.shape[1] != 2 or any(
            a.shape != lo.shape for a in (hi, feasible, exact)
        ):
            raise ValueError("Expected sector arrays of shape (shots, 2)")
        if feasible.dtype.kind != "b" or exact.dtype.kind != "b":
            raise ValueError("Expected boolean sector feasibility and exactness")
        if np.any(feasible & (~np.isfinite(lo) | ~np.isfinite(hi) | (lo > hi))):
            raise ValueError("Feasible sectors require finite, ordered cost bounds")
        if np.any(exact & (~feasible | (lo != hi))):
            raise ValueError("Exact sectors require a feasible point interval")
        if self.gap_decimals is not None and (
            type(self.gap_decimals) is not int or not 0 <= self.gap_decimals <= 15
        ):
            raise ValueError("gap_decimals must be an integer in [0, 15]")
        for name, a in (("lower", lo), ("upper", hi), ("feasible", feasible), ("exact", exact)):
            object.__setattr__(self, name, a)

    @classmethod
    def from_costs(cls, costs: np.ndarray, *, gap_decimals: int | None = None) -> SectorResult:
        """Build point intervals. Use +inf where no solution was found."""
        costs = np.asarray(costs, dtype=np.float64)
        feasible = np.isfinite(costs)
        if not np.all(feasible | np.isposinf(costs)):
            raise ValueError("Expected finite costs or +inf for unavailable sectors")
        return cls(costs, costs, feasible, feasible, gap_decimals)


class SectorSolver(Protocol):
    """A compiled solver for a projected DEM with one logical observable."""

    def solve_sectors(self, syndromes: np.ndarray) -> SectorResult:
        """Solve both constraints for each unpacked row in input order."""
        ...


SectorSolverFactory = Callable[[DecoderContext, DecoderConfig], SectorSolver]


def _index(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"Expected a non-negative integer index, got {value!r}")
    return int(value)


def _indices(values: Sequence[int] | None) -> tuple[int, ...] | None:
    if values is None:
        return None
    ids = tuple(_index(i) for i in values)
    if len(set(ids)) != len(ids):
        raise ValueError("detector_indices must be distinct")
    return ids


@dataclass(frozen=True)
class CompiledSectorSolver:
    """Project rows in the original detector order before calling the backend."""

    num_detectors: int
    detector_indices: tuple[int, ...]
    _solver: SectorSolver

    def solve_sectors(self, syndromes: np.ndarray) -> SectorResult:
        data = np.asarray(syndromes)
        if data.ndim != 2 or data.shape[1] != self.num_detectors:
            raise ValueError(f"Expected detector shape (shots, {self.num_detectors})")
        ids = self.detector_indices
        rows = _bits(data[:, ids], (len(data), len(ids)), "detector data")
        if not len(data):
            return SectorResult.from_costs(np.empty((0, 2)))
        result = self._solver.solve_sectors(rows)
        if not isinstance(result, SectorResult):
            raise TypeError("solve_sectors must return a SectorResult")
        if len(result.lower) != len(rows):
            raise ValueError("Expected one pair of sector bounds per shot")
        return result


def compile_sector_solver(
    decoder: str | DecoderConfig,
    context: DecoderContext,
    *,
    observable: int = 0,
    detector_indices: Sequence[int] | None = None,
) -> CompiledSectorSolver:
    """Compile a registered capability. Only the projected model goes to the plugin.

    A factory with decompose_errors=True receives graphlike components
    whenever Stim can decompose them. Check graphlikeness after projection,
    since removing hidden detectors can make a hyperedge matchable.
    """
    from .registry import _sector_factory

    config = DecoderConfig(decoder) if isinstance(decoder, str) else decoder
    if not isinstance(config, DecoderConfig):
        raise TypeError("decoder must be a name or DecoderConfig")
    config = config._validated_copy()
    factory = _sector_factory(config.name, config.backend)
    observable = _index(observable)
    ids = _indices(detector_indices)
    ids = tuple(range(context.num_detectors)) if ids is None else ids
    if any(i >= context.num_detectors for i in ids):
        raise ValueError("detector_indices outside the detector error model")
    graphlike = getattr(factory, "decompose_errors", False)
    model = context.partial_graphlike_dem if graphlike else context.correlated.dem
    projected = _project(model, ids, observable, native=not graphlike)
    solver = factory(DecoderContext(dem=projected), config)
    return CompiledSectorSolver(context.num_detectors, ids, solver)


def _project(model: stim.DetectorErrorModel, ids: tuple[int, ...], observable: int, *, native: bool):
    """Reindex visible detectors and a single logical bit, preserving XOR parity."""
    columns = {d: stim.DemTarget.relative_detector_id(i) for i, d in enumerate(ids)}
    logical = stim.DemTarget.logical_observable_id(0)
    projected = stim.DetectorErrorModel()
    seen = False
    for op in model.flattened():
        if op.type not in ("error", "logical_observable"):
            continue
        components = [set()]
        for target in op.targets_copy():
            if target.is_separator():
                # A decomposition still denotes one simultaneous physical fault.
                if not native:
                    components.append(set())
                continue
            if target.is_logical_observable_id():
                if target.val != observable:
                    continue
                seen = True
                mapped = logical
            elif target.val in columns:
                mapped = columns[target.val]
            else:
                continue
            components[-1] ^= {mapped}
        if op.type != "error" or not op.args_copy()[0]:
            continue
        targets = []
        for part in components:
            if part:
                if targets:
                    targets.append(stim.DemTarget.separator())
                targets.extend(sorted(part, key=lambda t: (t.is_logical_observable_id(), t.val)))
        if targets:
            p = op.args_copy()[0]
            if not isfinite(p) or not 0 < p < 1:
                raise ValueError("Gap model requires finite error probabilities below 1")
            projected.append("error", p, targets)
    if not seen:
        raise ValueError(f"Undeclared logical observable L{observable}")
    if ids:
        projected.append("detector", [], [columns[ids[-1]]])
    projected.append("logical_observable", [], [logical])
    return projected
