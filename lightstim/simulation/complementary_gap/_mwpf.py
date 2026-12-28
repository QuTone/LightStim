"""Compare fixed logical sectors using MWPF's native hypergraph bounds."""

from __future__ import annotations

import math

import numpy as np
import stim

from ..decoder_backend.config import DecoderConfig
from ..decoder_backend.core import DecoderContext
from ..decoder_backend.registry import get_decoder
from ..decoder_backend.sector import SectorResult
from ._result import compute_gap


def _reduce(mask: int, pivots: dict[int, int]) -> int:
    """Reduce a packed syndrome modulo the span of possible fault signatures."""
    while mask and (pivot := pivots.get(mask.bit_length())) is not None:
        mask ^= pivot
    return mask


def _hypergraph(dem: stim.DetectorErrorModel):
    """Replace L0 by one extra detector and record which syndromes are feasible."""
    augmented = stim.DetectorErrorModel()
    auxiliary = stim.DemTarget.relative_detector_id(dem.num_detectors)
    augmented.append("detector", [], [auxiliary])
    pivots = {}
    for op in dem:
        if op.type != "error":
            continue
        probability, = op.args_copy()
        if not math.isfinite((1 - probability) / probability):
            raise ValueError("Error probability too small for finite MWPF log odds")
        targets = [auxiliary if t.is_logical_observable_id() else t for t in op.targets_copy()]
        augmented.append("error", probability, targets)
        row = _reduce(sum(1 << t.val for t in targets), pivots)
        if row:
            pivots[row.bit_length()] = row
    return augmented, pivots


def _tied(a: float, b: float) -> bool:
    """Allow eight ULPs at the cost scale, floored at unity near cancellation."""
    return abs(a - b) <= 8 * math.ulp(max(1.0, abs(a), abs(b)))


def _separation(a: tuple[float, float], b: tuple[float, float]):
    """Single-row compatibility helper for the original MWPF API."""
    lower, upper = np.array([a, b], dtype=float).T
    result = compute_gap(SectorResult(
        lower[None], upper[None], np.ones((1, 2), bool), (lower == upper)[None],
    ))
    return result.gap[0], result.valid[0], result.exact[0], result.preferred_sector[0]


def _interval(lo: float, hi: float) -> tuple[float, float] | None:
    # The same optimum summed in different orders can differ by a few
    # floating-point steps, in either direction, in the primal and dual.
    if math.isfinite(lo) and math.isfinite(hi):
        if _tied(lo, hi):
            return hi, hi
        if lo < hi:
            return lo, hi
        # Near-degenerate native weights can invert the bounds by more
        # than summation roundoff. No gap is certified for this row.
        if math.isclose(lo, hi, abs_tol=1e-9):
            return None
    raise RuntimeError(f"Invalid MWPF weight interval [{lo}, {hi}]")


def _bounds(compiled, packed: np.ndarray) -> tuple[float, float] | None:
    compiled.solver.solve(compiled.predictor.syndrome_of(packed))
    _, bounds = compiled.solver.subgraph_range()
    return _interval(bounds.lower.float(), bounds.upper.float())


def _decoder(config: DecoderConfig):
    try:
        from mwpf.sinter_decoders import available_decoders
    except ImportError as exc:
        raise ImportError("MWPF gap requires the optional mwpf[stim] package") from exc

    # Only the native solver controls apply to the fixed-sector problems.
    params = config.params
    if params.keys() - {"cluster_node_limit", "c", "decoder_type"}:
        raise ValueError("MWPF gap supports only cluster_node_limit (or c) and decoder_type")
    if "cluster_node_limit" in params and "c" in params:
        raise ValueError("Specify only one of cluster_node_limit and c")
    limit = params.get("cluster_node_limit", params.get("c"))
    if limit is not None and (type(limit) is not int or not 0 < limit <= np.iinfo("l").max):
        raise ValueError("MWPF cluster_node_limit must fit in a positive signed C long")
    if "decoder_type" in params and params["decoder_type"] not in available_decoders:
        raise ValueError(f"Unsupported MWPF decoder_type, expected one of {available_decoders}")
    return get_decoder(config.name, backend=config.backend, **params)


class MwpfSectorSolver:
    """Query native hypergraph bounds without sending infeasible rows to MWPF."""

    def __init__(self, context: DecoderContext, config: DecoderConfig):
        decoder = _decoder(config)
        augmented, self.pivots = _hypergraph(context.dem)
        self.auxiliary = 1 << context.num_detectors
        self.toggle = 1 << (context.num_detectors % 8)
        self.compiled = decoder.compile_decoder_for_dem(dem=augmented) if self.pivots else None

    def solve_sectors(self, syndromes: np.ndarray) -> SectorResult:
        rows = np.column_stack((syndromes, np.zeros(len(syndromes), dtype=np.uint8)))
        packed = np.packbits(rows, axis=1, bitorder="little")
        unique, inverse = np.unique(packed, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        lower = np.full((len(unique), 2), np.inf)
        upper = np.full_like(lower, np.inf)
        for i, row in enumerate(unique):
            mask = int.from_bytes(row, "little")
            for sector in (0, 1):
                if _reduce(mask ^ (sector * self.auxiliary), self.pivots):
                    continue
                if sector:
                    row[-1] ^= self.toggle
                bounds = _bounds(self.compiled, row) if self.compiled is not None else (0.0, 0.0)
                if bounds is not None:
                    lower[i, sector], upper[i, sector] = bounds
        feasible = np.isfinite(upper)
        exact = feasible & (lower == upper)
        return SectorResult(lower[inverse], upper[inverse], feasible[inverse], exact[inverse])
