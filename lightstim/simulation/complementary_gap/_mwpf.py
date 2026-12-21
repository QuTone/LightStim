"""Compare fixed logical sectors using MWPF's native hypergraph bounds."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import stim

from ..decoder_backend.config import DecoderConfig
from ..decoder_backend.registry import get_decoder
from ._result import GapResult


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
    """Return gap, validity, exactness and preferred sector, in that order."""
    lo0, hi0 = a
    lo1, hi1 = b
    if lo0 == hi0 and lo1 == hi1:
        if _tied(hi0, hi1):
            return 0.0, True, True, 0
        return abs(hi0 - hi1), True, True, int(hi1 < hi0)
    if hi0 < lo1 and not _tied(hi0, lo1):
        return lo1 - hi0, True, False, 0
    if hi1 < lo0 and not _tied(hi1, lo0):
        return lo0 - hi1, True, False, 1
    # Overlapping bounds cannot certify the preferred sector.
    return 0.0, False, False, 0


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


def compile_mwpf(dem: stim.DetectorErrorModel, config: DecoderConfig) -> Callable[[np.ndarray], GapResult]:
    """Compile an MWPF solver once, then solve each distinct batch row twice."""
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
    decoder = get_decoder(config.name, backend=config.backend, **params)
    augmented, pivots = _hypergraph(dem)
    # An infeasible syndrome can stall the native solver. Both sectors are
    # possible for any reachable row iff their XOR (the auxiliary bit) is too.
    both = _reduce(1 << dem.num_detectors, pivots) == 0
    compiled = decoder.compile_decoder_for_dem(dem=augmented) if both else None

    def compute(detectors: np.ndarray) -> GapResult:
        rows = np.column_stack((detectors, np.zeros(len(detectors), dtype=np.uint8)))
        packed = np.packbits(rows, axis=1, bitorder="little")
        unique, inverse = np.unique(packed, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        gap = np.zeros(len(unique))
        valid = np.zeros(len(unique), dtype=bool)
        exact = np.zeros(len(unique), dtype=bool)
        preferred = np.zeros(len(unique), dtype=np.uint8)
        if compiled is not None:
            for i, row in enumerate(unique):
                if _reduce(int.from_bytes(row, "little"), pivots):
                    continue
                a = _bounds(compiled, row)
                row[-1] ^= 1 << (dem.num_detectors % 8)
                b = _bounds(compiled, row)
                if a is None or b is None:
                    continue
                gap[i], valid[i], exact[i], preferred[i] = _separation(a, b)
        return GapResult(gap[inverse], valid[inverse], exact[inverse], preferred[inverse])

    return compute
