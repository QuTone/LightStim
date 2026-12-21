"""Compare the two logical sectors of a PyMatching graph."""

from __future__ import annotations

from collections import defaultdict, deque
from math import isfinite
from typing import TYPE_CHECKING, Callable

import numpy as np
import pymatching
import stim

from ._result import GapResult

if TYPE_CHECKING:
    from ..decoder_backend.config import DecoderConfig


def _matching_graph(dem: stim.DetectorErrorModel) -> tuple[pymatching.Matching, np.ndarray]:
    """Move logical labels onto boundary edges to keep the graph matchable.

    A potential a[u] at each detector changes the logical label of an edge
    (u, v) by a[u] XOR a[v]. Choose potentials making every internal edge
    unlabelled. A single extra detector can then encode the transformed
    logical bit without introducing any three-detector edges.
    """
    edges = []
    adjacency = defaultdict(list)
    for instruction in dem:
        if instruction.type != "error":
            continue
        probability, = instruction.args_copy()
        if not isfinite((1 - probability) / probability):
            raise ValueError("Error probability too small for finite MWPM log odds")
        for group in instruction.target_groups():
            detectors = [t.val for t in group if t.is_relative_detector_id()]
            logical = int(any(t.is_logical_observable_id() for t in group))
            if len(detectors) > 2:
                raise ValueError("MWPM gap requires a graphlike decomposition")
            if len(detectors) == 2:
                u, v = detectors
                adjacency[u].append((v, logical))
                adjacency[v].append((u, logical))
            edges.append((probability, detectors, logical))

    potentials = np.zeros(dem.num_detectors, dtype=np.uint8)
    assigned = np.zeros(dem.num_detectors, dtype=bool)
    for root in adjacency:
        if assigned[root]:
            continue
        assigned[root] = True
        queue = deque([root])
        while queue:
            u = queue.popleft()
            for v, logical in adjacency[u]:
                expected = potentials[u] ^ logical
                if not assigned[v]:
                    assigned[v] = True
                    potentials[v] = expected
                    queue.append(v)
                elif potentials[v] != expected:
                    raise ValueError("MWPM gap cannot represent an internal cycle with odd logical parity")

    graph = stim.DetectorErrorModel()
    auxiliary = stim.DemTarget.relative_detector_id(dem.num_detectors)
    graph.append("detector", [], [auxiliary])
    for probability, detectors, logical in edges:
        targets = [stim.DemTarget.relative_detector_id(i) for i in detectors]
        for i in detectors:
            logical ^= int(potentials[i])
        if logical:
            targets.append(auxiliary)
        if targets:
            graph.append("error", probability, targets)
    return pymatching.Matching.from_detector_error_model(graph), potentials


def _weights(matching: pymatching.Matching, rows: np.ndarray) -> np.ndarray:
    """Isolate infeasible syndromes when a batch contains disconnected shots."""
    try:
        return matching.decode_batch(rows, return_weights=True)[1]
    except ValueError as ex:
        if "No perfect matching" not in str(ex):
            raise

    weights = np.full(len(rows), np.inf)
    for i, row in enumerate(rows):
        try:
            _, weights[i] = matching.decode(row, return_weight=True)
        except ValueError as ex:
            if "No perfect matching" not in str(ex):
                raise
    return weights


def compile_mwpm(dem: stim.DetectorErrorModel, config: DecoderConfig) -> Callable[[np.ndarray], GapResult]:
    """Compile the independent-edge approximation used by standard PyMatching.

    Suggested components are independent and PyMatching combines equivalent
    parallel edges. Exactness refers to the graph with PyMatching's
    discretized weights. Near ties can change sector under discretization.
    Gaps in natural log units are rounded to nine places after subtraction.
    """
    if config.params:
        raise ValueError("MWPM gap does not accept decoder parameters")
    matching, potentials = _matching_graph(dem)

    def compute(detectors: np.ndarray) -> GapResult:
        # Undo the logical relabelling for each syndrome before comparing sectors.
        rows = np.column_stack((detectors, (detectors @ potentials) & 1))
        w0 = _weights(matching, rows)
        rows[:, -1] ^= 1
        w1 = _weights(matching, rows)
        valid = np.isfinite(w0) & np.isfinite(w1)
        gap = np.zeros(len(detectors))
        gap[valid] = np.round(np.abs(w1[valid] - w0[valid]), 9)
        preferred = (valid & (w1 < w0)).astype(np.uint8)
        return GapResult(gap, valid, valid.copy(), preferred)

    return compute
