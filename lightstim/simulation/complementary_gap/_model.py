"""Compile a binary logical target independently of the final recovery."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from numbers import Integral

import numpy as np
import stim

from .. import decoder_backend
from ._result import GapResult


def _index(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"Expected a non-negative integer index, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class CompiledComplementaryGap:
    """Reusable solver for batches in the original detector order."""

    num_detectors: int
    detector_indices: tuple[int, ...]
    _solve: Callable[[np.ndarray], GapResult]

    def compute(self, detectors: np.ndarray) -> GapResult:
        """Compute gaps from unpacked binary rows, without filtering shots."""
        data = np.asarray(detectors)
        if data.ndim != 2 or data.shape[1] != self.num_detectors:
            raise ValueError(f"Expected detector shape (shots, {self.num_detectors})")
        if data.dtype.kind not in "bui":
            raise ValueError("Expected binary detector data")
        visible = data[:, self.detector_indices]
        if not np.all((visible == 0) | (visible == 1)):
            raise ValueError("Expected binary detector data")
        if not len(data):
            return GapResult(np.empty(0), np.empty(0, bool), np.empty(0, bool), np.empty(0, np.uint8))
        return self._solve(np.ascontiguousarray(visible, dtype=np.uint8))


@dataclass(frozen=True)
class ComplementaryGap:
    """Request the gap for one observable using a specified detector subset.

    All detector columns are used by default. An explicit subset projects
    both the error model and the per-shot input. Hidden detector outcomes
    are unknown. Errors affecting the target, including readout errors,
    remain in the model. No observed logical values are needed.

    Compile once per model and call `compute` on each batch. PyMatching uses
    independent graphlike components and rounds gaps to nine decimal places.
    MWPF retains complete hyperedges and can report lower bounds within
    native solver precision. Identical projected signatures are merged
    using their odd-parity probability.
    """

    observable: int = 0
    decoder: decoder_backend.DecoderConfig | str = "pymatching"
    detector_indices: Sequence[int] | None = None

    def __post_init__(self):
        object.__setattr__(self, "observable", _index(self.observable))
        if self.detector_indices is not None:
            ids = tuple(_index(i) for i in self.detector_indices)
            if len(set(ids)) != len(ids):
                raise ValueError("detector_indices must be distinct")
            object.__setattr__(self, "detector_indices", ids)
        decoder = self.decoder
        if isinstance(decoder, str):
            decoder = decoder_backend.DecoderConfig(decoder)
        if not isinstance(decoder, decoder_backend.DecoderConfig):
            raise TypeError("decoder must be a name or DecoderConfig")
        if decoder.backend != "cpu" or decoder.name.lower() not in ("pymatching", "mwpm", "mwpf"):
            raise ValueError("Complementary gap requires CPU PyMatching or MWPF")
        object.__setattr__(self, "decoder", deepcopy(decoder))

    def compile(
        self, model: stim.Circuit | stim.DetectorErrorModel, *, allow_gauge_detectors: bool = False,
    ) -> CompiledComplementaryGap:
        """Compile a circuit or DEM. Gauge handling applies to circuit conversion."""
        native = self.decoder.name.lower() == "mwpf"
        if native:
            from ._mwpf import compile_mwpf as compile_solver
        else:
            from ._mwpm import compile_mwpm as compile_solver

        if isinstance(model, stim.Circuit):
            # An undecomposed hyperedge can become graphlike when hidden
            # columns are removed. Matching checks the projected graph.
            model = model.detector_error_model(
                decompose_errors=not native,
                allow_gauge_detectors=allow_gauge_detectors,
                ignore_decomposition_failures=not native,
            )
        if not isinstance(model, stim.DetectorErrorModel):
            raise TypeError("Expected a Stim circuit or detector error model")
        ids = self.detector_indices
        ids = tuple(range(model.num_detectors)) if ids is None else tuple(ids)
        if any(i >= model.num_detectors for i in ids):
            raise ValueError("detector_indices outside the detector error model")
        dem = _project(model, ids, self.observable, native=native)
        return CompiledComplementaryGap(model.num_detectors, ids, compile_solver(dem, self.decoder))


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
