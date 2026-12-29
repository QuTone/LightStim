"""Compile a binary logical target independently of the final recovery."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import stim

from .. import decoder_backend
from ._result import GapResult, compute_gap


@dataclass(frozen=True)
class CompiledComplementaryGap:
    """Reusable solver for batches in the original detector order."""

    _sectors: decoder_backend.CompiledSectorSolver

    @property
    def num_detectors(self) -> int:
        return self._sectors.num_detectors

    @property
    def detector_indices(self) -> tuple[int, ...]:
        return self._sectors.detector_indices

    def solve_sectors(self, detectors: np.ndarray) -> decoder_backend.SectorResult:
        """Expose the two underlying cost intervals for each shot."""
        return self._sectors.solve_sectors(detectors)

    def compute(self, detectors: np.ndarray) -> GapResult:
        """Compute gaps from unpacked binary rows, without filtering shots."""
        return compute_gap(self.solve_sectors(detectors))


@dataclass(frozen=True)
class ComplementaryGap:
    """Confidence for one observable using a registered sector solver.

    By default all detectors are visible. A subset projects both the model
    and each shot. Hidden detectors are unknown and logical-only noise
    remains in the model. Compile once per model and reuse across batches.
    """

    observable: int = 0
    decoder: decoder_backend.DecoderConfig | str = "pymatching"
    detector_indices: Sequence[int] | None = None

    def __post_init__(self):
        from ..decoder_backend.registry import _sector_factory
        from ..decoder_backend.sector import _index, _indices

        object.__setattr__(self, "observable", _index(self.observable))
        object.__setattr__(self, "detector_indices", _indices(self.detector_indices))
        decoder = self.decoder
        if isinstance(decoder, str):
            decoder = decoder_backend.DecoderConfig(decoder)
        if not isinstance(decoder, decoder_backend.DecoderConfig):
            raise TypeError("decoder must be a name or DecoderConfig")
        _sector_factory(decoder.name, decoder.backend)
        object.__setattr__(self, "decoder", decoder._validated_copy())

    def compile(
        self, model: stim.Circuit | stim.DetectorErrorModel | decoder_backend.DecoderContext,
        *, allow_gauge_detectors: bool = False,
    ) -> CompiledComplementaryGap:
        """Accept a circuit, an explicit DEM or a shared decoder context."""
        if isinstance(model, stim.Circuit):
            model = decoder_backend.DecoderContext(model, allow_gauge_detectors=allow_gauge_detectors)
        elif isinstance(model, stim.DetectorErrorModel):
            model = decoder_backend.DecoderContext(dem=model)
        elif not isinstance(model, decoder_backend.DecoderContext):
            raise TypeError("Expected a Stim circuit, detector error model or DecoderContext")
        elif allow_gauge_detectors and not model.allow_gauge_detectors:
            raise ValueError("Set allow_gauge_detectors on the shared DecoderContext")
        return CompiledComplementaryGap(decoder_backend.compile_sector_solver(
            self.decoder, model, observable=self.observable, detector_indices=self.detector_indices,
        ))
