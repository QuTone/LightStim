"""CPU minimum-weight perfect matching, with Stim graph decomposition."""

from __future__ import annotations

import numpy as np
import pymatching
import stim

from ...complementary_gap._mwpm import MwpmSectorSolver
from ..core import DecoderContext, DecodeResult
from ..registry import register_decoder
from ..sinter_adapter import SinterCompatibleDecoder, SinterCompiledBase


class _CompiledPyMatching(SinterCompiledBase):
    def __init__(self, matching: pymatching.Matching):
        self.matching = matching

    def decode_batch(self, syndromes: np.ndarray) -> DecodeResult:
        return DecodeResult(self.matching.decode_batch(syndromes))

    def decode_shots_bit_packed(self, *, bit_packed_detection_event_data: np.ndarray) -> np.ndarray:
        # Keep PyMatching's direct packed path for Sinter.
        return self.matching.decode_batch(
            bit_packed_detection_event_data, bit_packed_shots=True, bit_packed_predictions=True,
        )


class PyMatchingDecoder(SinterCompatibleDecoder):
    decompose_errors = True

    def compile(self, context: DecoderContext) -> _CompiledPyMatching:
        return self.compile_decoder_for_dem(dem=context.graphlike.dem)

    def compile_decoder_for_dem(self, *, dem: stim.DetectorErrorModel) -> _CompiledPyMatching:
        return _CompiledPyMatching(pymatching.Matching.from_detector_error_model(dem))

    def decode_shots_bit_packed(
        self, *, bit_packed_detection_event_data: np.ndarray,
        pre_compiled_decoder: SinterCompiledBase | None, dem: stim.DetectorErrorModel,
    ) -> np.ndarray:
        compiled = pre_compiled_decoder or self.compile_decoder_for_dem(dem=dem)
        return compiled.decode_shots_bit_packed(
            bit_packed_detection_event_data=bit_packed_detection_event_data,
        )


register_decoder("pymatching", PyMatchingDecoder, aliases=["mwpm"], sector_solver=MwpmSectorSolver)
