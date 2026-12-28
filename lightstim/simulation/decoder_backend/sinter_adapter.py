"""Translate Sinter's little-endian packed calls at the edge of LightStim."""

from __future__ import annotations

import numpy as np
import sinter
import stim

from .core import (
    CompiledDecoder,
    Decoder,
    DecoderContext,
    DecodeResult,
    compile_decoder,
)


def _unpack(data: np.ndarray, shots: int, width: int) -> np.ndarray:
    a = np.asarray(data)
    shape = (shots, (width + 7) // 8)
    if a.shape != shape or a.dtype != np.uint8:
        raise ValueError(f"Expected packed uint8 data of shape {shape}, got {a.shape} {a.dtype}")
    return np.unpackbits(a, axis=1, count=width, bitorder="little")


class SinterDecoderAdapter:
    """Use an existing Sinter decoder in LightStim, including duck-typed plugins."""

    def __init__(self, decoder):
        self.decoder = decoder

    def compile(self, context: DecoderContext) -> CompiledDecoder:
        if getattr(self.decoder, "decompose_errors", False):
            context = context.graphlike
        inner = self.decoder.compile_decoder_for_dem(dem=context.dem)
        return _FromSinter(inner, context.num_observables)


class _FromSinter:
    def __init__(self, inner, num_observables: int):
        self.inner = inner
        self.width = num_observables

    def decode_batch(self, syndromes: np.ndarray) -> DecodeResult:
        packed = self.inner.decode_shots_bit_packed(
            bit_packed_detection_event_data=np.packbits(syndromes, axis=1, bitorder="little")
        )
        predictions = _unpack(packed, len(syndromes), self.width)
        flags = None
        if hasattr(self.inner, "last_flags") and getattr(self.inner, "reports_convergence", True):
            # Legacy LightStim convention: explicit None means all succeeded.
            # A plain Sinter decoder without that attribute makes no such claim.
            legacy = self.inner.last_flags
            flags = np.ones(len(syndromes), bool) if legacy is None else np.array(legacy, bool, copy=True)
        return DecodeResult(predictions, flags)


class SinterCompatibleDecoder(sinter.Decoder):
    """Mixin for built-ins retaining their original compile_decoder_for_dem API."""

    def compile_decoder_for_dem(self, *, dem: stim.DetectorErrorModel) -> sinter.CompiledDecoder:
        return _ToSinter(self, DecoderContext(dem=dem))


class _Export(sinter.Decoder):
    def __init__(self, decoder: Decoder, circuit: stim.Circuit | None):
        self.decoder = decoder
        self.circuit = circuit

    def compile_decoder_for_dem(self, *, dem: stim.DetectorErrorModel) -> sinter.CompiledDecoder:
        return _ToSinter(self.decoder, DecoderContext(self.circuit, dem=dem))


def as_sinter_decoder(decoder: Decoder, *, circuit: stim.Circuit | None = None) -> sinter.Decoder:
    """Export a LightStim decoder. Sinter scores predictions only, without failure policies.

    Optionally supply the reference circuit for decoders that use its structure.
    Sinter's task DEM still determines the noise model.
    """
    return _Export(decoder, circuit)


class _ToSinter(sinter.CompiledDecoder):
    def __init__(self, decoder: Decoder, context: DecoderContext):
        self.compiled = compile_decoder(decoder, context)
        self.num_detectors = context.num_detectors
        self.last_flags = None
        self.last_stage_attempts = []

    def decode_shots_bit_packed(self, *, bit_packed_detection_event_data: np.ndarray) -> np.ndarray:
        packed = bit_packed_detection_event_data
        result = self.compiled.decode_batch(_unpack(packed, len(packed), self.num_detectors))
        flags = result.converged
        self.reports_convergence = flags is not None
        self.last_flags = None if flags is None or flags.all() else flags
        self.last_stage_attempts = list(result.stage_attempts)
        return np.packbits(result.predictions, axis=1, bitorder="little")
