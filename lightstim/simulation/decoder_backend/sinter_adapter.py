"""Translate Sinter's little-endian packed calls at the edge of LightStim."""

from __future__ import annotations

import numpy as np
import stim

from .core import (
    CompiledDecoder,
    Decoder,
    DecoderContext,
    DecodeResult,
    compile_decoder,
)

# Keep subclass identity and Sinter's inherited file API when installed.
# The little-endian packed protocol itself only needs NumPy and Stim.
try:
    from sinter import CompiledDecoder as SinterCompiledBase
    from sinter import Decoder as SinterDecoderBase
except ModuleNotFoundError as exc:
    if exc.name != "sinter":
        raise
    SinterCompiledBase = object
    SinterDecoderBase = object

SINTER_AVAILABLE = SinterDecoderBase is not object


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


class SinterCompatibleDecoder(SinterDecoderBase):
    """Mixin for built-ins retaining their original compile_decoder_for_dem API."""

    def compile_decoder_for_dem(self, *, dem: stim.DetectorErrorModel) -> SinterCompiledBase:
        return _ToSinter(self, DecoderContext(dem=dem))


class _Export(SinterDecoderBase):
    def __init__(self, decoder: Decoder, circuit: stim.Circuit | None):
        self.decoder = decoder
        self.circuit = circuit

    def compile_decoder_for_dem(self, *, dem: stim.DetectorErrorModel) -> SinterCompiledBase:
        return _ToSinter(self.decoder, DecoderContext(self.circuit, dem=dem))


def as_sinter_decoder(decoder: Decoder, *, circuit: stim.Circuit | None = None) -> SinterDecoderBase:
    """Export a LightStim decoder. Sinter scores predictions only, without failure policies.

    Optionally supply the reference circuit for decoders that use its structure.
    Sinter's task DEM still determines the noise model.
    """
    if not SINTER_AVAILABLE:
        raise ImportError(
            "Exporting a decoder to Sinter requires the optional 'lightstim[sinter]' extra. "
            "Install it with python -m pip install 'lightstim[sinter]'."
        )
    return _Export(decoder, circuit)


class _ToSinter(SinterCompiledBase):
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
