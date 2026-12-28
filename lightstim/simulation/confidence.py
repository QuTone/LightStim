"""Detector-only confidence metrics, independent of recovery and selection."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from .decoder_backend import DecoderContext


class ConfidenceResult(Protocol):
    """One score per shot. Larger values mean more confidence."""

    @property
    def values(self) -> np.ndarray: ...

    @property
    def valid(self) -> np.ndarray: ...

    @property
    def exact(self) -> np.ndarray: ...


class CompiledConfidence(Protocol):
    def compute(self, detectors: np.ndarray) -> ConfidenceResult:
        """Score unpacked detector rows without looking at sampled observables."""
        ...


class Confidence(Protocol):
    def compile(self, model: DecoderContext) -> CompiledConfidence:
        """Compile once against the same model used by recovery."""
        ...


def _check_confidence(result: ConfidenceResult, shots: int | None = None) -> np.ndarray:
    """Reject misaligned scores before indexing, broadcasting or thresholding."""
    values = np.asarray(getattr(result, "values", None))
    if values.dtype.kind not in "fiu" or values.ndim != 1 or (shots is not None and len(values) != shots):
        raise ValueError("Expected one real confidence score per shot")
    for name in ("valid", "exact"):
        flags = getattr(result, name, None)
        if not isinstance(flags, np.ndarray) or flags.shape != values.shape or flags.dtype.kind != "b":
            raise ValueError("Expected one boolean validity and exactness flag per score")
    if np.any(result.exact & ~result.valid):
        raise ValueError("An unavailable confidence score cannot be exact")
    return values


def threshold(result: ConfidenceResult, minimum: float, *, require_exact: bool = False) -> np.ndarray:
    """Keep valid, finite scores at or above an inclusive minimum."""
    # Preserve threshold precision when reloading a single-precision batch.
    values = _check_confidence(result).astype(np.float64, copy=False)
    keep = result.valid & np.isfinite(values) & (values >= minimum)
    if require_exact:
        keep &= result.exact
    return keep
