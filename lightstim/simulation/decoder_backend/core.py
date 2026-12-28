"""LightStim's per-model compilation and per-batch decoding contracts."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Protocol

import numpy as np
import stim

from .dem_matrices import dem_to_matrices, join_decomposed_errors


class DecoderContext:
    """Inputs shared by stages in one worker. Treat models and matrices as read-only.

    A supplied DEM is authoritative, including when a circuit is also available.
    Otherwise each required model is derived at most once. Detectors and logical
    observables always keep their original indices, including unused columns.
    """

    def __init__(
        self,
        circuit: stim.Circuit | None = None,
        *,
        dem: stim.DetectorErrorModel | None = None,
        allow_gauge_detectors: bool = False,
        approximate_disjoint_errors: bool = False,
    ):
        if circuit is None and dem is None:
            raise ValueError("A decoder needs a circuit or detector error model")
        if circuit is not None and dem is not None and (
            circuit.num_detectors != dem.num_detectors or circuit.num_observables != dem.num_observables
        ):
            raise ValueError("Circuit and DEM must have matching detector and observable counts")
        self.circuit = circuit
        self._provided_dem = dem
        self.allow_gauge_detectors = allow_gauge_detectors
        self.approximate_disjoint_errors = approximate_disjoint_errors
        model = dem if dem is not None else circuit
        self.num_detectors = model.num_detectors
        self.num_observables = model.num_observables

    @property
    def circuit_defines_dem(self) -> bool:
        """Whether a backend may build its default model from the circuit."""
        return (
            self._provided_dem is None
            and not self.allow_gauge_detectors
            and not self.approximate_disjoint_errors
        )

    def _derive(self, *, decompose: bool) -> stim.DetectorErrorModel:
        return self.circuit.detector_error_model(
            decompose_errors=decompose or self.allow_gauge_detectors,
            allow_gauge_detectors=self.allow_gauge_detectors,
            ignore_decomposition_failures=self.allow_gauge_detectors,
            approximate_disjoint_errors=self.approximate_disjoint_errors,
        )

    @cached_property
    def dem(self) -> stim.DetectorErrorModel:
        if self._provided_dem is not None:
            return self._provided_dem
        return self._derive(decompose=False)

    @property
    def graphlike(self) -> DecoderContext:
        """Request Stim decomposition only for the stages that need it."""
        if self._provided_dem is not None or self.allow_gauge_detectors:
            return self
        return self._decomposed_context

    @cached_property
    def _decomposed_context(self) -> DecoderContext:
        return DecoderContext(
            self.circuit, dem=self._derive(decompose=True),
            approximate_disjoint_errors=self.approximate_disjoint_errors,
        )

    @property
    def correlated(self) -> DecoderContext:
        """Give hypergraph solvers one joint event for each split Stim fault."""
        if self.circuit_defines_dem:
            return self
        # Avoid caching self and retaining potentially large matrices until GC.
        return self._joint_context or self

    @cached_property
    def _joint_context(self) -> DecoderContext | None:
        joint = join_decomposed_errors(self.dem, circuit=self.circuit)
        if joint is self.dem:
            return None
        return DecoderContext(self.circuit, dem=joint)

    @cached_property
    def matrices(self):
        """Sparse check matrix, logical matrix and priors in one shared column order."""
        return dem_to_matrices(self.dem, sparse=True, merge_duplicates=True)


@dataclass(frozen=True)
class DecodeResult:
    """One unpacked batch in input row order, with no access to observed logical bits.

    predictions has one column per logical observable. converged is one boolean
    per shot, or None when the decoder does not report convergence. A converged
    prediction can still be logically wrong. Corrections, when provided, refer
    to error mechanisms in the decoder's model.
    """

    predictions: np.ndarray
    converged: np.ndarray | None = None
    corrections: np.ndarray | None = None
    iterations: np.ndarray | None = None
    stage_attempts: tuple[int, ...] = ()


class CompiledDecoder(Protocol):
    def decode_batch(self, syndromes: np.ndarray) -> DecodeResult:
        """Decode unpacked binary rows of shape (shots, num_detectors)."""
        ...


class Decoder(Protocol):
    def compile(self, context: DecoderContext) -> CompiledDecoder:
        """Prepare a solver once per model in the worker that will use it."""
        ...


def _bits(data, shape: tuple[int, int], label: str) -> np.ndarray:
    a = np.asarray(data)
    if a.shape != shape or a.dtype.kind not in "bui":
        raise ValueError(f"Expected binary {label} of shape {shape}, got {a.shape} {a.dtype}")
    if a.dtype.kind != "b" and a.size and (a.max() > 1 or (a.dtype.kind == "i" and a.min() < 0)):
        raise ValueError(f"Expected binary {label}")
    return np.ascontiguousarray(a, dtype=np.uint8)


@dataclass
class _CheckedDecoder:
    inner: CompiledDecoder
    num_detectors: int
    num_observables: int

    def decode_batch(self, syndromes: np.ndarray) -> DecodeResult:
        data = np.asarray(syndromes)
        if data.ndim != 2:
            raise ValueError("Syndromes must have shape (shots, num_detectors)")
        n = len(data)
        rows = _bits(data, (n, self.num_detectors), "syndromes")
        result = self.inner.decode_batch(rows)
        if not isinstance(result, DecodeResult):
            raise TypeError("decode_batch must return a DecodeResult")
        predictions = _bits(result.predictions, (n, self.num_observables), "observable predictions")
        flags = result.converged
        if flags is not None and (np.shape(flags) != (n,) or np.asarray(flags).dtype.kind != "b"):
            raise ValueError("Expected one boolean convergence flag per shot")
        if result.iterations is not None and np.shape(result.iterations) != (n,):
            raise ValueError("Expected one iteration count per shot")
        if result.corrections is not None and (
            result.corrections.ndim != 2 or len(result.corrections) != n
        ):
            raise ValueError("Expected one correction row per shot")
        return DecodeResult(
            predictions, None if flags is None else np.asarray(flags),
            result.corrections, result.iterations, result.stage_attempts,
        )


def compile_decoder(decoder, context: DecoderContext) -> CompiledDecoder:
    """Compile a native or existing Sinter decoder with the same checked batch API."""
    if not callable(getattr(decoder, "compile", None)):
        from .sinter_adapter import SinterDecoderAdapter

        decoder = SinterDecoderAdapter(decoder)
    return _CheckedDecoder(decoder.compile(context), context.num_detectors, context.num_observables)
