"""LightStim's per-model compilation and per-batch decoding contracts."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import Protocol

import numpy as np
import stim

from ..confidence import (
    CompiledConfidence,
    Confidence,
    ConfidenceResult,
    _check_confidence,
)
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

    def with_dem(self, dem: stim.DetectorErrorModel) -> DecoderContext:
        """Use a new task model with the same circuit and DEM derivation options."""
        return DecoderContext(
            self.circuit, dem=dem, allow_gauge_detectors=self.allow_gauge_detectors,
            approximate_disjoint_errors=self.approximate_disjoint_errors,
        )

    @property
    def graphlike(self) -> DecoderContext:
        """Request Stim decomposition only for the stages that need it."""
        if self._provided_dem is not None or self.allow_gauge_detectors:
            return self
        return self._decomposed_context

    @cached_property
    def _decomposed_context(self) -> DecoderContext:
        return self.with_dem(self._derive(decompose=True))

    @cached_property
    def partial_graphlike_dem(self) -> stim.DetectorErrorModel:
        """Allow unsplit hyperedges for solvers that validate after projection."""
        try:
            return self.graphlike.dem
        except ValueError:
            return self.circuit.detector_error_model(
                decompose_errors=True, ignore_decomposition_failures=True,
                allow_gauge_detectors=self.allow_gauge_detectors,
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
        joint = join_decomposed_errors(
            self.dem, circuit=self.circuit, allow_gauge_detectors=self.allow_gauge_detectors,
        )
        if joint is self.dem:
            return None
        return self.with_dem(joint)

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
    to error mechanisms in the decoder's model. Optional confidence scores
    describe the selected metric, which may use an independent decoder.
    """

    predictions: np.ndarray
    converged: np.ndarray | None = None
    corrections: np.ndarray | None = None
    iterations: np.ndarray | None = None
    stage_attempts: tuple[int, ...] = ()
    confidence: ConfidenceResult | None = None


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
    confidence: CompiledConfidence | None = None

    def decode_batch(self, syndromes: np.ndarray) -> DecodeResult:
        data = np.asarray(syndromes)
        if data.ndim != 2:
            raise ValueError("Syndromes must have shape (shots, num_detectors)")
        n = len(data)
        rows = _bits(data, (n, self.num_detectors), "syndromes")
        scores = None
        if self.confidence is not None:
            # A plugin may use its input as scratch space. Score the original
            # syndrome and isolate it from the recovery solver and caller.
            scores = self.confidence.compute(rows.copy())
            _check_confidence(scores, n)
        result = _checked_result(self.inner.decode_batch(rows), n, self.num_observables)
        return result if scores is None else replace(result, confidence=scores)


def _checked_result(result: DecodeResult, n: int, width: int) -> DecodeResult:
    """Check each stage before its output can be broadcast or indexed by a chain."""
    if not isinstance(result, DecodeResult):
        raise TypeError("decode_batch must return a DecodeResult")
    predictions = _bits(result.predictions, (n, width), "observable predictions")
    flags = None if result.converged is None else np.asarray(result.converged)
    if flags is not None and (flags.shape != (n,) or flags.dtype.kind != "b"):
        raise ValueError("Expected one boolean convergence flag per shot")
    if result.iterations is not None and np.shape(result.iterations) != (n,):
        raise ValueError("Expected one iteration count per shot")
    corrections = result.corrections
    if corrections is not None and (
        not isinstance(corrections, np.ndarray) or corrections.ndim != 2 or len(corrections) != n
    ):
        raise ValueError("Expected a 2D array with one correction row per shot")
    if result.confidence is not None:
        _check_confidence(result.confidence, n)
    if predictions is result.predictions and flags is result.converged:
        return result
    return replace(result, predictions=predictions, converged=flags)


def _compile_inner(decoder, context: DecoderContext) -> CompiledDecoder:
    """Compile for callers that already validate inputs and check the stage result."""
    if not callable(getattr(decoder, "compile", None)):
        from .sinter_adapter import SinterDecoderAdapter

        decoder = SinterDecoderAdapter(decoder)
    return decoder.compile(context)


def compile_decoder(
    decoder, context: DecoderContext, *, confidence: Confidence | None = None,
) -> CompiledDecoder:
    """Compile recovery and optionally score the same detector rows independently.

    Scoring adds diagnostics to the result. It never changes the predictions,
    convergence flags or which shots a chain passes on to subsequent stages.
    """
    inner = _compile_inner(decoder, context)
    metric = confidence.compile(context) if confidence is not None else None
    return _CheckedDecoder(inner, context.num_detectors, context.num_observables, metric)
