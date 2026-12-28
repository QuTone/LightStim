"""Common binary-channel preparation for the CPU matrix decoders."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core import CompiledDecoder, DecodeResult


def compile_matrix_decoder(matrices, build, *, threshold: float | None = 0.0) -> CompiledDecoder:
    """Express high-probability faults as a fixed flip plus a rarer residual.

    The two offsets must be applied together. Only the residual is sent to the
    solver, which avoids infinite likelihoods at p=0 and p=1. A threshold of
    None disables pruning. Shared context matrices and priors stay untouched.
    """
    checks, logicals, priors = matrices
    flip = priors > 0.5
    if flip.any():
        priors = np.where(flip, 1 - priors, priors)
        detector_offset = (checks @ flip.astype(np.uint8)) & 1
        logical_offset = (logicals @ flip.astype(np.uint8)) & 1
    else:
        detector_offset = logical_offset = None
    if threshold is not None and (priors <= threshold).any():
        keep = priors > threshold
        checks, logicals, priors = checks[:, keep], logicals[:, keep], priors[keep]
    if not checks.nnz:
        # The most likely residual has no flips, even for logical-only faults.
        return _WithOffsets(None, detector_offset, logical_offset, logicals.shape[0])

    solver = build(checks, logicals, priors)
    if detector_offset is None:
        return solver
    return _WithOffsets(solver, detector_offset, logical_offset, logicals.shape[0])


@dataclass
class _WithOffsets:
    solver: CompiledDecoder | None
    detector_offset: np.ndarray | None
    logical_offset: np.ndarray | None
    num_observables: int

    def decode_batch(self, syndromes: np.ndarray) -> DecodeResult:
        if self.detector_offset is not None:
            syndromes = syndromes ^ self.detector_offset
        if self.solver is None:
            result = DecodeResult(
                np.zeros((len(syndromes), self.num_observables), dtype=np.uint8),
                ~syndromes.any(axis=1),
                iterations=np.zeros(len(syndromes), dtype=np.int64),
            )
        else:
            result = self.solver.decode_batch(syndromes)
        if self.logical_offset is None:
            return result
        return DecodeResult(
            result.predictions ^ self.logical_offset, result.converged, iterations=result.iterations,
        )
