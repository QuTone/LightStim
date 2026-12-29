"""Relay-BP over shared sparse matrices, without relay_bp.stim or beliefmatching."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import stim

from ..core import CompiledDecoder, DecoderContext, DecodeResult
from ..dem_matrices import dem_to_matrices
from ..registry import register_decoder
from ..sinter_adapter import SinterCompatibleDecoder
from ._matrix import compile_matrix_decoder


def _relay_matrices(context: DecoderContext, decompose: bool | None):
    if not decompose:
        return context.correlated.matrices
    dem = context.graphlike.dem
    edges = stim.DetectorErrorModel()
    for instruction in dem.flattened():
        if instruction.type != "error":
            edges.append(instruction)
            continue
        for group in instruction.target_groups():
            if sum(t.is_relative_detector_id() for t in group) > 2:
                raise ValueError("Relay-BP needs a decomposed DEM for decomposed_hyperedges=True")
            edges.append("error", instruction.args_copy()[0], group)
    return dem_to_matrices(edges, sparse=True)


class RelayBpDecoder(SinterCompatibleDecoder):
    """Native Relay-BP with the former Sinter wrapper's ensemble defaults."""

    def __init__(
        self, *, parallel=False, decomposed_hyperedges=None,
        prune_decided_errors=True, threshold=0.0, **params,
    ):
        if not 0 <= threshold < 0.5:
            raise ValueError("threshold must be in [0, 0.5)")
        self.threshold = threshold if prune_decided_errors else None
        self.parallel = parallel
        self.decompose = decomposed_hyperedges
        self.options = {
            "pre_iter": 60, "num_sets": 60, "set_max_iter": 60,
            "gamma_dist_interval": (-0.24, 0.66), "stop_nconv": 5,
            "stopping_criterion": "nconv", **params,
        }
        if self.options.get("alpha") == 0:
            self.options["alpha"] = None
        self.options["gamma_dist_interval"] = tuple(self.options["gamma_dist_interval"])

    def compile(self, context: DecoderContext) -> CompiledDecoder:
        return compile_matrix_decoder(
            _relay_matrices(context, self.decompose), self._build, threshold=self.threshold,
        )

    def _build(self, checks, logicals, priors):
        import relay_bp

        # Keep Relay's tie breaking at p=1/2 without modifying shared priors.
        solver = relay_bp.RelayDecoderF64(
            checks.tocsc(), error_priors=np.minimum(priors, 0.5 - 1e-5), **self.options,
        )
        runner = relay_bp.ObservableDecoderRunner(
            solver, logicals.tocsc(), include_decode_result=False,
        )
        return _CompiledRelay(runner, self.parallel, logicals.shape[0])


@dataclass
class _CompiledRelay:
    runner: object
    parallel: bool
    num_observables: int

    def decode_batch(self, syndromes: np.ndarray) -> DecodeResult:
        rows = self.runner.decode_observables_detailed_batch(
            syndromes, parallel=self.parallel, progress_bar=False,
        )
        predictions = np.empty((len(rows), self.num_observables), dtype=np.uint8)
        converged = np.empty(len(rows), dtype=bool)
        iterations = np.empty(len(rows), dtype=np.int64)
        for i, row in enumerate(rows):
            predictions[i] = row.observables
            converged[i] = row.converged
            iterations[i] = row.iterations
        return DecodeResult(predictions, converged, iterations=iterations)


register_decoder("relay-bp", RelayBpDecoder, aliases=["relay_bp", "relaybp"])
