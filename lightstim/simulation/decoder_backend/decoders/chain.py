"""Run registered decoders in order and retry only unresolved shots.

Each stage compiles against the same input context. Only the last stage may
omit convergence information. Its residual failures go to the chain-level
on_decode_failure policy. Per-stage counts are returned with each batch.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..config import DecoderConfig
from ..core import (
    CompiledDecoder,
    DecoderContext,
    DecodeResult,
    _checked_result,
    _compile_inner,
)
from ..registry import get_decoder, register_decoder
from ..sinter_adapter import SinterCompatibleDecoder

StageSpec = str | dict[str, Any] | DecoderConfig


def _normalize_stage(spec: StageSpec) -> dict[str, Any]:
    """Coerce a stage spec into a ``{"name", "backend", "params"}`` dict."""
    if isinstance(spec, DecoderConfig):
        return {
            "name": spec.name,
            "backend": spec.backend,
            "params": dict(spec.params),
        }
    if isinstance(spec, str):
        return {"name": spec, "backend": "cpu", "params": {}}
    if isinstance(spec, dict):
        # on_decode_failure is tolerated (DecoderConfig-shaped dicts) but has
        # no per-stage meaning — escalation *is* the intra-chain policy.
        unknown = set(spec) - {"name", "backend", "params", "on_decode_failure"}
        if unknown:
            raise ValueError(
                f"Unknown chain stage keys {sorted(unknown)}; "
                "expected 'name', 'backend', 'params'."
            )
        if "name" not in spec:
            raise ValueError(f"Chain stage {spec!r} is missing a 'name'.")
        return {
            "name": spec["name"],
            "backend": spec.get("backend", "cpu"),
            "params": dict(spec.get("params") or {}),
        }
    raise TypeError(
        f"Invalid chain stage {spec!r}: expected a decoder name, a dict, "
        "or a DecoderConfig."
    )


class ChainDecoder(SinterCompatibleDecoder):
    """Escalating multi-level decoder over other registered decoders."""

    def __init__(self, stages: Sequence[StageSpec] | None = None):
        if not stages:
            raise ValueError(
                "chain decoder needs at least one stage, e.g. "
                "DecoderConfig('chain', params={'stages': ['ldpc-bp', 'relay-bp']})"
            )
        self._stage_specs = [_normalize_stage(s) for s in stages]
        # Resolve eagerly so an unknown stage name fails at construction —
        # the pipeline validates the config in the parent process this way.
        self._stage_decoders = [
            get_decoder(s["name"], backend=s["backend"], **s["params"])
            for s in self._stage_specs
        ]

    @property
    def decompose_errors(self) -> bool:
        return any(
            getattr(d, "decompose_errors", False) for d in self._stage_decoders
        )

    def compile(self, context: DecoderContext) -> CompiledDecoder:
        return _CompiledChain(
            [_compile_inner(d, context) for d in self._stage_decoders],
            context.num_observables,
        )


class _CompiledChain:
    def __init__(self, stages: list[CompiledDecoder], num_observables: int):
        self.stages = stages
        self.num_observables = num_observables

    def decode_batch(self, syndromes: np.ndarray) -> DecodeResult:
        n = len(syndromes)
        predictions = np.zeros((n, self.num_observables), dtype=np.uint8)
        attempts = [0] * len(self.stages)
        pending = np.arange(n)
        for k, stage in enumerate(self.stages):
            if not pending.size:
                break
            attempts[k] = len(pending)
            # A stage may overwrite its input. Keep the original rows for retries.
            # Advanced indexing already makes a copy after the first stage.
            rows = syndromes.copy() if k == 0 else syndromes[pending]
            result = _checked_result(stage.decode_batch(rows), len(rows), self.num_observables)
            predictions[pending] = result.predictions
            if result.converged is None:
                if k != len(self.stages) - 1:
                    raise ValueError(
                        f"Chain stage {k} does not report convergence. "
                        "Use it as the last stage or supply explicit success flags."
                    )
                return DecodeResult(predictions, stage_attempts=tuple(attempts))
            pending = pending[~result.converged]
        resolved = np.ones(n, dtype=bool)
        resolved[pending] = False
        return DecodeResult(predictions, resolved, stage_attempts=tuple(attempts))


register_decoder(
    "chain",
    ChainDecoder,
    aliases=["decoder-chain", "multi-level"],
    backend="cpu",
)
