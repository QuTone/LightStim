"""Acceptance and decoded loss for one observed physical branch."""
from __future__ import annotations

from collections.abc import Callable, Sequence
import math

import numpy as np
import stim

from lightstim.simulation.decoder_backend._accounting import observable_ids, validate_indices, validate_targets
from lightstim.simulation.decoder_backend.config import DecoderConfig
from lightstim.simulation.decoder_backend.core import DecoderContext, compile_decoder
from lightstim.simulation.decoder_backend.registry import get_decoder


BranchLoss = Callable[[tuple[bool, ...], tuple[float, ...]], float]


def bit_mask(values: Sequence[int]) -> int:
    return sum(1 << i for i in values)


def reference_bits(bits: Sequence[bool] | None, width: int, name: str) -> tuple[bool, ...]:
    if bits is None:
        return (False,) * width
    result = tuple(bits)
    if len(result) != width or any(b not in (False, True) for b in result):
        raise ValueError(f"{name} must contain {width} bits")
    return tuple(map(bool, result))


def _has_mle_deadline(decoder) -> bool:
    """Inspect the resolved solver, including aliases and fallback chains."""
    from lightstim.simulation.decoder_backend.decoders.chain import ChainDecoder
    from lightstim.simulation.decoder_backend.decoders.mle_ilp import MleIlpDecoder

    if isinstance(decoder, ChainDecoder):
        return any(_has_mle_deadline(stage) for stage in decoder._stage_decoders)
    return isinstance(decoder, MleIlpDecoder) and float(decoder.params.get("time_limit", 0)) > 0


class BranchScorer:
    def __init__(
        self, circuit: stim.Circuit, *, physical_clifford: bool, allow_gauge_detectors: bool,
        decoder_config: DecoderConfig | None, decoder_model: stim.DetectorErrorModel | None,
        detectors: Sequence[int], raw_observables: Sequence[int] | None,
        corrected_observables: Sequence[int] | None, targets: Sequence[int] | None,
        loss: BranchLoss | None, score_parity: bool,
    ):
        nd, no = circuit.num_detectors, circuit.num_observables
        declared = set(observable_ids(circuit))
        self.detector_mask = bit_mask(validate_indices(detectors, range(nd), "post_select_detector_indices"))
        self.raw_mask = bit_mask(validate_indices(raw_observables, declared, "post_select_observable_indices"))
        self.corrected_mask = bit_mask(validate_indices(
            corrected_observables, declared, "post_select_corrected_observable_indices",
        ))
        # A circuit without OBS can still be used for acceptance or decoder
        # failures. A custom loss may also explicitly request just the probes.
        if loss is not None and targets is not None and len(targets) == 0:
            targets = ()
        elif no or targets is not None:
            targets = validate_targets(circuit, targets, declared=declared)
        self.targets = range(no) if targets is None else targets
        self.target_mask = (1 << no) - 1 if targets is None else bit_mask(self.targets)
        self.loss = loss
        self.score_parity = score_parity
        self.compiled = None
        self.failure_policy = "ignore"
        self.has_mle_deadline = False
        self.predictions: dict[int, tuple[int, bool]] = {}
        self.detector_bytes = (nd + 7) // 8
        self.num_detectors = nd

        if decoder_model is not None and (decoder_model.num_detectors != nd or decoder_model.num_observables != no):
            raise ValueError("decoder_model must match the physical detector and observable counts")
        if decoder_config is None:
            if decoder_model is not None:
                raise ValueError("decoder_model requires decoder_config")
            return
        if decoder_model is None and not physical_clifford:
            if nd or no:
                raise ValueError(
                    "A decoder for a Clifford+T circuit with detector or frame bits requires an explicit decoder_model"
                )
            decoder_model = stim.DetectorErrorModel()
        decoder = get_decoder(decoder_config.name, backend=decoder_config.backend, **decoder_config.params)
        context = DecoderContext(
            circuit if physical_clifford else None, dem=decoder_model,
            allow_gauge_detectors=allow_gauge_detectors,
        )
        self.compiled = compile_decoder(decoder, context)
        self.has_mle_deadline = _has_mle_deadline(decoder)
        self.failure_policy = decoder_config.on_decode_failure

    def prediction(self, syndrome: int) -> tuple[int, bool]:
        if self.compiled is None:
            return 0, True
        if syndrome not in self.predictions:
            packed = np.frombuffer(syndrome.to_bytes(self.detector_bytes, "little"), dtype=np.uint8)
            row = np.unpackbits(packed, count=self.num_detectors, bitorder="little")
            result = self.compiled.decode_batch(row[None, :])
            output = np.packbits(result.predictions[0], bitorder="little")
            success = result.converged is None or bool(result.converged[0])
            self.predictions[syndrome] = int.from_bytes(output.tobytes(), "little"), success
        return self.predictions[syndrome]

    def score(self, syndrome: int, observables: int, expectations: tuple[float, ...]) -> tuple[bool, float]:
        if syndrome & self.detector_mask or observables & self.raw_mask:
            return False, 0.
        prediction, success = self.prediction(syndrome)
        if not success and self.failure_policy != "ignore":
            keep = self.failure_policy == "error"
            return keep, float(keep)
        corrected = observables ^ prediction
        if corrected & self.corrected_mask:
            return False, 0.
        if self.loss is None:
            residual = corrected & self.target_mask
            return True, float(residual.bit_count() % 2 if self.score_parity else bool(residual))
        bits = tuple(bool(corrected & (1 << i)) for i in self.targets)
        value = float(self.loss(bits, expectations))
        if not math.isfinite(value) or not -1e-12 <= value <= 1 + 1e-12:
            raise ValueError(f"Branch loss must be finite and in [0, 1], received {value}")
        return True, min(1., max(0., value))
