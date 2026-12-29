"""Use measured live delivery rates for a single decision or several stages."""

import numpy as np
import pytest

from lightstim import Evaluation
from lightstim.evaluation import ComplementaryGap, GapRejection, LogicalIntent
from lightstim.simulation.decoder_backend import DecoderConfig, registry
from lightstim.simulation.decoder_backend.external import ExternalDecoder

from .test_evaluation_pipeline import _rotated_memory
from .test_evaluation_stages import STAGES, _memory


pytestmark = pytest.mark.smoke


def test_live_cost_uses_gap_survivors_even_when_recovery_scores_none(monkeypatch):
    class NoPrediction(ExternalDecoder):
        output_type = "observables"

        def decode_batch(self, syndromes):
            assert syndromes.shape[1] == 24  # Includes the four terminal checks.
            return np.zeros((len(syndromes), 1), dtype=np.uint8), np.zeros(len(syndromes), dtype=bool)

    monkeypatch.setitem(registry._decoder_registry, "no-prediction", {"cpu": NoPrediction})
    decoder = DecoderConfig("no-prediction", on_decode_failure="discard")
    circuit = _memory(idle=.003)
    single = Evaluation(circuit, evaluation_mode="live")
    staged = Evaluation(circuit, stages=STAGES, evaluation_mode="live")
    rule = GapRejection(2, gap=ComplementaryGap(detector_indices=single.available_detector_indices))
    settings = dict(shots=512, seed=12, decoder=decoder, soft_postselection=rule)
    with pytest.warns(UserWarning, match="Decoder discarded"):
        result = single.run(**settings)
        other = staged.run(**settings)
    m = result.metrics
    assert m == other.metrics
    assert 0 < m.accepted == m.unscored == other.stages[-1].passed < m.shots
    assert m.scored == 0 and m.logical_error_rate is m.ler_interval() is None
    last = other.stages[-1]
    assert last.entered == other.stages[-2].passed
    assert last.conditional_rate == m.accepted / last.entered
    options = dict(until="live-boundary", active_qubits=17)
    cost = single.estimate_resources(**options, result=result)
    assert cost == staged.estimate_resources(**options, result=other)
    assert cost == single.estimate_resources(**options, acceptance_rate=m.acceptance_rate)
    assert cost.per_output.qubit_ticks == pytest.approx(408 * m.shots / m.accepted)


def test_single_decision_checks_policy_and_cutoff():
    circuit = _rotated_memory(live_boundary=True)
    task = Evaluation(circuit, available_records=[0, 1])
    result = task.run(shots=16, evaluation_mode="live")
    assert task.estimate_resources(result=result).per_output.ticks == 25
    assert task.estimate_resources(result=result, until="live_boundary").per_output.ticks == 24
    # Restricting visibility to early records does not move the live marker.
    with pytest.raises(ValueError, match="precedes the live boundary"):
        task.estimate_resources(result=result, until=15)
    with pytest.raises(ValueError, match="settings do not match"):
        Evaluation(circuit).estimate_resources(result=result)
    with pytest.raises(ValueError, match="live result"):
        task.estimate_resources(result=task.run(shots=16))
    with pytest.raises(ValueError, match="staged"):
        task.estimate_resources(result=result, stop_on_rejection="immediate")


def test_visible_prefix_alone_cannot_locate_delivery():
    circuit = _rotated_memory()
    task = Evaluation(circuit, evaluation_mode="live", available_measurements=16)
    result = task.run(shots=16)
    assert task.estimate_resources(result=result).per_output.ticks == 25
    with pytest.raises(ValueError, match="prefix estimate"):
        task.estimate_resources(result=result, until=15)
    declared = Evaluation(circuit, evaluation_mode="live", logical_intent=LogicalIntent("+Z", delivery_tick=15))
    result = declared.run(shots=16)
    assert declared.estimate_resources(result=result, until="delivery").per_output.ticks == 16
    with pytest.raises(ValueError, match="precedes logical delivery"):
        declared.estimate_resources(result=result, until=14)
