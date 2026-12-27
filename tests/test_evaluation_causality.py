"""Record availability for a live decision and the subsequent terminal recovery."""

import json

import pymatching
import pytest

from lightstim import Evaluation
from lightstim.evaluation import ComplementaryGap, GapRejection, LogicalIntent, RecordViolation
from lightstim.evaluation.__main__ import main
from lightstim.noise import NoiseConfig
from lightstim.protocols.gate_teleport import SGateTeleportExperiment

from .test_evaluation_pipeline import _rotated_memory


pytestmark = pytest.mark.smoke


def _gap(*detectors):
    return GapRejection(2, gap=ComplementaryGap(detector_indices=detectors))


def test_delivery_can_precede_the_live_marker():
    circuit = _rotated_memory(live_boundary=True)
    normal = Evaluation(circuit, postselect_detectors=[19])
    assert normal.inspect().detector_records[19] == (15, 23)
    assert normal.verify_causality().available_measurements == 24
    assert normal.verify(evaluation_mode="live").direct_postselection.status == "ok"

    intent = LogicalIntent("+Z", delivery_tick=15)
    early = Evaluation(circuit, postselect_detectors=[19], logical_intent=intent)
    report = early.verify_causality()
    assert report.status == "violation"
    assert report.live_boundary == 24 and report.delivery_tick == 15
    assert report.available_measurements == report.delivery_measurements == 16
    assert report.direct_postselection == early.audit_acceptance()
    assert report.direct_postselection.violations == (RecordViolation("detector", 19, 23, "M"),)
    assert early.available_detector_indices == tuple(range(12))
    with pytest.warns(UserWarning, match="D19 uses measurement 23"):
        assert early.verify().direct_postselection == report.direct_postselection
    with pytest.raises(ValueError, match="D19 uses measurement 23"):
        early.run(shots=8, evaluation_mode="live")


@pytest.mark.parametrize("tick", [15, 16])
def test_same_records_at_distinct_ticks_allow_the_same_gap_inputs(tick):
    # The next round starts at TICK 16 without any intervening measurements.
    intent = LogicalIntent("+Z", delivery_tick=tick)
    ev = Evaluation(_rotated_memory(), postselect_detectors=[11], logical_intent=intent)
    report = ev.verify_causality(soft_postselection=_gap(19))
    assert report.available_measurements == report.delivery_measurements == 16
    assert report.direct_postselection.status == "ok"
    assert report.status == report.gap_inputs.status == "violation"
    assert report.gap_inputs.violations == (RecordViolation("detector", 19, 23, "M"),)
    with pytest.warns(UserWarning, match="D19 uses measurement 23"):
        assert ev.verify(soft_postselection=_gap(19)).gap_inputs == report.gap_inputs
    with pytest.raises(ValueError, match="D19 uses measurement 23"):
        ev.verify(evaluation_mode="live", soft_postselection=_gap(19))
    valid = ev.verify(evaluation_mode="live", soft_postselection=_gap(*range(12)))
    assert valid.gap_inputs.status == "ok"


def test_unknown_availability_differs_from_an_empty_record_set():
    circuit = _rotated_memory()
    unknown = Evaluation(circuit, postselect_detectors=[19])
    report = unknown.verify_causality(soft_postselection=_gap(11))
    assert report.status == report.direct_postselection.status == report.gap_inputs.status == "unknown"
    assert report.available_measurements is None and report.available_records is None
    assert report.delivery_measurements is None
    with pytest.raises(ValueError, match="available_records"):
        unknown.verify(evaluation_mode="live")

    empty = Evaluation(circuit, available_records=[], postselect_detectors=[19])
    report = empty.verify_causality(soft_postselection=_gap(11))
    assert report.available_records == empty.available_detector_indices == ()
    assert report.status == report.direct_postselection.status == report.gap_inputs.status == "violation"
    assert [v.measurement for v in report.direct_postselection.violations] == [15, 23]
    assert [v.measurement for v in report.gap_inputs.violations] == [7, 15]


def test_same_tick_teleportation_readouts_can_have_different_permissions():
    circuit = SGateTeleportExperiment(distance=3, method="cnot_trans", state_prep="logical_gate").build()
    # Hypothetical access policy for this schedule. The terminal readouts share
    # a layer. Of these terminal bits, only the resource readouts are visible.
    allowed = [*range(216), *range(229, 242)]
    ev = Evaluation(circuit, available_records=allowed, postselect_detectors=[210])
    records = ev.inspect()
    assert records.detector_records[204] == (192, 194, 216, 217, 219)
    assert records.detector_records[210] == (206, 229, 232, 234)
    assert ev.available_detector_indices == (*range(204), *range(210, 216))
    report = ev.verify_causality(soft_postselection=_gap(204))
    assert report.available_records == tuple(allowed)
    assert report.direct_postselection.status == "ok"
    assert report.status == report.gap_inputs.status == "violation"
    assert [v.measurement for v in report.gap_inputs.violations] == [216, 217, 219]
    assert ev.verify(evaluation_mode="live", soft_postselection=_gap(210)).gap_inputs.status == "ok"

    raw = Evaluation(circuit, available_records=allowed, postselect_observables=[0])
    assert raw.verify_causality().direct_postselection.violations == tuple(
        RecordViolation("observable", 0, m, "MX") for m in (216, 221, 226)
    )


def test_sparse_acceptance_preserves_full_syndrome_for_final_recovery():
    circuit = _rotated_memory(
        live_boundary=True, noise_model="circuit_level", noise_params=NoiseConfig(p_meas=0.02),
    )
    allowed = [15, 23]
    ev = Evaluation(circuit, available_records=allowed, postselect_detectors=[19])
    allowed.clear()
    assert ev.available_detector_indices == (19,)
    assert ev.verify_causality().status == "ok"
    det, obs = circuit.compile_detector_sampler(seed=17).sample(512, separate_observables=True)
    keep = ~det[:, 19]
    assert 0 < keep.sum() < len(det)
    model = circuit.detector_error_model(decompose_errors=True)
    predictions = pymatching.Matching.from_detector_error_model(model).decode_batch(det[keep])[:, 0]
    assert predictions.any()
    result = ev.run(shots=len(det), seed=17, decoder="pymatching", evaluation_mode="live")
    assert result.verification.available_records == (15, 23)
    assert result.verification.available_measurements is None
    assert result.metrics.scored == result.metrics.accepted == keep.sum()
    assert result.metrics.errors == (predictions != obs[keep, 0]).sum()


def test_explicit_records_cannot_extend_a_deadline_or_override_a_count():
    circuit = _rotated_memory(live_boundary=True)
    with pytest.raises(ValueError, match="available_records"):
        Evaluation(circuit, available_records=[24])
    with pytest.raises(ValueError, match="available_records"):
        Evaluation(circuit, available_records=[16], logical_intent=LogicalIntent("+Z", delivery_tick=15))
    with pytest.raises(ValueError, match="available_records"):
        Evaluation(circuit, available_records=[15], available_measurements=24)
    with pytest.raises(ValueError, match="available_records"):
        Evaluation(circuit).inspect().audit(
            detector_indices=[20], observable_indices=[], available_records=range(33),
        )


def test_gap_with_overridden_inputs_cannot_be_audited_as_the_builtin():
    class OtherRejection(GapRejection):
        def compile(self, circuit, **kwargs):
            return lambda det: ~det[:, 20]

    class OtherGap(ComplementaryGap):
        pass

    ev = Evaluation(_rotated_memory(live_boundary=True))
    for rule in [OtherRejection(2, gap=ComplementaryGap(detector_indices=[19])),
                 GapRejection(2, gap=OtherGap(detector_indices=[19]))]:
        with pytest.raises(TypeError, match="GapRejection"):
            ev.verify_causality(soft_postselection=rule)
        with pytest.raises(TypeError, match="GapRejection"):
            ev.run(shots=4, decoder=None, evaluation_mode="live", soft_postselection=rule)


def test_cli_visibility_is_an_explicit_set_of_record_ids(tmp_path, capsys):
    path = tmp_path / "memory.stim"
    _rotated_memory(live_boundary=True).to_file(path)
    args = ["verify", str(path), "--postselect-detectors", "19", "--available-records"]
    assert main([*args, "23,15", "--evaluation-mode", "live"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["available_records"] == [15, 23] and report["available_measurements"] is None
    with pytest.warns(UserWarning, match="D19"):
        assert main([*args, "none"]) == 1
    assert json.loads(capsys.readouterr().out)["direct_postselection"]["status"] == "violation"
    with pytest.raises(SystemExit):
        main([*args, "23,15", "--available-measurements", "24"])
