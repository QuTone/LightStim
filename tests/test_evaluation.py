"""Verification, direct acceptance audits, and the Evaluation CLI."""

import hashlib
import json
import subprocess
import sys

import pytest
import stim

from lightstim import Evaluation
from lightstim.evaluation import RecordViolation
from lightstim.evaluation.__main__ import main


pytestmark = pytest.mark.smoke


def _boundary_example():
    # D0 is declared after the terminal measurement but only uses record 0.
    return stim.Circuit("""
        R 0 1 2
        CX 0 2 1 2
        MR 2
        X_ERROR(1) 0
        TICK
        MPP Z0*Z1
        DETECTOR rec[-2]
        DETECTOR rec[-1] rec[-2]
        M 0
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)


def test_snapshot_and_sparse_observable_references(tmp_path):
    source = tmp_path / "input.stim"
    source.write_text("R 0 1\nMPP !Z0*Z1\nOBSERVABLE_INCLUDE(3) rec[-1]\n")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    ev = Evaluation.from_stim(source)
    source.write_text("M 5")
    assert ev.verify().source_sha256 == digest
    assert Evaluation.from_stim(source).verify().source_sha256 != digest
    original = ev.circuit
    memory = Evaluation.from_stim(original)
    original.clear()
    memory.circuit.clear()
    memory.inspect().observable_records.clear()
    assert memory.inspect().observable_records == {3: (0,)}
    assert memory.verify().observable_references == {3: True}
    assert memory.verify().target_observables == (3,)
    with pytest.raises(ValueError, match="target_observables"):
        Evaluation.from_stim(ev.circuit, target_observables=[1])


def test_in_memory_noise_precision():
    circuits = [stim.Circuit(f"X_ERROR({p}) 0") for p in (0.12345671, 0.12345672)]
    assert len({Evaluation.from_stim(c).verify().source_sha256 for c in circuits}) == 2


def test_direct_audit_uses_record_availability_and_effective_policy():
    c = _boundary_example()
    early = Evaluation.from_stim(c, available_measurements=1, postselect_detectors=[0])
    assert early.inspect().detector_records == ((0,), (0, 1))
    assert early.verify().direct_postselection.status == "ok"
    assert early.run(shots=64, decoder=None).metrics.accepted == 64

    late = Evaluation.from_stim(c, available_measurements=1, postselect_detectors="all")
    assert late.audit_acceptance().violations == (RecordViolation("detector", 1, 1, "MPP"),)
    with pytest.warns(UserWarning, match="D1 uses measurement 1 from MPP"):
        result = late.run(shots=64, decoder=None)
    assert result.verification.direct_postselection == late.audit_acceptance()
    assert result.metrics.accepted == 0
    assert result.metrics.logical_error_rate is None

    deferred = Evaluation.from_stim(c, available_measurements=2, postselect_detectors="all")
    assert deferred.verify().direct_postselection.status == "ok"
    raw = Evaluation.from_stim(c, available_measurements=2, postselect_observables=[0])
    assert raw.audit_acceptance().violations == (RecordViolation("observable", 0, 2, "M"),)
    assert Evaluation.from_stim(c, postselect_detectors="all").audit_acceptance().status == "unknown"


def test_late_ancilla_readout_also_violates_the_boundary():
    circuit = stim.Circuit(str(_boundary_example()).replace("MPP Z0*Z1", "CX 0 2 1 2\nMR 2"))
    ev = Evaluation.from_stim(circuit, available_measurements=1, postselect_detectors=[1])
    with pytest.warns(UserWarning, match="D1 uses measurement 1 from MR"):
        assert ev.verify().direct_postselection.status == "violation"


def test_tag_override_and_verify_only():
    ev = Evaluation.from_stim(stim.Circuit("M 0\nDETECTOR[post-select] rec[-1]"), postselect_detectors=[])
    with pytest.warns(UserWarning, match="overrides"):
        report = ev.verify()
    assert report.tagged_detectors == (0,)
    assert report.postselect_detectors == ()
    assert report.overrides_tags
    assert report.observable_references == {}
    with pytest.raises(ValueError, match="target observable"):
        ev.run(shots=5)


def test_boundary_before_first_measurement_and_manual_count():
    circuit = stim.Circuit("TICK[live-boundary]\nM 0\nDETECTOR[post-select] rec[-1]")
    ev = Evaluation.from_stim(circuit)
    assert ev.inspect().live_boundary == 0
    assert ev.audit_acceptance().status == "violation"
    with pytest.raises(ValueError, match="D0 uses measurement 0"):
        ev.verify(evaluation_mode="live")
    with pytest.raises(ValueError, match="D0 uses measurement 0"):
        Evaluation(circuit, postselect_detectors=None, evaluation_mode="live").verify()
    with pytest.warns(UserWarning, match="overrides"):
        cleared = Evaluation(circuit, postselect_detectors=[], evaluation_mode="live").verify()
    assert cleared.postselect_detectors == () and cleared.postselect_source == "explicit"
    assert Evaluation.from_stim(circuit, available_measurements=0).audit_acceptance() == ev.audit_acceptance()
    with pytest.raises(ValueError, match="conflicts"):
        Evaluation.from_stim(circuit, available_measurements=1)


def test_live_requires_known_boundary_and_uses_the_resolved_selection():
    circuit = _boundary_example()
    ev = Evaluation(circuit, postselect_detectors=[0])
    assert ev.verify().direct_postselection.status == "unknown"
    with pytest.raises(ValueError, match="live-boundary.*available_measurements"):
        ev.run(shots=1, evaluation_mode="live")
    with pytest.raises(ValueError, match="evaluation_mode"):
        ev.verify(evaluation_mode="liv")
    # The declaration is after the MPP, but D0 needs only the first record.
    early = Evaluation(circuit, available_measurements=1, postselect_detectors=[0])
    assert early.verify(evaluation_mode="live").direct_postselection.status == "ok"
    late = Evaluation(circuit, available_measurements=1, postselect_detectors="all")
    with pytest.raises(ValueError, match="D1 uses measurement 1 from MPP"):
        late.verify(evaluation_mode="live")


@pytest.mark.parametrize("mode, conflict", [("live", "diagnostic"), ("diagnostic", "live")])
def test_one_task_mode_for_verification_and_sampling(mode, conflict):
    task = Evaluation.from_stim(
        _boundary_example(), postselect_detectors=[0], available_measurements=1, evaluation_mode=mode,
    )
    assert task.evaluation_mode == mode
    assert task.verify().evaluation_mode == task.verify(evaluation_mode=mode).evaluation_mode == mode
    assert task.run(shots=8, decoder=None).verification.evaluation_mode == mode
    with pytest.raises(ValueError, match="conflicts"):
        task.verify(evaluation_mode=conflict)
    with pytest.raises(ValueError, match="conflicts"):
        task.run(shots=8, decoder=None, evaluation_mode=conflict)


def test_live_task_cannot_silently_fall_back_to_diagnostic():
    circuit = _boundary_example()
    with pytest.raises(ValueError, match="evaluation_mode"):
        Evaluation(circuit, evaluation_mode="liv")
    task = Evaluation(circuit, evaluation_mode="live", postselect_detectors=[0])
    assert task.verify_causality().status == "unknown"
    with pytest.raises(ValueError, match="live-boundary"):
        task.verify()
    with pytest.raises(ValueError, match="live-boundary"):
        task.run(shots=8, decoder=None)

    default = Evaluation(circuit, available_measurements=1, postselect_detectors=[0])
    assert default.evaluation_mode == "diagnostic"
    assert default.verify(evaluation_mode="live").evaluation_mode == "live"
    assert default.verify().evaluation_mode == "diagnostic"


def test_equivalent_selection_preserves_tags_without_warning():
    circuit = stim.Circuit("M 0 1\nDETECTOR[post-select] rec[-2]\nDETECTOR[post-select] rec[-1]")
    assert not Evaluation.from_stim(circuit, postselect_detectors=[1, 0]).verify().overrides_tags
    assert not Evaluation.from_stim(circuit, postselect_detectors="all").verify().overrides_tags


def test_observable_tag_selects_final_xor_including_untagged_fragments():
    circuit = stim.Circuit("""
        REPEAT 2 {
            M 0
            OBSERVABLE_INCLUDE[post-select](3) rec[-1]
        }
        DETECTOR[post-select] rec[-1]
        TICK[live-boundary]
        M 1 2
        OBSERVABLE_INCLUDE(3) rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    ev = Evaluation(circuit, target_observables=[0])
    assert ev.inspect().tagged_observables == (3,)
    assert ev.inspect().observable_records[3] == (0, 1, 2)
    assert ev.audit_acceptance().violations == (RecordViolation("observable", 3, 2, "M"),)
    with pytest.raises(ValueError, match="L3 uses measurement 2 from M"):
        ev.run(shots=8, decoder=None, evaluation_mode="live")
    with pytest.warns(UserWarning, match="Observable selection overrides"):
        Evaluation(circuit, postselect_observables=[]).verify(evaluation_mode="live")
    circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(-2)], 3)
    report = Evaluation(circuit, target_observables=[0], postselect_observables=[3]).verify(
        evaluation_mode="live"
    )
    assert report.direct_postselection.status == "ok"
    assert report.postselect_detectors == (0,)
    assert not report.overrides_tags
    with pytest.raises(ValueError, match="postselect_observables"):
        Evaluation(circuit, postselect_observables="all")


@pytest.mark.parametrize("decoder", [None, "pymatching"])
def test_raw_observable_tag_override_is_independent_of_detectors(decoder):
    circuit = stim.Circuit("""
        M 0
        DETECTOR[post-select] rec[-1]
        X_ERROR(1) 1
        M !1 2
        OBSERVABLE_INCLUDE[post-select](0) rec[-2]
        OBSERVABLE_INCLUDE(1) rec[-1]
    """)
    ev = Evaluation(circuit, target_observables=[1])
    report = ev.verify()
    for selection in (None, "tagged"):
        inferred = Evaluation.from_stim(
            circuit, target_observables=[1], postselect_detectors=selection, postselect_observables=selection,
        )
        assert inferred.verify() == report
        assert inferred.run(shots=8, decoder=decoder).metrics.accepted == 0
    assert report.postselect_source == "tagged" and report.postselect_detectors == (0,)
    assert report.observable_references[0]
    assert report.postselect_observables == report.tagged_observables == (0,)
    assert report.observable_postselect_source == "tagged"
    assert ev.run(shots=8, decoder=decoder).metrics.accepted == 0
    with pytest.warns(UserWarning, match="Observable selection overrides"):
        result = Evaluation(circuit, postselect_observables=[], target_observables=[1]).run(
            shots=8, decoder=decoder)
    assert result.metrics.accepted == 8
    assert result.verification.postselect_detectors == (0,)
    assert result.verification.observable_postselect_source == "explicit"
    assert result.verification.overrides_tags
    with pytest.warns(UserWarning, match="filters target observables"):
        Evaluation(circuit).verify()


def test_cli_observable_tags_and_explicit_none(tmp_path, capsys):
    path = tmp_path / "selection.stim"
    path.write_text("X_ERROR(1) 0\nM 0 1\nOBSERVABLE_INCLUDE[post-select](0) rec[-2]\n"
                    "OBSERVABLE_INCLUDE(1) rec[-1]\n")
    args = ["run", str(path), "--shots", "4", "--decoder", "none", "--target-observables", "1"]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["metrics"]["accepted"] == 0
    with pytest.warns(UserWarning, match="Observable selection overrides"):
        assert main([*args, "--postselect-observables", "none"]) == 0
    assert json.loads(capsys.readouterr().out)["metrics"]["accepted"] == 4


def test_cli_uses_the_same_selection_for_audit_and_sampling(tmp_path, capsys):
    path = tmp_path / "marked.stim"
    path.write_text(str(_boundary_example()).replace("TICK", "TICK[live-boundary]")
                    .replace("DETECTOR rec[-2]", "DETECTOR[post-select] rec[-2]"))
    args = ["run", str(path), "--shots", "16", "--decoder", "none"]
    assert main(args) == 0
    tagged = json.loads(capsys.readouterr().out)
    assert tagged["metrics"]["accepted"] == 16
    assert tagged["verification"]["postselect_source"] == "tagged"
    assert tagged["verification"]["direct_postselection"]["status"] == "ok"
    with pytest.warns(UserWarning) as warnings:
        assert main([*args, "--postselect-detectors", "1"]) == 0
    assert any("overrides" in str(w.message) for w in warnings)
    assert any("D1 uses measurement 1 from MPP" in str(w.message) for w in warnings)
    overridden = json.loads(capsys.readouterr().out)
    assert overridden["metrics"]["accepted"] == 0
    report = overridden["verification"]
    assert report["live_boundary"] == report["available_measurements"] == 1
    assert report["tagged_detectors"] == [0] and report["postselect_detectors"] == [1]
    assert report["postselect_source"] == "explicit" and report["overrides_tags"]
    assert report["direct_postselection"]["status"] == "violation"


@pytest.mark.parametrize("annotation", ["DETECTOR", "OBSERVABLE_INCLUDE(0)"])
def test_invalid_parity_fails_before_sampling(annotation):
    ev = Evaluation.from_stim(stim.Circuit(f"H 0\nM 0\n{annotation} rec[-1]"))
    with pytest.raises(ValueError, match="non-deterministic"):
        ev.verify()


def test_unsupported_inputs_and_empty_budgets():
    with pytest.raises(ValueError, match="sweep bits"):
        Evaluation.from_stim(stim.Circuit("CX sweep[0] 0"))
    with pytest.raises(ValueError, match="Observable width"):
        Evaluation.from_stim(stim.Circuit("M 0\nOBSERVABLE_INCLUDE(100000000) rec[-1]"))
    ev = Evaluation.from_stim(_boundary_example())
    with pytest.raises(ValueError, match="seed"):
        ev.run(shots=1, decoder=None, seed=-1)
    for settings in (dict(shots=0), dict(shots=True), dict(shots=1, batch_size=0)):
        with pytest.raises(ValueError, match="positive integers"):
            ev.run(**settings)


def test_cli_live_verify_and_run(tmp_path, capsys):
    path = tmp_path / "input.stim"
    _boundary_example().to_file(path)
    options = [str(path), "--available-measurements", "1", "--evaluation-mode", "live",
               "--postselect-detectors"]
    assert main(["verify", *options, "0"]) == 0
    assert json.loads(capsys.readouterr().out)["evaluation_mode"] == "live"
    run = ["--shots", "10", "--decoder", "none"]
    assert main(["run", *options, "0", *run]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["verification"]["evaluation_mode"] == "live"
    assert result["metrics"] == dict(shots=10, accepted=10, scored=10, unscored=0, errors=10,
                                     acceptance_rate=1, logical_error_rate=1)
    for action in (["verify", *options, "1"], ["run", *options, "1", *run]):
        with pytest.raises(SystemExit) as exc:
            main(action)
        assert exc.value.code == 2
        output = capsys.readouterr()
        assert not output.out
        assert "D1 uses measurement 1 from MPP" in output.err


def test_cli_verify_and_run(tmp_path, capsys):
    path = tmp_path / "boundary.stim"
    _boundary_example().to_file(path)
    options = [str(path), "--postselect-detectors", "all", "--available-measurements", "1"]
    with pytest.warns(UserWarning):
        assert main(["verify", *options]) == 1
    check = json.loads(capsys.readouterr().out)
    assert check["direct_postselection"]["violations"] == [
        {"kind": "detector", "index": 1, "measurement": 1, "gate": "MPP"}
    ]
    with pytest.warns(UserWarning):
        assert main(["run", *options, "--shots", "10", "--decoder", "none"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["verification"] == check
    assert result["metrics"] == dict(shots=10, accepted=0, errors=0,
                                      acceptance_rate=0, logical_error_rate=None)
    with pytest.raises(SystemExit) as exc:
        main(["verify", str(path), "--postselect-detectors", "0,9"])
    assert exc.value.code == 2
    assert "invalid index" in capsys.readouterr().err


def test_installed_module_entry_point(tmp_path):
    path = tmp_path / "memory.stim"
    c = stim.Circuit.generated("repetition_code:memory", distance=3, rounds=3)
    c.to_file(path)
    result = subprocess.run(
        [sys.executable, "-m", "lightstim.evaluation", "run", str(path),
         "--shots", "13", "--seed", "37", "--postselect-detectors", "none"],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(result.stdout)["metrics"] == dict(
        shots=13, accepted=13, errors=0, acceptance_rate=1.0, logical_error_rate=0.0,
    )
