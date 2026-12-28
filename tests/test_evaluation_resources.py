"""Tick and qubit-tick accounting for full attempts and serial retries."""

import json
from dataclasses import asdict

import numpy as np
import pytest
import stim

from lightstim import Evaluation
from lightstim.evaluation import LogicalIntent
from lightstim.evaluation.__main__ import main
from lightstim.protocols.memory import MemoryExperiment
from lightstim.qec_code.surface_code.rotated import (
    RotatedSurfaceCode,
    RotatedSurfaceCodeExtractionBlock,
)


pytestmark = pytest.mark.smoke


@pytest.fixture(scope="module")
def memory():
    return Evaluation(_memory())


def _memory(**labels):
    return MemoryExperiment(
        qec_patch=RotatedSurfaceCode(distance=3),
        extraction_block_class=RotatedSurfaceCodeExtractionBlock,
        rounds=3, basis="Z", live_boundary=True, **labels,
    ).build()


def test_estimation_without_an_allocation_model(memory):
    report = memory.estimate_resources()
    assert report.until == "end"
    assert report.full_run.ticks == 25  # 24 separators, then transversal readout
    assert asdict(report.full_run) == {"ticks": 25, "qubit_ticks": None}
    assert report.per_attempt == report.full_run
    assert report.acceptance_rate is None
    assert report.per_output is None


def test_live_boundary_ends_before_readout(memory):
    report = memory.estimate_resources(
        until="live_boundary", active_qubits=17, acceptance_rate=1,
    )
    assert report.until == "live_boundary"
    assert report.full_run.ticks == 24
    assert report.full_run.qubit_ticks == 408
    assert report.per_output == report.per_attempt == report.full_run
    for boundary in ("live-boundary", 23):
        assert memory.estimate_resources(until=boundary, active_qubits=17).full_run == report.full_run


def test_delivery_and_visibility_have_separate_endpoints(memory):
    with pytest.raises(ValueError, match="declared logical delivery"):
        memory.estimate_resources(until="delivery")
    early = Evaluation(memory.circuit, logical_intent=LogicalIntent("+Z", delivery_tick=15))
    assert early.estimate_resources(until="delivery").full_run.ticks == 16
    assert early.estimate_resources(until="live_boundary").full_run.ticks == 24


def test_named_boundary_includes_empty_layer_and_resolves_repeats():
    # Parser fixture with no physical operations, so the closing idle TICK matters.
    ev = Evaluation(stim.Circuit("REPEAT 2 {\n TICK[round]\n}\nTICK[final]\nTICK"))
    assert ev.estimate_resources(until="final", active_qubits=2).full_run.qubit_ticks == 6
    assert ev.estimate_resources(until=0).full_run.ticks == 1
    assert ev.estimate_resources(until=np.int64(1)).full_run.ticks == 2
    with pytest.raises(ValueError, match="round"):
        ev.estimate_resources(until="round")
    with pytest.raises(ValueError, match="Last stage"):
        ev.estimate_resources(until="final", stage_acceptance=[(2, 1)])


def _cost(cost):
    return cost.ticks, cost.qubit_ticks


def test_early_stop_only_charges_readout_to_surviving_attempts(memory):
    # Only the nine data qubits are still allocated during readout.
    schedule = dict(active_qubits=[17] * 24 + [9])
    late = memory.estimate_resources(**schedule, acceptance_rate=0.125)
    early = memory.estimate_resources(**schedule, stage_acceptance=[(24, 0.5), (25, 0.25)])
    assert early.acceptance_rate == late.acceptance_rate == pytest.approx(0.125)
    for cost in (early.full_run, late.full_run, late.per_attempt):
        assert _cost(cost) == pytest.approx((25, 417))
    assert _cost(early.per_attempt) == pytest.approx((24.5, 412.5))
    # Eight attempts per output, with four readouts under early stopping.
    assert _cost(early.per_output) == pytest.approx((196, 3300))
    assert _cost(late.per_output) == pytest.approx((200, 3336))


def test_zero_acceptance_still_reports_work_done(memory):
    late = memory.estimate_resources(acceptance_rate=0)
    early = memory.estimate_resources(stage_acceptance=[(8, 0), (25, 1)])
    assert late.per_attempt.ticks == 25
    assert early.per_attempt.ticks == 8
    assert early.acceptance_rate == late.acceptance_rate == 0
    assert early.per_output is late.per_output is None


@pytest.mark.parametrize("source, ticks", [
    ("", 0),
    ("R 0\nTICK\nTICK\nM 0", 3),
    ("M 0\nTICK\nDETECTOR rec[-1]\nMPAD 0 1\nX_ERROR(0.1) 3", 1),
    ("REPEAT 2 {\n H 0\n TICK\n H 1\n}", 3),
])
def test_tick_parser_counts_idle_intervals_and_a_final_physical_layer(source, ticks):
    report = Evaluation(stim.Circuit(source)).estimate_resources()
    assert report.full_run.ticks == ticks
    assert report.full_run.qubit_ticks is None


def test_tick_parser_counts_distinct_physical_targets():
    ev = Evaluation(stim.Circuit("MPP Z3*Z9 Z9*Z17\nH 25"))
    cost = ev.estimate_resources(active_qubits=4).full_run
    assert cost.qubit_ticks == 4
    with pytest.raises(ValueError):
        ev.estimate_resources(active_qubits=3)


def test_record_count_alone_does_not_locate_a_tick():
    marked = Evaluation(stim.Circuit("M 0 1 2\nTICK[live-boundary]\nH 3"))
    assert marked.inspect().live_boundary == 3
    assert marked.estimate_resources(until="live_boundary").full_run.ticks == 1
    ev = Evaluation(stim.Circuit("M 0\nTICK\nH 1"), available_measurements=1)
    with pytest.raises(ValueError):
        ev.estimate_resources(until="live_boundary")


@pytest.mark.parametrize("settings", [
    {"until": "start"},
    {"until": -1},
    {"until": 24},
    {"until": True},
    {"until": 0.5},
    {"active_qubits": [17] * 24},
    {"active_qubits": [17] * 24 + [8]},
    {"active_qubits": 17.5},
    {"active_qubits": [17] * 24 + [-1]},
    {"active_qubits": True},
    {"active_qubits": 10**500},
    {"acceptance_rate": False},
    {"acceptance_rate": float("nan")},
    {"acceptance_rate": -0.1},
    {"acceptance_rate": 1.1},
    {"acceptance_rate": 0.5, "stage_acceptance": [(25, 0.5)]},
    {"stage_acceptance": []},
    {"stage_acceptance": [(8, 0.5), (8, 0.5), (25, 1)]},
    {"stage_acceptance": [(24, 1)]},
    {"stage_acceptance": [(25, 1.5)]},
    {"stage_acceptance": [(8, 1e-200), (25, 1e-200)]},
    {"stage_acceptance": [(8, 1, 0), (25, 1)]},
])
def test_invalid_resource_settings(memory, settings):
    with pytest.raises(ValueError):
        memory.estimate_resources(**settings)


def test_cli_resources_matches_python(memory, tmp_path, capsys):
    path = tmp_path / "memory.stim"
    memory.circuit.to_file(path)
    counts = np.array([17] * 24 + [9])
    expected = memory.estimate_resources(
        active_qubits=counts, stage_acceptance=[(24, .5), (25, .25)],
    )
    assert main([
        "resources", str(path),
        "--active-qubits", ",".join(map(str, counts)),
        "--stage-acceptance", "24=0.5", "--stage-acceptance", "25=0.25",
    ]) == 0
    assert json.loads(capsys.readouterr().out) == asdict(expected)
    assert main(["resources", str(path), "--until", "live_boundary",
                 "--active-qubits", "17", "--acceptance-rate", "0"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["full_run"]["qubit_ticks"] == 408
    assert data["per_output"] is None
    assert data["per_attempt"] == {"ticks": 24, "qubit_ticks": 408}
    for option, value, ticks in [("--until", "live-boundary", 24), ("--until-tick", "7", 8)]:
        assert main(["resources", str(path), option, value]) == 0
        assert json.loads(capsys.readouterr().out)["full_run"]["ticks"] == ticks
    with pytest.raises(SystemExit) as err:
        main(["resources", str(path), "--stage-acceptance", "24=0.5"])
    assert err.value.code == 2
    assert "Last stage" in capsys.readouterr().err


def test_cli_named_decisions_and_early_cutoff(tmp_path, capsys):
    path = tmp_path / "named.stim"
    _memory(round_end_tags=("first", None, None), postselect_groups=("first", None, "last")).to_file(path)
    assert main(["resources", str(path), "--until", "first"]) == 0
    assert json.loads(capsys.readouterr().out)["full_run"]["ticks"] == 8
    options = [str(path), "--evaluation-mode", "live",
               "--decision-stage", "first", "--decision-stage", "live-boundary=last"]
    assert main(["verify", *options]) == 0
    audit = json.loads(capsys.readouterr().out)
    first, last = audit["stages"]
    assert first["boundary"]["tick"] == 7
    assert first["boundary"]["end_tick"] == 8
    assert first["postselect_detectors"] == list(range(4))
    assert last["postselect_detectors"] == list(range(12, 20))
    assert first["status"] == last["status"] == "ok"
    assert main(["run", *options, "--shots", "9", "--batch-size", "4", "--decoder", "none"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["verification"] == audit
    assert result["metrics"]["accepted"] == 9
    assert [s["decision_tick"] for s in result["stages"]] == ["first", "live-boundary"]
    for row in result["stages"]:
        assert row["entered"] == row["passed"] == 9
        assert row["conditional_rate"] == row["cumulative_rate"] == 1
        assert row["rejected"] == 0

    # Swapping the groups leaks third-round records into the first decision.
    with pytest.warns(UserWarning, match="Decision stage"):
        assert main(["verify", str(path), "--decision-stage", "first=last",
                     "--decision-stage", "live-boundary=first"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["stages"][0]["status"] == "violation"
    assert report["direct_postselection"]["status"] == "ok"

    with pytest.warns(UserWarning, match="override"):
        assert main(["verify", str(path), "--postselect-detectors", "first"]) == 0
    assert json.loads(capsys.readouterr().out)["postselect_detectors"] == list(range(4))
    with pytest.raises(SystemExit) as err:
        main(["verify", str(path), "--postselect-detectors", "missing"])
    assert err.value.code == 2


def test_cli_omits_unused_stages_and_rejects_ambiguous_arguments(memory, tmp_path, capsys):
    path = tmp_path / "memory.stim"
    memory.circuit.to_file(path)
    assert main(["run", str(path), "--shots", "4", "--decoder", "none"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert "stages" not in result and "stages" not in result["verification"]
    for action, options in [
        ("resources", ["--until", "end", "--until-tick", "7"]),
        ("verify", ["--decision-stage", "early="]),
        ("verify", ["--decision-stage", "early", "--postselect-detectors", "all"]),
    ]:
        with pytest.raises(SystemExit) as err:
            main([action, str(path), *options])
        assert err.value.code == 2
