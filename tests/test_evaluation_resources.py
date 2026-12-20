"""Time and space-time accounting for full attempts and serial retries."""

import json
from dataclasses import asdict

import numpy as np
import pytest
import stim

from lightstim import Evaluation
from lightstim.evaluation.__main__ import main
from lightstim.protocols.memory import MemoryExperiment
from lightstim.qec_code.surface_code.rotated import (
    RotatedSurfaceCode,
    RotatedSurfaceCodeExtractionBlock,
)


pytestmark = pytest.mark.smoke


@pytest.fixture(scope="module")
def memory():
    return Evaluation(MemoryExperiment(
        qec_patch=RotatedSurfaceCode(distance=3),
        extraction_block_class=RotatedSurfaceCodeExtractionBlock,
        rounds=3, basis="Z", live_boundary=True,
    ).build())


def test_estimation_without_a_time_or_allocation_model(memory):
    report = memory.estimate_resources()
    assert report.until == "end"
    assert report.full_run.ticks == 25  # 24 separators, then transversal readout
    assert report.full_run.seconds is None
    assert report.full_run.qubit_ticks is None
    assert report.full_run.qubit_seconds is None
    assert report.per_attempt == report.full_run
    assert report.acceptance_rate is None
    assert report.per_output is None


def test_live_boundary_ends_before_readout(memory):
    report = memory.estimate_resources(
        until="live_boundary", active_qubits=17, seconds_per_tick=2e-6, acceptance_rate=1,
    )
    assert report.until == "live_boundary"
    assert report.full_run.ticks == 24
    assert report.full_run.qubit_ticks == 408
    assert report.full_run.seconds == pytest.approx(48e-6)
    assert report.full_run.qubit_seconds == pytest.approx(816e-6)
    assert report.per_output == report.per_attempt == report.full_run


def _cost(cost):
    return cost.ticks, cost.seconds, cost.qubit_ticks, cost.qubit_seconds


def test_early_stop_only_charges_readout_to_surviving_attempts(memory):
    # The readout uses nine data qubits for three times as long as a normal tick.
    schedule = dict(active_qubits=[17] * 24 + [9], seconds_per_tick=[1e-6] * 24 + [3e-6])
    late = memory.estimate_resources(**schedule, acceptance_rate=0.125)
    early = memory.estimate_resources(**schedule, stage_acceptance=[(24, 0.5), (25, 0.25)])
    assert early.acceptance_rate == late.acceptance_rate == pytest.approx(0.125)
    for cost in (early.full_run, late.full_run, late.per_attempt):
        assert _cost(cost) == pytest.approx((25, 27e-6, 417, 435e-6))
    assert _cost(early.per_attempt) == pytest.approx((24.5, 25.5e-6, 412.5, 421.5e-6))
    # Eight attempts per output, with four readouts under early stopping.
    assert _cost(early.per_output) == pytest.approx((196, 204e-6, 3300, 3372e-6))
    assert _cost(late.per_output) == pytest.approx((200, 216e-6, 3336, 3480e-6))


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
    report = Evaluation(stim.Circuit(source)).estimate_resources(seconds_per_tick=0)
    assert report.full_run.ticks == ticks
    assert report.full_run.seconds == 0
    assert report.full_run.qubit_seconds is None


def test_tick_parser_counts_distinct_physical_targets():
    ev = Evaluation(stim.Circuit("MPP Z3*Z9 Z9*Z17\nH 25"))
    cost = ev.estimate_resources(active_qubits=4).full_run
    assert cost.qubit_ticks == 4
    assert cost.qubit_seconds is None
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
    {"active_qubits": [17] * 24},
    {"active_qubits": [17] * 24 + [8]},
    {"active_qubits": 17.5},
    {"seconds_per_tick": [1] * 26},
    {"seconds_per_tick": [1] * 24 + [-1]},
    {"seconds_per_tick": float("inf")},
    {"seconds_per_tick": 1e308},
    {"seconds_per_tick": True},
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
    durations = np.array([1e-6] * 24 + [3e-6])
    expected = memory.estimate_resources(
        active_qubits=counts, seconds_per_tick=durations, stage_acceptance=[(24, .5), (25, .25)],
    )
    assert main([
        "resources", str(path),
        "--active-qubits", ",".join(map(str, counts)),
        "--seconds-per-tick", ",".join(map(str, durations)),
        "--stage-acceptance", "24=0.5", "--stage-acceptance", "25=0.25",
    ]) == 0
    assert json.loads(capsys.readouterr().out) == asdict(expected)
    assert main(["resources", str(path), "--until", "live_boundary",
                 "--active-qubits", "17", "--acceptance-rate", "0"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["full_run"]["qubit_ticks"] == 408
    assert data["per_output"] is data["per_attempt"]["seconds"] is None
    with pytest.raises(SystemExit) as err:
        main(["resources", str(path), "--stage-acceptance", "24=0.5"])
    assert err.value.code == 2
    assert "Last stage" in capsys.readouterr().err
