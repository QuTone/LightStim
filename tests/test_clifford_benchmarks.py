"""Check benchmark routing, physical layouts and checkpoint identities."""

import csv
import sys

import pytest

from benchmarks.logical_ops import run_logical_ops as ops
from benchmarks.memory import run_memory as memory
from lightstim.noise.config import NoiseConfig
from lightstim.protocols import (
    ColorCodeCliffordExperiment,
    ColorCodeSteaneExperiment,
    MemoryExperiment,
    PQRMMemoryExperiment,
)
from lightstim.qec_code.color_code import ColorCode, ColorCodeMiddleOutBlock


def _noise():
    return NoiseConfig.from_spec({"model": "circuit_level", "p": 0.001})


def test_middle_out_lattices_have_distinct_checkpoints():
    rows = []
    for code in ("color", "color_488"):
        params = dict(distance=5, rounds=3, p=0.001, basis="X", se_circuit="middle_out")
        circuit, *_ = memory.build_circuit(code, **params)
        patch = ColorCode(distance=5, layout="rectangle",
                          lattice_family="488" if code == "color_488" else "666")
        expected = MemoryExperiment(qec_patch=patch, extraction_block_class=ColorCodeMiddleOutBlock,
                                    rounds=3, basis="X", noise_params=_noise())
        assert circuit == expected.build()
        rows.append(memory._task_key(dict(code=code, **params)))
    assert rows[0] != rows[1]


@pytest.mark.parametrize("setting", [{"basis": "Y"}, {"se_circuit": "bell_flagging"}, {"rounds": 1}])
def test_488_invalid_settings(setting):
    with pytest.raises(ValueError):
        memory.build_circuit("color_488", 3, 0.001, **setting)


def test_pqrm_encoded_memory():
    circuit, n, _, k = memory.build_circuit("pqrm_1_2_4", 3, 0.001, basis="Y", rounds=2)
    assert (n, k) == (15, 1)
    assert circuit == PQRMMemoryExperiment(4, basis="Y", rounds=2, noise_params=_noise()).build()


def test_memory_cli_decoder_and_rate_units(tmp_path, monkeypatch):
    pytest.importorskip("ldpc")
    path = tmp_path / "memory.csv"
    monkeypatch.setattr(sys, "argv", [
        "run_memory.py", "--codes", "color_488", "pqrm_1_2_4",
        "--distances", "3", "--rounds", "2", "--p-values", "0.001",
        "--max-shots", "4", "--batch-size", "4", "--num-workers", "1",
        "--output", str(path),
    ])
    memory.main()
    with path.open(newline="") as stream:
        color, pqrm = csv.DictReader(stream)
    assert color["se_circuit"] == "middle_out"
    assert color["logical_failure_rate_per_round"] == ""
    assert color["logical_failure_rate_per_round_se"] == ""
    assert color["block_failure_probability"] != ""
    assert pqrm["decoder_name"] == "bposd"
    assert pqrm["logical_failure_rate_per_round"] != ""


def test_color_tasks_record_each_schedule(tmp_path):
    schedules = ("bell_flagging", "time_multiplexing")
    tasks = ops.build_tasks("color_S_DAG", [3], [0.001], 2, color_se_circuits=schedules)
    assert len(tasks) == 2
    path = tmp_path / "sweep.csv"
    for (circuit, meta), schedule in zip(tasks, schedules, strict=True):
        assert meta["se_circuit"] == schedule
        assert (meta["init_basis"], meta["measure_basis"]) == ("X", "Y")
        assert circuit == ColorCodeCliffordExperiment(
            3, "S_DAG", schedule=schedule, rounds=2, noise_params=_noise()
        ).build()
        ops._append_result_row(path, dict(meta, shots=10, errors=0))
    assert len(ops._load_done_keys(path)) == 2
    assert ops._load_done_keys(path) == {ops._ck_key(meta) for _, meta in tasks}


def test_cnot_and_steane_probes():
    tasks = ops.build_tasks("color_CNOT", [3], [0.001], 1)
    assert len(tasks) == 5
    assert all(c.num_observables for c, _ in tasks)
    assert {m["measure_basis"] for _, m in tasks if m["init_basis"] == "XZ"} == {"XX", "ZZ"}
    steane = ops.build_tasks("color_Steane", [3], [0.001], 1)
    assert [m["init_basis"] for _, m in steane] == list("XYZ")
    for circuit, meta in steane:
        assert circuit == ColorCodeSteaneExperiment(
            3, basis=meta["init_basis"], rounds=1, noise_params=_noise()
        ).build()


def test_plot_separates_color_schedules_and_readouts():
    import pandas as pd

    pytest.importorskip("matplotlib")
    pytest.importorskip("seaborn")
    from benchmarks.logical_ops.plot_logical_ops import _panel_specs

    rows = [
        ("color_CNOT", schedule, "XZ", final, d)
        for schedule in ("bell_flagging", "time_multiplexing")
        for final in ("XX", "ZZ")
        for d in (3, 5)
    ]
    rows.extend(("color_Steane", "bell_multiplexing", b, b, 3) for b in "XYZ")
    df = pd.DataFrame(rows, columns=["gate", "se_circuit", "init_basis", "measure_basis", "d"])
    panels = _panel_specs(df)
    assert len(panels) == len({title for title, _ in panels}) == 7
    assert sum(len(group) for _, group in panels) == len(df)
    for _, group in panels:
        assert len(group.drop(columns="d").drop_duplicates()) == 1
