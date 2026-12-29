import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest
import stim

from lightstim.config import ExperimentConfig, expand_sweep, export_benchmarks_json, load_config
from lightstim.config.cli import run_cli
from lightstim.config.results import append_result_row
from lightstim.config.runner import _sample, run_experiment, sample_full_postselection


ROOT = Path(__file__).resolve().parents[1]
MEMORY = ROOT / "examples/config/rotated-surface-memory.json"


@pytest.mark.parametrize("runner", ["memory", "logical_ops", "logical_circuits", "state_injection", "cross_ls"])
def test_runner_config_overrides_and_checkpoint(tmp_path, runner):
    csv_path = tmp_path / "run.csv"
    cmd = [
        sys.executable, str(ROOT / "benchmarks" / runner / f"run_{runner}.py"),
        "--config", str(MEMORY), "--distances", "3", "--p-values", "0",
        "--basis", "X", "--seed", "37", "--max-shots", "7", "--batch-size", "4",
        "--num-workers", "1", "--output", str(csv_path),
    ]
    subprocess.run(cmd, cwd=tmp_path, check=True, capture_output=True, text=True)
    initial = csv_path.read_bytes()
    if runner == "memory":
        run_cli(cmd[2:])
        assert csv_path.read_bytes() == initial
    with csv_path.open(newline="") as src:
        row, = csv.DictReader(src)
    assert (row["shots"], row["accepted"], row["errors"], row["seed"]) == ("7", "7", "0", "37")
    assert row["basis"] == "X"
    assert row["rounds"] == row["distance"] == "3"
    assert json.loads(row["sweep_coordinates"]) == {"p": 0, "distance": 3}
    assert len(row["config_sha256"]) == 64


def test_numeric_override_preserves_digest_on_export(tmp_path):
    path = tmp_path / "run.csv"
    run_cli(["--config", str(MEMORY), "--quick", "--num-workers", "1", "--max-shots", "2",
             "--param", "distance=3.0", "--output", str(path)])
    exported = export_benchmarks_json(path, MEMORY)
    distance = exported["provenance"]["config"]["parameters"]["distance"]
    assert type(distance) is float and distance == 3.0
    assert exported["series"][0]["points"][0]["shots"] == 2


@pytest.mark.parametrize("decoder", [
    {"name": "bposd"},
    {"chain": [{"name": "ldpc-bp"}, {"name": "bposd", "on_decode_failure": "discard"}]},
])
def test_cpu_bp_checkpoint_requires_matching_implementation(tmp_path, monkeypatch, decoder):
    pytest.importorskip("ldpc", minversion="3")
    spec = load_config(MEMORY).spec
    del spec["sweep"]
    config = ExperimentConfig({**spec, "decoder": decoder})
    monkeypatch.setattr("lightstim.config.runner._sample", lambda *args, **kwargs: {
        "shots": 10, "accepted": 10, "errors": 1, "logical_error_rate": 0.1,
    })
    path = run_experiment(config, tmp_path / "result.csv")
    initial = path.read_bytes()
    run_experiment(config, path)
    assert path.read_bytes() == initial
    with path.open(newline="") as src:
        row, = csv.DictReader(src)
    identity = json.loads(row["decoder_implementation"])
    last = identity["stages"][-1]
    assert last["options"]["min_sum_normalization"] == 0.875
    assert last["on_decode_failure"] == ("discard" if "chain" in decoder else "error")
    monkeypatch.setattr("lightstim.config.runner.version", lambda name: "different")
    with pytest.raises(ValueError, match="decoder implementation"):
        run_experiment(config, path)
    assert export_benchmarks_json(path, config)["provenance"]["decoder_implementation"] == identity

    # Older runs have the same config hash and no implementation column.
    legacy = tmp_path / "legacy.csv"
    del row["decoder_implementation"]
    append_result_row(legacy, row)
    old = legacy.read_bytes()
    with pytest.raises(ValueError, match="decoder implementation"):
        run_experiment(config, legacy)
    assert legacy.read_bytes() == old
    assert "decoder_implementation" not in export_benchmarks_json(legacy, config)["provenance"]
    append_result_row(path, row)
    with pytest.raises(ValueError, match="decoder implementation"):
        export_benchmarks_json(path, config)


def test_checkpoint_recognizes_replaced_bp_adapter(monkeypatch):
    from lightstim.config.runner import decoder_checkpoint
    from lightstim.simulation.decoder_backend import DecoderConfig, registry

    class Plugin:
        pass

    monkeypatch.setitem(registry._decoder_registry, "bposd", {"cpu": Plugin})
    stage, = json.loads(decoder_checkpoint(DecoderConfig("bposd")))["stages"]
    assert stage["implementation"].endswith(".Plugin")
    assert "package" not in stage


def test_paper_checkpoint_cannot_reuse_legacy_cpu_bp(tmp_path):
    pytest.importorskip("ldpc", minversion="3")
    from paper_artifact.logical_ops import run_all

    path = tmp_path / "fig5_s.csv"
    old = "gate,shots,errors,decoder\nS,512,15,bposd\n"
    path.write_text(old)
    with pytest.raises(ValueError, match="decoder implementation"):
        run_all._run_tasks([], 512, 512, 1, path, run_all.BPOSD_DECODER)
    assert path.read_text() == old


@pytest.mark.parametrize("cycles", [6, 0])
def test_memory_per_round_rate_uses_executed_recovery_cycles(tmp_path, monkeypatch, cycles):
    spec = load_config(MEMORY).spec
    del spec["sweep"]
    if cycles:
        spec["operations"][1]["params"]["rounds"] = {"$param": "rounds", "times": 2}
    else:
        del spec["operations"][1]
    monkeypatch.setattr("lightstim.config.runner._sample", lambda *args, **kwargs: {
        "shots": 10, "accepted": 10, "errors": 5, "logical_error_rate": 0.5,
    })
    config = ExperimentConfig(spec)
    path = run_experiment(config, tmp_path / "run.csv")
    with path.open(newline="") as src:
        row, = csv.DictReader(src)
    assert json.loads(row["parameters"])["rounds"] == 3
    assert row["rounds"] == str(cycles)
    exported = export_benchmarks_json(path, config)["series"][0]["points"][0]
    assert exported["parameters"]["rounds"] == 3
    if cycles:
        expected = pytest.approx(1 - 0.5 ** (1 / cycles))
        assert float(row["logical_failure_rate_per_round"]) == expected
        assert exported["logical_error_rate_per_round"] == expected
    else:
        assert not row["logical_failure_rate_per_round"]
        assert "logical_error_rate_per_round" not in exported


def test_cli_overrides_named_noise_axis_and_zipped_parameters(tmp_path, monkeypatch):
    spec = load_config(ROOT / "examples/config/lattice-surgery-cnot.json").spec
    spec["parameters"]["rate"] = spec["parameters"].pop("p")
    spec["sweep"]["axes"]["rate"] = spec["sweep"]["axes"].pop("p")
    spec["noise"]["p"] = {"$param": "rate"}
    path = tmp_path / "cnot.json"
    path.write_text(json.dumps(spec))
    runs = []
    monkeypatch.setattr("lightstim.config.cli.run_experiment",
                        lambda config, output, **kw: runs.extend(expand_sweep(config)))
    run_cli(["--config", str(path), "--distances", "3", "--p-values", "0.004",
             "--param", 'control_init="X"'])
    assert len(runs) == len(spec["sweep"]["zip"][0]["target_init"])
    assert [point["parameters"]["target_init"] for point in runs] == spec["sweep"]["zip"][0]["target_init"]
    for point in runs:
        assert point.coordinates["control_init"] == "X"
        assert point.coordinates["rate"] == point["noise"]["p"] == 0.004
        assert point["simulation"] == spec["simulation"]


def test_cnot_without_a_target_observable_cannot_record_a_measured_zero(tmp_path, capsys):
    output = tmp_path / "cnot.csv"
    config = ROOT / "examples/config/lattice-surgery-cnot.json"
    with pytest.raises(SystemExit) as exc:
        run_cli(["--config", str(config), "--quick", "--param", 'control_meas="X"',
                 "--param", 'target_meas="X"', "--num-workers", "1", "--output", str(output)])
    assert exc.value.code == 2
    assert "at least one target observable" in capsys.readouterr().err
    assert not output.exists()


def test_empty_target_selection_cannot_record_a_measured_zero():
    spec = load_config(MEMORY).spec
    spec["simulation"]["target_observable_indices"] = []
    circuit = stim.Circuit("M 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
    with pytest.raises(ValueError, match="at least one target observable"):
        _sample(circuit, ExperimentConfig(spec).resolve())


@pytest.mark.parametrize("num_workers", [1, 3])
def test_postselection_counts_and_observable_policy(num_workers):
    circ = stim.Circuit("""
        R 0 1 2
        X_ERROR(1) 1 2
        M 0 1 2
        DETECTOR rec[-3]
        OBSERVABLE_INCLUDE(0) rec[-2]
        OBSERVABLE_INCLUDE(1) rec[-1]
    """)
    settings = dict(max_shots=7, max_errors=20, seed=17, batch_size=3, num_workers=num_workers)
    assert sample_full_postselection(circ, **settings)["errors"] == 7
    assert sample_full_postselection(circ, observable_failure_mode="parity", **settings)["errors"] == 0
    assert sample_full_postselection(circ, target_observable_indices=[1],
                                     observable_failure_mode="parity", **settings)["errors"] == 7
    circ.append("DETECTOR", [stim.target_rec(-1)])
    assert sample_full_postselection(circ, **settings)["accepted"] == 0


def test_postselected_sampler_preserves_disjoint_error_correlations():
    # IX or XI always occurs. A quiet detector therefore guarantees a logical flip.
    circuit = stim.Circuit("""
        R 0 1
        PAULI_CHANNEL_2(0.5,0,0,0.5,0,0,0,0,0,0,0,0,0,0,0) 0 1
        M 0 1
        DETECTOR rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    result = sample_full_postselection(circuit, max_shots=128, max_errors=128, batch_size=128)
    assert 0 < result["accepted"] < 128
    assert result["errors"] == result["accepted"]


@pytest.mark.parametrize("selection", ["DETECTOR[post-select]", "OBSERVABLE_INCLUDE[post-select](1)"])
def test_decode_ignores_tags_and_hybrid_honors_them(selection):
    circ = stim.Circuit(f"""
        R 0 1
        X_ERROR(0.5) 0
        M 0 1
        {selection} rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    spec = load_config(MEMORY).spec
    sim = spec["simulation"]
    sim.update(max_shots=100, num_workers=1)
    assert _sample(circ, ExperimentConfig(spec).resolve())["accepted"] == 100
    sim.update(mode="hybrid", postselection={"region": "tagged"})
    assert 0 < _sample(circ, ExperimentConfig(spec).resolve())["accepted"] < 100
    sim["postselection"] = {"detector_indices": [1]}
    with pytest.raises(ValueError, match="detector_indices"):
        _sample(circ, ExperimentConfig(spec).resolve())
