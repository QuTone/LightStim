"""Fixed-shot Relay benchmark accounting, spawn execution, and resume safety."""
from dataclasses import dataclass
import json
import os
import signal
from unittest.mock import patch

import numpy as np
import pytest
import scipy.sparse as sparse
import stim

from benchmarks.logical_ops import bb_ppm_runner as runner
from benchmarks.logical_ops.run_bb_ppm import parse_args
from tests.conftest import importorskip_safe


@pytest.fixture
def toy_inputs(tmp_path):
    source = tmp_path / "inputs"
    source.mkdir()
    sparse.save_npz(source / "check_matrix.npz", sparse.eye(2, dtype=np.uint8, format="csc"))
    sparse.save_npz(source / "observable_matrix.npz", sparse.csc_matrix([[1, 0]], dtype=np.uint8))
    np.save(source / "error_priors.npy", np.array([.1, .2]))
    det = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.uint8)
    # Two intentionally mismatched truths check the actual Observable criterion.
    obs = np.array([[0], [0], [1], [1]], dtype=np.uint8)
    np.save(source / "detectors.npy", np.packbits(det, axis=1, bitorder="little"))
    np.save(source / "observables.npy", np.packbits(obs, axis=1, bitorder="little"))
    runner._atomic_json(source / "manifest.json", dict(status="prepared", shots=4,
        artifact_hashes={name: runner._sha(source / name) for name in (*runner.MATRIX_FILES, *runner.SAMPLE_FILES)}))
    return source


def test_spawn_decode_resume_rechecks_hc_oc_without_repeating_tasks(toy_inputs, tmp_path, monkeypatch):
    importorskip_safe("relay_bp")
    destination = tmp_path / "decoded"
    rows, complete, stopped = runner.decode_saved_inputs(toy_inputs, destination, workers=2)
    assert complete and not stopped
    assert len(rows) == 4 and all(r["converged"] for r in rows)
    assert sum(r["logical_failure"] for r in rows) == 2
    markers = sorted(destination.glob("per_shot/*/complete.json"))
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in markers}

    def no_pool(*args, **kwargs):
        pytest.fail("A fully completed resume must not start any decoder worker")

    monkeypatch.setattr(runner, "ProcessPoolExecutor", no_pool)
    assert runner.decode_saved_inputs(toy_inputs, destination, workers=1)[:2] == (rows, True)
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in markers}
    with pytest.raises(ValueError, match="Decode configuration changed"):
        runner.decode_saved_inputs(toy_inputs, destination, workers=1, decoder_params={"gamma0": .25})
    marker = markers[0]
    saved = runner._read(marker)
    saved["row"]["converged"] = False
    runner._atomic_json(marker, saved)
    with pytest.raises(ValueError, match="Saved Hc/Oc"):
        runner.decode_saved_inputs(toy_inputs, destination, workers=1)


def test_checkpointed_failure_classes_are_rechecked_on_resume(toy_inputs, tmp_path):
    importorskip_safe("relay_bp")
    # The single observable is the outcome observable; nothing else can be wrong.
    scoring = dict(outcome_observables=[0], outcome_mask=[1])
    destination = tmp_path / "decoded"
    rows = runner.decode_saved_inputs(toy_inputs, destination, workers=1, scoring=scoring)[0]
    assert [r["outcome_failure"] for r in rows] == [r["logical_failure"] for r in rows] == [False, True, True, False]
    assert not any(r["commuting_check_failure"] for r in rows)
    assert runner.summarize_classes(rows) == dict(
        outcome_failures=2, converged_outcome_failure=2, unconverged_outcome_failure=0,
        commuting_check_failures=0, converged_commuting_check_failure=0,
        unconverged_commuting_check_failure=0, outcome_and_commuting_check_failures=0)
    with pytest.raises(ValueError, match="Decode configuration changed"):
        runner.decode_saved_inputs(toy_inputs, destination, workers=1)
    marker = destination / "per_shot/shot_000001/complete.json"
    saved = runner._read(marker)
    saved["row"]["outcome_failure"] = False
    runner._atomic_json(marker, saved)
    with pytest.raises(ValueError, match="result flags changed"):
        runner.decode_saved_inputs(toy_inputs, destination, workers=1, scoring=scoring)


def _results(rows):
    """Rows without the two durations, which differ between two decodes of one shot."""
    return [{key: value for key, value in row.items() if not key.endswith("seconds")} for row in rows]


def _shard_rows(destination):
    return [json.loads(line)["row"] for path in sorted(destination.glob("shards/rows_*.jsonl"))
            for line in path.read_text().splitlines(keepends=True) if line.endswith("\n")]


def test_compact_checkpoints_keep_a_line_per_shot_and_the_correction_of_a_failure(toy_inputs, tmp_path, monkeypatch):
    importorskip_safe("relay_bp")
    expected = runner.decode_saved_inputs(toy_inputs, tmp_path / "per_shot", workers=1)[0]
    destination = tmp_path / "compact"
    rows, complete, stopped = runner.decode_saved_inputs(toy_inputs, destination, workers=2, checkpoints="compact")
    assert complete and not stopped
    assert _results(rows) == _results(expected)
    assert sorted(path.relative_to(destination).as_posix() for path in destination.rglob("*") if path.is_file()) == [
        ".lock", "manifest.json", "payloads/shot_000001.npz", "payloads/shot_000002.npz",
        "progress.json", "shards/rows_0000.jsonl"]
    assert [row["logical_failure"] for row in rows] == [False, True, True, False]
    assert sorted(_shard_rows(destination), key=lambda row: row["shot_index"]) == rows

    monkeypatch.setattr(runner, "ProcessPoolExecutor",
                        lambda **_: pytest.fail("A fully completed resume must not start any decoder worker"))
    assert runner.decode_saved_inputs(toy_inputs, destination, workers=1, checkpoints="compact") == (rows, True, False)
    with pytest.raises(ValueError, match="Decode configuration changed"):
        runner.decode_saved_inputs(toy_inputs, destination, workers=1)
    # The correction is part of the checkpoint of a failed shot.
    (destination / "payloads/shot_000002.npz").write_bytes(
        (destination / "payloads/shot_000001.npz").read_bytes())
    with pytest.raises(ValueError, match="Shot checkpoint identity changed"):
        runner.decode_saved_inputs(toy_inputs, destination, workers=1, checkpoints="compact")


def test_interrupted_compact_run_resumes_each_missing_shot_once(toy_inputs, tmp_path, monkeypatch):
    importorskip_safe("relay_bp")
    expected = runner.decode_saved_inputs(toy_inputs, tmp_path / "uninterrupted", workers=1,
                                          checkpoints="compact")[0]
    destination = tmp_path / "interrupted"
    write = runner._atomic_json

    def stop_after_first_progress(path, value):
        write(path, value)
        if path.name == "progress.json" and value["completed"] == 1:
            os.kill(os.getpid(), signal.SIGTERM)

    monkeypatch.setattr(runner, "_atomic_json", stop_after_first_progress)
    rows, complete, stopped = runner.decode_saved_inputs(toy_inputs, destination, workers=1, checkpoints="compact")
    monkeypatch.undo()
    assert stopped and not complete and [row["shot_index"] for row in rows] == [0]
    assert runner._read(destination / "manifest.json")["status"] == "paused"
    # A crash during the next append leaves a line without its end.
    first = destination / "shards/rows_0000.jsonl"
    line = runner._shard_line(destination, "unused", dict(expected[3]), None)
    first.write_bytes(first.read_bytes() + line[:len(line) // 2].encode())
    before = first.read_bytes()

    resumed, complete, stopped = runner.decode_saved_inputs(toy_inputs, destination, workers=2, checkpoints="compact")
    assert complete and not stopped
    assert resumed[0] == rows[0] and _results(resumed) == _results(expected)
    # The first shard is not reopened; the second holds the three other shots.
    assert first.read_bytes() == before
    assert sorted(row["shot_index"] for row in _shard_rows(destination)) == [0, 1, 2, 3]
    assert len((destination / "shards/rows_0001.jsonl").read_text().splitlines()) == 3
    assert not list(destination.rglob("running.json")) and not (destination / "per_shot").exists()

    second = destination / "shards/rows_0001.jsonl"
    saved = second.read_bytes()
    for damaged, message in (
            (saved.replace(b'"logical_failure":true', b'"logical_failure":false', 1), "identity changed"),
            (saved + saved.splitlines(keepends=True)[0], "identity changed"),
            (saved.splitlines(keepends=True)[0][:-10] + b"\n" + saved, "identity changed")):
        second.write_bytes(damaged)
        with pytest.raises(ValueError, match=message):
            runner.decode_saved_inputs(toy_inputs, destination, workers=1, checkpoints="compact")
    second.write_bytes(saved)
    assert runner.decode_saved_inputs(toy_inputs, destination, workers=1, checkpoints="compact")[0] == resumed


def test_outcome_classes_split_the_headline_with_the_timelike_mask():
    # Observable 3 is the outcome; the tracker also wrote its factor into 0 and 2.
    native = dict(outcome_observables=[3], outcome_mask=[1, 0, 1, 1])

    def classes(*wrong, scoring=native):
        vector = np.zeros(4, dtype=np.uint8)
        vector[list(wrong)] = 1
        return tuple(runner.outcome_classes(vector, scoring).values())

    assert classes() == (False, False)
    assert classes(0, 2, 3) == (True, False)  # the reported bit alone is wrong
    assert classes(0) == classes(1) == (False, True)
    assert classes(2, 3) == classes(1, 3) == (True, True)
    # A compiled plan reports the parity of several outcome observables and has no mask.
    compiled = dict(outcome_observables=[1, 3], outcome_mask=None)
    assert classes(1, scoring=compiled) == (True,)
    assert classes(1, 3, scoring=compiled) == classes(0, scoring=compiled) == (False,)
    assert classes(0, scoring=None) == ()


def test_input_hash_and_parameter_changes_refused_before_workers(toy_inputs, tmp_path, monkeypatch):
    destination = tmp_path / "decode"
    with patch.object(runner, "ProcessPoolExecutor", side_effect=AssertionError("unexpected worker")):
        with (toy_inputs / "detectors.npy").open("ab") as stream:
            stream.write(b"tampered")
        with pytest.raises(ValueError, match="Saved input changed"):
            runner.decode_saved_inputs(toy_inputs, destination, workers=1)
    with pytest.raises(ValueError, match="Unknown Relay"):
        runner.normalize_decoder_params({"use_lsd": True})
    with pytest.raises(ValueError, match="decoder seed"):
        runner.normalize_decoder_params({"seed": 1})
    assert runner.normalize_decoder_params({"gamma_dist_interval": [-.1, .5]})["gamma_dist_interval"] == (-.1, .5)


def test_four_categories_and_zero_failure_exact_interval():
    rows = [dict(shot_index=i, converged=valid, logical_failure=wrong, decode_cpu_seconds=1.)
            for i, (valid, wrong) in enumerate([(True, False), (True, True), (False, False), (False, True)])]
    stats = runner.summarize(rows, 4)
    assert stats["ler"] == stats["nonconvergence_rate"] == .5
    assert all(stats[key] == 1 for key in ("converged_correct", "converged_logical_failure",
                                         "unconverged_correct_observables", "unconverged_logical_failure"))
    with pytest.raises(ValueError, match="every requested shot"):
        runner.summarize(rows[:3], 4)
    zeros = runner.summarize([dict(r, logical_failure=False) for r in rows], 4)
    assert zeros["ler"] == 0 and zeros["ler_95_exact_two_sided_low"] == 0
    assert zeros["ler_95_exact_two_sided_high"] == pytest.approx(1 - .025**.25)
    assert zeros["ler_95_one_sided_upper"] == pytest.approx(1 - .05**.25)


def test_dem_adapter_checks_parity_and_rejects_lossy_signatures():
    importorskip_safe("relay_bp")
    H, O, priors = runner._audit_dem(stim.DetectorErrorModel("error(0.1) D0 L0\nerror(0.2) D0 L0"))
    assert H.shape == O.shape == (1, 1)
    assert priors == pytest.approx([.1 * .8 + .2 * .9])
    with pytest.raises(ValueError, match="different-observable"):
        runner._audit_dem(stim.DetectorErrorModel("error(0.1) D0 L0\nerror(0.2) D0"))
    with pytest.raises(ValueError, match="detector-free"):
        runner._audit_dem(stim.DetectorErrorModel("error(0.1) L0"))


@dataclass(frozen=True)
class _ToyPlan:
    target: str = "Z"


class _ToyBit:
    """A reported bit that is one record of the circuit."""
    def __init__(self, record):
        self.record = record

    def evaluate(self, samples):
        return samples[:, self.record]


@pytest.fixture
def toy_experiment(monkeypatch):
    class ToyExperiment:
        """One noisy qubit, whose readout is the reported bit, and an ideal reference qubit."""
        physical_num_qubits = 1
        reference_qubits = (1,)
        logical_checks = dict(num_observables=1, outcome_observables=[0], outcome_mask=None)
        ppm_outcomes = {0: _ToyBit(1)}
        reference_outcomes = {0: _ToyBit(0)}

        def __init__(self, code, sequence, *, plans=None, **kwargs):
            self.plans = tuple(plans) if plans is not None else (_ToyPlan(),)

        def build(self):
            return stim.Circuit("""
                R[noiseless] 1
                TICK[noiseless]
                M[noiseless] 1
                TICK[noiseless]
                R 0
                TICK
                M 0
                DETECTOR rec[-1]
                OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]
            """)
    monkeypatch.setattr("lightstim.protocols.bb_ppm.BBPPMReferenceExperiment", ToyExperiment)
    return ToyExperiment


def test_campaign_publication_plot_contract_and_resume(toy_experiment, tmp_path, monkeypatch):
    importorskip_safe("relay_bp")
    from benchmarks.logical_ops.plot_bb_ppm import read_results
    output, directory = tmp_path / "results.csv", tmp_path / "run"
    arguments = dict(p_values=(.001,), shots=4, workers=1, run_dir=directory, output=output, seed=923)
    rows = runner.run_campaign(**arguments)
    data = read_results(output, shots_by_p={.001: 4}, decoder_params=runner.DEFAULT_DECODER_PARAMS,
                        expected_experiment={"noise_model": "circuit_level_with_idling", "rounds": 10})
    assert data["results"] == rows and data["status"] == "complete"
    samples = directory / "point_000/inputs/detectors.npy"
    before = samples.read_bytes(), samples.stat().st_mtime_ns
    monkeypatch.setattr(runner, "_audit_dem", lambda *_: pytest.fail("A prepared point must not be regenerated"))
    monkeypatch.setattr(runner, "ProcessPoolExecutor", lambda **_: pytest.fail("Completed decode repeated"))
    assert runner.run_campaign(**arguments) == rows
    assert (samples.read_bytes(), samples.stat().st_mtime_ns) == before
    with pytest.raises(ValueError, match="Run identity changed"):
        runner.run_campaign(**dict(arguments, shots=5))
    with pytest.raises(ValueError, match="another campaign"):
        runner.run_campaign(**dict(arguments, run_dir=tmp_path / "another_run"))


def test_samples_depend_on_the_seed_and_not_on_the_decoder_parameters(toy_experiment, tmp_path):
    """A campaign repeated with other Relay-BP settings decodes the samples of the first one."""
    importorskip_safe("relay_bp")

    def campaign(name, **changes):
        """The number of relay legs that the manifest records, and by noise point the circuit and its samples."""
        arguments = dict(dict(p_values=(.3, .4), shots=(70, 50), seed=923), **changes)
        runner.run_campaign(workers=1, batch_size=20, run_dir=tmp_path / name,
                            output=tmp_path / name / "results.csv", **arguments)
        inputs = [tmp_path / name / f"point_{index:03d}/inputs" for index in range(2)]
        return (runner._read(tmp_path / name / "results.manifest.json")["decoder"]["parameters"]["num_sets"],
                {p: (source / "circuit.stim").read_bytes() for p, source in zip(arguments["p_values"], inputs)},
                {p: [(source / file).read_bytes() for file in runner.SAMPLE_FILES]
                 for p, source in zip(arguments["p_values"], inputs)})

    legs, circuits, samples = campaign("default")
    assert legs == runner.DEFAULT_DECODER_PARAMS["num_sets"] != 300
    assert campaign("fewer_legs", decoder_params={"num_sets": 300}) == (300, circuits, samples)
    # The comparison can fail: another seed, or another order of the noise points, gives other samples
    # of the same circuits.
    for name, changes in (("seed", dict(seed=924)), ("order", dict(p_values=(.4, .3), shots=(50, 70)))):
        _, same_circuits, other_samples = campaign(name, **changes)
        assert same_circuits == circuits
        assert all(other_samples[p] != samples[p] for p in (.3, .4))


def test_prepared_point_from_another_configuration_is_rejected(toy_experiment, tmp_path):
    importorskip_safe("relay_bp")
    clean = toy_experiment(None, []).build()
    point = tmp_path / "point"
    fixed = dict(seed=41, point_index=0, batch_size=2, noise_qubits=1)
    runner._prepare_point(clean, point, p=.001, shots=3, **fixed)
    with pytest.raises(ValueError, match="Prepared point differs"):
        runner._prepare_point(clean, point, p=.002, shots=3, **fixed)
    with pytest.raises(ValueError, match="Prepared point differs"):
        runner._prepare_point(clean, point, p=.001, shots=4, **fixed)


def test_prepared_point_idles_a_qubit_without_a_physical_operation(tmp_path):
    importorskip_safe("relay_bp")
    from lightstim.noise.config import NoiseConfig
    from lightstim.noise.injector import NoiseInjector

    # Qubit 0 has no operation in the middle moment, so it idles there.
    clean = stim.Circuit(
        "R 0 1\nTICK\nH 1\nTICK\nM 0 1\n"
        "DETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-2]")
    point = tmp_path / "point"
    runner._prepare_point(clean, point, p=.001, shots=3, seed=41, point_index=0, batch_size=2,
                          noise_qubits=2)
    config = NoiseConfig(p_1q=.001, p_2q=.001, p_meas=.001, p_reset=.001, p_idle=.001)
    actual = stim.Circuit.from_file(point / "inputs/circuit.stim")
    assert actual == NoiseInjector.from_circuit_level_with_idling(config, [0, 1]).inject_noise(clean)
    assert actual.without_noise() == clean
    middle = stim.Circuit(str(actual).split("TICK")[1])
    assert 0 in {target.value for instruction in middle if instruction.name == "DEPOLARIZE1"
                 for target in instruction.targets_copy()}


def test_prepared_point_keeps_noise_off_the_qubits_beyond_noise_qubits(tmp_path):
    importorskip_safe("relay_bp")
    # Qubit 1 stands for an ideal reference qubit: it idles while qubit 0 is operated.
    # As in the reference experiment, its reset and readout stand in ideal moments, not in noisy ones.
    clean = stim.Circuit(
        "R[noiseless] 1\nTICK\nR 0\nTICK\nH 0\nTICK\nH 0\nTICK\nM 0\nTICK\nM[noiseless] 1\n"
        "DETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-2]")
    fixed = dict(p=.001, shots=1, seed=0, point_index=0, batch_size=1)

    def noisy_qubits(point, noise_qubits):
        runner._prepare_point(clean, point, noise_qubits=noise_qubits, **fixed)
        return {target.value for instruction in stim.Circuit.from_file(point / "inputs/circuit.stim")
                if instruction.name in ("DEPOLARIZE1", "X_ERROR", "Z_ERROR")
                for target in instruction.targets_copy()}

    assert noisy_qubits(tmp_path / "physical", 1) == {0}
    # Taking every qubit of the circuit as physical lets the reference idle.
    assert noisy_qubits(tmp_path / "all", 2) == {0, 1}
    # A reference qubit under an operation that is not ideal is refused.
    clean = stim.Circuit(str(clean).replace("H 0", "H 0 1"))
    with pytest.raises(ValueError, match="DEPOLARIZE1 puts noise on a reference qubit"):
        noisy_qubits(tmp_path / "refused", 1)


def test_stop_after_complete_point_does_not_sample_next_point(toy_experiment, tmp_path, monkeypatch):
    importorskip_safe("relay_bp")
    prepared = []
    original = runner._prepare_point
    def prepare(clean, point, **kwargs):
        prepared.append(kwargs["p"])
        return original(clean, point, **kwargs)
    monkeypatch.setattr(runner, "_prepare_point", prepare)
    def stopped(source, destination, **kwargs):
        destination.mkdir(parents=True)
        runner._atomic_json(destination / "manifest.json", {"status": "complete"})
        return [dict(shot_index=0, converged=True, logical_failure=False, decode_cpu_seconds=0.)], True, True
    monkeypatch.setattr(runner, "decode_saved_inputs", stopped)
    rows = runner.run_campaign(p_values=(.001, .002), shots=1, workers=1,
                              run_dir=tmp_path / "run", output=tmp_path / "out.csv")
    assert len(rows) == 1 and prepared == [.001]
    assert runner._read(tmp_path / "out.manifest.json")["status"] == "partial"


def test_output_reservation_recovers_csv_manifest_crash_and_rejects_other_owner(tmp_path):
    output = tmp_path / "result.csv"
    campaign = {"identity_sha256": "a" * 64, "run_id": "first"}
    runner._claim_output(output, campaign)
    output.write_text("interrupted publication")
    runner._claim_output(output, campaign)  # Correct owner may recover the first publication.
    with pytest.raises(ValueError, match="another campaign"):
        runner._claim_output(output, dict(campaign, run_id="second"))
    with runner._lock(tmp_path / "output.lock"):
        with pytest.raises(OSError):
            with runner._lock(tmp_path / "output.lock"):
                pytest.fail("Duplicate writer acquired the lock")


@pytest.mark.parametrize("arguments", [
    ["--workers", "0"], ["--p-values", "nan"], ["--p-values", "0"],
    ["--shots", "0"], ["--target", "X13"], ["--p-values", ".001", ".001"],
    ["--rounds", "2"], ["--checkpoints", "none"],
    ["--decoder-params", "{"], ["--decoder-params", "[1]"], ["--decoder-params", '{"seed": 1}'],
])
def test_cli_rejects_invalid_configuration(arguments):
    with pytest.raises(SystemExit) as error:
        parse_args(arguments)
    assert error.value.code == 2


def test_cli_accepts_both_target_forms_and_explicit_quick_overrides():
    first = parse_args(["--target", "X2 Z7 X12", "--quick", "--shots", "3", "--workers", "1"])
    second = parse_args(["--target", "X2", "Z7", "X12", "--quick", "--shots", "3"])
    assert first.target == second.target == ["X2", "Z7", "X12"]
    assert first.shots == [3, 3]
    assert (first.decoder_params, first.checkpoints) == ({}, "per_shot")


def test_cli_selects_the_rounds_basis_checkpoints_and_decoder_parameters():
    args = parse_args(["--basis", "Z", "--rounds", "3", "--checkpoints", "compact",
                       "--decoder-params", '{"num_sets": 100, "gamma_dist_interval": [-0.2, 0.4]}'])
    assert (args.rounds, args.checkpoints, args.basis) == (3, "compact", "Z")
    assert runner.normalize_decoder_params(args.decoder_params) == dict(
        runner.DEFAULT_DECODER_PARAMS, num_sets=100, gamma_dist_interval=(-.2, .4))
