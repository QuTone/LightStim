"""The BB PPM campaign counts a wrong reported bit as a logical failure.

The review example is a readout error of LPU check qubit 335 in each of the
ten rounds of Y1: no detector fires and the reported bit is wrong. The
benchmark compares that bit with an ideal reference, so the shot fails.
"""
import copy
import dataclasses
import hashlib
import json

import jsonschema
import numpy as np
import pytest
import stim

from benchmarks.logical_ops import bb_ppm_runner as runner
from benchmarks.logical_ops import plot_bb_ppm as plot
from benchmarks.logical_ops.merge_bb_ppm import merge_results
from lightstim.noise.config import NoiseConfig
from lightstim.protocols.bb_ppm import BBPPMExperiment, BBPPMReferenceExperiment, BBPPMStep
from tests.conftest import importorskip_safe
from tests.test_bb_ppm_reference import _case, _readout_records

Y1 = [BBPPMStep(((1, "Y"),))]
SCHEMA = plot.REFERENCE_DIR / "manifest.schema.json"


def test_readout_error_in_every_round_is_a_logical_failure(tmp_path):
    """Score the review example with the campaign's own noise, matrices and decoder."""
    importorskip_safe("relay_bp")
    experiment, clean, _ = _case("y1")
    scoring = runner._scoring(experiment, clean)
    point = tmp_path / "point"
    runner._prepare_point(clean, point, p=1e-3, shots=1, seed=0, point_index=0, batch_size=1,
                          noise_qubits=scoring["noise_qubits"])
    _, H, O, priors, _, _ = runner._verify_inputs(point / "inputs")
    records = _readout_records(clean, 335)
    assert len(records) == 10
    sample = clean.compile_sampler(seed=611).sample(1)
    sample[:, records] ^= True
    syndrome, truth = clean.compile_m2d_converter().convert(measurements=sample, separate_observables=True)
    row, _ = runner.decode_one(H, O, priors, syndrome[0].astype(np.uint8), truth[0].astype(np.uint8),
                               scoring=scoring)
    assert syndrome.shape == (1, 2300) and not syndrome.any()
    assert row["converged"] and row["logical_failure"] and row["outcome_failure"]
    # Nothing but the reported bit is wrong.
    assert not row["commuting_check_failure"]


def _faulty(clean, paulis):
    """Insert logical Pauli errors after the measurement, before the ideal final round."""
    instructions = list(clean)
    index = len(instructions)
    while instructions[index - 1].tag == "noiseless" or instructions[index - 1].name in (
            "TICK", "DETECTOR", "OBSERVABLE_INCLUDE"):
        index -= 1
    circuit = stim.Circuit()
    for instruction in instructions[:index]:
        circuit.append(instruction)
    for pauli in paulis:
        for qubit, letter in pauli.items():
            circuit.append(f"{letter}_ERROR", [qubit], 1)
    for instruction in instructions[index:]:
        circuit.append(instruction)
    return circuit


def test_logical_errors_after_the_measurement_fail_a_commuting_check_not_the_outcome():
    experiment, clean, _ = _case("y1")
    scoring = runner._scoring(experiment, clean)

    def classes(*paulis):
        detectors, wrong = _faulty(clean, paulis).compile_detector_sampler(seed=1).sample(
            1, separate_observables=True)
        assert not detectors.any()
        return runner.outcome_classes(wrong[0].astype(np.uint8), scoring)

    logicals = {basis: [op["pauli"] for op in experiment.patch.logical_ops if op["type"] == basis]
                for basis in "XZ"}
    # The reported bit was already right. Each of the 24 logical generators
    # changes the state it left behind, which one of the other checks sees.
    for pauli in logicals["X"] + logicals["Z"]:
        assert classes(pauli) == dict(outcome_failure=False, commuting_check_failure=True)
    # Y1 itself stabilizes the state after its measurement.
    assert classes(logicals["X"][0], logicals["Z"][0]) == dict(
        outcome_failure=False, commuting_check_failure=False)


def _view(experiment, **changes):
    """A copy of a built experiment with attributes replaced; the shared build stays intact."""
    view = copy.copy(experiment)
    vars(view).update(changes)
    return view


def test_self_tests_refuse_a_circuit_that_does_not_score_the_reported_bit():
    experiment, clean, _ = _case("y1")
    checks, reference = experiment.logical_checks, experiment.reference_outcomes[0]
    outcome, = checks["outcome_observables"]
    assert runner._scoring(experiment, clean) == dict(
        benchmark="bell_reference", noise_qubits=378, reference_qubits=list(range(378, 390)),
        outcome_observables=[outcome], outcome_mask=checks["outcome_mask"])

    wrong_sign = {0: dataclasses.replace(reference, constant=not reference.constant)}
    with pytest.raises(ValueError, match="differs from its reference"):
        runner._scoring(_view(experiment, reference_outcomes=wrong_sign), clean)
    # An observable that the readout error does not flip, declared as the outcome.
    other = checks["outcome_mask"].index(0)
    declared = [1 if k == other else bit for k, bit in enumerate(checks["outcome_mask"])]
    for broken in (dict(checks, outcome_observables=[other]),
                   dict(checks, outcome_observables=[other], outcome_mask=declared),
                   dict(checks, outcome_mask=declared)):
        with pytest.raises(ValueError, match="Invalid outcome observables|must flip"):
            runner._scoring(_view(experiment, logical_checks=broken), clean)

    # The plain circuit has no reference: declaring one of its observables
    # the outcome does not make the readout error visible.
    plain, plain_clean, _ = _case("y1", BBPPMExperiment)
    posing = _view(plain, reference_qubits=(), reference_outcomes=plain.ppm_outcomes,
                   vertex_check_qubits=experiment.vertex_check_qubits,
                   logical_checks=dict(num_observables=11, outcome_observables=[0],
                                       outcome_mask=[1] + [0] * 10))
    with pytest.raises(ValueError, match=r"check qubit \d+ in every round must flip"):
        runner._scoring(posing, plain_clean)


def test_campaign_does_not_start_with_a_wrong_reference(tmp_path, monkeypatch):
    importorskip_safe("relay_bp")

    class WrongReference(BBPPMReferenceExperiment):
        def build(self):
            clean = super().build()
            reference = self.reference_outcomes[0]
            self.reference_outcomes[0] = dataclasses.replace(reference, constant=not reference.constant)
            return clean

    monkeypatch.setattr("lightstim.protocols.bb_ppm.BBPPMReferenceExperiment", WrongReference)
    with pytest.raises(ValueError, match="differs from its reference"):
        runner.run_campaign(sequence=Y1, rounds=3, p_values=(.001,), shots=1, workers=1,
                            run_dir=tmp_path / "run", output=tmp_path / "results.csv")
    assert not (tmp_path / "run/campaign.json").exists()
    assert not (tmp_path / "run/clean.stim").exists()
    assert not (tmp_path / "results.csv").exists()


def test_reference_benchmark_needs_three_rounds(tmp_path):
    importorskip_safe("relay_bp")
    with pytest.raises(ValueError, match="needs rounds >= 3"):
        runner.run_campaign(sequence=Y1, rounds=2, p_values=(.001,), shots=1, workers=1,
                            run_dir=tmp_path / "run", output=tmp_path / "results.csv")
    assert not (tmp_path / "run").exists()
    # The limit is the Relay adapter's. With two rounds, the two readout errors
    # of a vertex check fire the same detector and one of them changes the bit.
    experiment, _, _ = _case("y1-z-preparation")
    assert experiment.rounds == 2
    noisy = experiment.build_noisy_circuit(
        NoiseConfig(p_1q=1e-3, p_2q=1e-3, p_meas=1e-3, p_reset=1e-3, p_idle=1e-3))
    with pytest.raises(ValueError, match="Same-detector/different-observable"):
        runner._audit_dem(noisy.detector_error_model(decompose_errors=False))


def test_bell_reference_results_validate_against_the_circuit_built_now():
    """The check that the notebook makes before it shows the Bell-reference counts."""
    experiment, clean, _ = _case("y1", BBPPMReferenceExperiment)
    data = plot.read_results(
        plot.BELL_REFERENCE_RESULTS,
        expected_plan_sha256=runner.compiled_plan_sha256(experiment.plans),
        expected_experiment={"target": "Y1", "benchmark": "bell_reference", "rounds": experiment.rounds,
                             "initial_state": experiment.initial_states,
                             "final_basis": experiment.final_measure_states,
                             "noise_model": "circuit_level_with_idling",
                             "clean_circuit_sha256": hashlib.sha256(str(clean).encode()).hexdigest()})
    assert data["status"] == "complete"
    assert data["requested_shots_by_p"] == {.001: 1_500_000, .002: 40_000, .003: 3_000, .004: 1_000}
    # Every run drew samples of its own; read_results has checked that the runs add up to the rows.
    points = data["manifest"]["points"]
    assert len(points) == len({point["seed"] for point in points}) == 8


# Table 7 of Tour de gross read as relay-bp arguments, which is an inference: its row "other gross"
# (gamma 0.79, rng_width 0.45) and its settings for all gates, with gamma0 = 1 - ewainit_discount_factor
# (0.875), gamma_dist_interval = (1 - gamma) -/+ rng_width, alpha = ms_scaling_factor and
# set_max_iter = set_num_iters; its max_iter has no counterpart.
TABLE7_AS_RELAY_SETTINGS = dict(alpha=1, gamma0=1 - .875, gamma_dist_interval=(1 - .79 - .45, 1 - .79 + .45),
                                pre_iter=80, num_sets=600, set_max_iter=60, stop_nconv=5)
# The interval that the runner uses instead of that row's, tuned on the circuits the code builds now;
# in the terms of Table 7 it is gamma 0.675 and rng_width 0.375 (docs/api/bb_ppm.md).
TUNED_GAMMA_DIST_INTERVAL = (-0.05, 0.70)


def test_default_decoder_settings_are_table7_but_for_the_tuned_interval():
    """The runner decodes with Table 7 under the inferred mapping, except the memory-strength interval."""
    default = runner.normalize_decoder_params()
    assert default == runner.DEFAULT_DECODER_PARAMS
    settings = set(default) - {"seed", "logging", "stopping_criterion"}
    assert settings == set(TABLE7_AS_RELAY_SETTINGS)
    mapped = dict(TABLE7_AS_RELAY_SETTINGS)
    assert mapped.pop("gamma_dist_interval") == pytest.approx((-0.24, 0.66))
    assert tuple(default["gamma_dist_interval"]) == pytest.approx(TUNED_GAMMA_DIST_INTERVAL)
    assert {key: default[key] for key in mapped} == mapped
    # In Table 7's parameters: gamma_dist_interval = (1 - gamma) -/+ rng_width.
    low, high = default["gamma_dist_interval"]
    assert (1 - (low + high) / 2, (high - low) / 2) == pytest.approx((0.675, 0.375))


def test_bell_reference_results_were_decoded_with_the_default_parameters():
    """The recorded sweep and the runner's default are one setting."""
    default = runner.normalize_decoder_params()
    recorded = plot.read_results(plot.BELL_REFERENCE_RESULTS, decoder_params=default)
    assert recorded["parameters"] == json.loads(runner._canonical(default))
    with pytest.raises(ValueError, match="Decoder parameters differ"):
        plot.read_results(plot.BELL_REFERENCE_RESULTS, decoder_params=dict(default, num_sets=1200))


@pytest.mark.parametrize("checkpoints", runner.CHECKPOINTS)
def test_smoke_campaign_publishes_its_scoring_and_resumes_without_rebuilding(checkpoints, tmp_path, monkeypatch):
    importorskip_safe("relay_bp")
    arguments = dict(sequence=Y1, rounds=3, p_values=(.001,), shots=3, workers=1, seed=2,
                     checkpoints=checkpoints, run_dir=tmp_path / "run", output=tmp_path / "results.csv")
    rows = runner.run_campaign(**arguments)
    assert rows[0]["shots"] == 3

    manifest = runner._read(tmp_path / "results.manifest.json")
    jsonschema.validate(manifest, json.loads(SCHEMA.read_text(encoding="utf-8")))
    assert manifest["experiment"]["benchmark"] == manifest["scoring"]["benchmark"] == "bell_reference"
    assert manifest["execution"]["checkpoints"] == checkpoints
    resources = manifest["resources"]
    assert (resources["physical_qubits"], resources["reference_qubits"], resources["observables"]) == (378, 12, 24)
    campaign = runner._read(tmp_path / "run/campaign.json")
    scoring = campaign["scoring"]
    assert scoring["noise_qubits"] == 378
    assert scoring["reference_qubits"] == list(range(378, 390))
    assert len(scoring["outcome_observables"]) == 1 and scoring["outcome_mask"] is not None

    noisy = stim.Circuit.from_file(tmp_path / "run/point_000/inputs/circuit.stim")
    assert noisy.num_qubits == 390
    noise = [instruction for instruction in noisy.flattened()
             if instruction.name in ("DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "Z_ERROR")]
    assert noise and all(target.value < 378 for instruction in noise
                         for target in instruction.targets_copy())

    decoding = tmp_path / "run/point_000/decoding"
    if checkpoints == "compact":
        shard, = (decoding / "shards").iterdir()
        shots = [json.loads(line)["row"] for line in shard.read_text().splitlines()]
        assert not (decoding / "per_shot").exists() and not (decoding / "shots.json").exists()
    else:
        shots = runner._read(decoding / "shots.json")
        assert len(list(decoding.glob("per_shot/*/correction.npz"))) == 3
    assert len(shots) == 3
    assert all("outcome_failure" in row and "commuting_check_failure" in row for row in shots)
    data = plot.read_results(tmp_path / "results.csv")
    assert data["results"] == rows
    counts = data["failure_classes"][.001]
    assert (counts["outcome_failures"] + counts["commuting_check_failures"]
            - counts["outcome_and_commuting_check_failures"]) == rows[0]["logical_failures"]
    # merge_bb_ppm reads the names that the runner writes: the seed of the samples and the run's identity.
    merged = merge_results([tmp_path / "results.csv"], tmp_path / "merged.csv")
    assert merged["results"] == rows and merged["failure_classes"] == data["failure_classes"]
    point, = merged["manifest"]["points"]
    assert (point["seed"], point["point_index"], point["run_id"]) == (2, 0, campaign["run_id"])

    # A resumed campaign takes everything from campaign.json and clean.stim.
    monkeypatch.setattr(BBPPMReferenceExperiment, "build",
                        lambda self: pytest.fail("A resumed campaign rebuilt its circuit"))
    monkeypatch.setattr(runner, "_audit_dem", lambda *_: pytest.fail("A prepared point must not be regenerated"))
    monkeypatch.setattr(runner, "ProcessPoolExecutor", lambda **_: pytest.fail("Completed decode repeated"))
    assert runner.run_campaign(**arguments) == rows
    other, = set(runner.CHECKPOINTS) - {checkpoints}
    with pytest.raises(ValueError, match="Decode configuration changed"):
        runner.run_campaign(**dict(arguments, checkpoints=other))
    # The saved noise qubits must be the physical qubits of the saved circuit:
    # noise on all of its qubits would idle the references.
    campaign["scoring"]["noise_qubits"] = noisy.num_qubits
    runner._atomic_json(tmp_path / "run/campaign.json", campaign)
    with pytest.raises(ValueError, match="Saved scoring facts"):
        runner.run_campaign(**arguments)
