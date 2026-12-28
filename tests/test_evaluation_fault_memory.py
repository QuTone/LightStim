"""Compare bounded fault searches with independent checks on surface code memories."""

from itertools import combinations
from math import comb

import numpy as np
import pymatching
import pytest
import stim

from lightstim import Evaluation
from lightstim.analysis.faults import FaultEnumerator
from lightstim.noise import NoiseConfig
from lightstim.protocols.memory import MemoryExperiment
from lightstim.qec_code.surface_code.rotated import RotatedSurfaceCode, RotatedSurfaceCodeExtractionBlock
from lightstim.simulation.decoder_backend import DecoderConfig


pytestmark = pytest.mark.smoke
_P = 0.01


@pytest.fixture(scope="module")
def memory():
    circuit = MemoryExperiment(
        qec_patch=RotatedSurfaceCode(distance=3),
        extraction_block_class=RotatedSurfaceCodeExtractionBlock,
        rounds=3, basis="Z", live_boundary=True,
        noise_model="circuit_level", noise_params=NoiseConfig(p_meas=_P),
    ).build()
    assert circuit.num_measurements == 33
    assert not any(bits.any() for bits in circuit.reference_detector_and_observable_signs())
    coverage = Evaluation(circuit).verify_completeness()
    assert coverage.detector_rank == 24
    assert coverage.covered_rank == circuit.without_noise().count_determined_measurements() == 25
    return circuit


@pytest.fixture(scope="module")
def record_flips(memory):
    # Each site is a single X immediately before Z readout. Flip the physical
    # measurement bits directly, independently of the enumerator's signatures.
    flat = memory.flattened()
    qubits = []
    for i, op in enumerate(flat):
        if op.name == "M":
            error = flat[i - 1]
            assert error.name == "X_ERROR" and error.gate_args_copy() == [_P]
            assert error.targets_copy() == op.targets_copy()
            qubits.extend(t.value for t in op.targets_copy())
    assert len(qubits) == 33
    patterns = [sites for k in range(4) for sites in combinations(range(33), k)]
    assert len(patterns) == 6018
    records = np.tile(memory.reference_sample(), (len(patterns), 1))
    for row, sites in zip(records, patterns, strict=True):
        row[list(sites)] ^= True
    det, obs = memory.compile_m2d_converter().convert(measurements=records, separate_observables=True)
    np.testing.assert_array_equal(obs[:, 0], np.logical_xor.reduce(records[:, 24:27], axis=1))
    return qubits, patterns, det, obs


@pytest.mark.parametrize("mode, expected_counts, first", [
    ("live", [(1, 0), (9, 0), (36, 18), (88, 56)], (24, 27)),
    ("diagnostic", [(1, 0), (0, 0), (2, 0), (12, 8)], (24, 27, 30)),
])
def test_first_accepted_decoding_failure(memory, record_flips, mode, expected_counts, first):
    qubits, patterns, det, obs = record_flips
    selected = range(20 if mode == "live" else 24)
    ev = Evaluation(memory, postselect_detectors=selected, evaluation_mode=mode)
    assert ev.available_detector_indices == tuple(range(20))
    if mode == "live":
        report = ev.verify_fault_tolerance(max_order=3, decoder="pymatching")
    else:
        live = Evaluation(memory, postselect_detectors=selected, evaluation_mode="live")
        with pytest.raises(ValueError, match="D20"):
            live.verify_fault_tolerance(max_order=3, decoder="pymatching")
        with pytest.warns(UserWarning, match="D20"):
            report = ev.verify_fault_tolerance(max_order=3, decoder="pymatching")
    assert report.verification.evaluation_mode == mode

    # Both recovery decoders see all 24 columns. Only the decision inputs vary.
    matching = pymatching.Matching.from_detector_error_model(memory.detector_error_model(decompose_errors=True))
    accepted = ~det[:, selected].any(axis=1)
    harmful = accepted & (obs ^ matching.decode_batch(det)).any(axis=1)
    assert patterns[np.flatnonzero(harmful)[0]] == first
    assert report.status == "counterexample"
    assert report.criterion == "accepted_loss" and report.minimum_order == len(first)
    assert report.first_failure.faults == tuple((site, 0) for site in first)
    assert [site.qubits for site in report.enumeration.locations] == [(q,) for q in qubits]
    replay = FaultEnumerator(
        memory, decoder_config=DecoderConfig("pymatching"), post_select_detector_indices=selected,
    )
    assert replay.evaluate(report.first_failure.faults) == report.first_failure.response
    for i, sites in enumerate(patterns):
        response = replay.evaluate(tuple((site, 0) for site in sites))
        assert response.acceptance == accepted[i] and response.accepted_loss == harmful[i]

    start = 0
    for row, expected in zip(report.enumeration.per_order, expected_counts, strict=True):
        k = row.order
        assert row.configurations == comb(33, k)
        end = start + row.configurations
        assert (accepted[start:end].sum(), harmful[start:end].sum()) == expected
        assert (row.accepted_configurations, row.harmful_configurations) == expected
        weight = _P**k * (1 - _P)**(33 - k)
        assert row.accepted_mass == pytest.approx(expected[0] * weight)
        assert row.loss_mass == pytest.approx(expected[1] * weight)
        start = end
    assert start == len(patterns)


def test_mode_checks_the_claim_without_changing_the_valid_fault_experiment(memory):
    defaults = Evaluation(memory, postselect_detectors=None, evaluation_mode="live").verify()
    assert defaults.postselect_source == "tagged" and defaults.postselect_detectors == ()
    task = Evaluation(memory, postselect_detectors=range(20), evaluation_mode="live", required_fault_distance=3)
    live = task.verify_fault_tolerance(max_order=2)
    assert live.distance_verdict is live.required_fault_distance is None
    diagnostic = Evaluation(memory, postselect_detectors=range(20)).verify_fault_tolerance(max_order=2)
    assert live.verification.evaluation_mode == "live"
    assert diagnostic.verification.evaluation_mode == "diagnostic"
    assert live.enumeration == diagnostic.enumeration
    assert live.minimum_order == diagnostic.minimum_order == 2
    with pytest.raises(TypeError, match="evaluation_mode"):
        task.verify_fault_tolerance(max_order=2, evaluation_mode="diagnostic")


@pytest.mark.parametrize("default, override", [("pymatching", None), (None, "pymatching")])
def test_sampling_and_verification_share_task_recovery(memory, default, override):
    task = Evaluation(memory, decoder=default, evaluation_mode="live", postselect_detectors=range(20))
    for value, options in [(default, {}), (override, {"decoder": override}), (default, {})]:
        report = task.verify_fault_tolerance(max_order=2, **options)
        sample = task.run(shots=512, seed=7, **options)
        reference = Evaluation(memory, postselect_detectors=range(20), evaluation_mode="live")
        assert sample.metrics == reference.run(shots=512, seed=7, decoder=value).metrics
        expected = None if value is None else DecoderConfig(value)
        assert sample.decoder == report.decoder == expected
        assert report.minimum_order == (1 if value is None else 2)
    assert task.fault_distance(max_order=2).decoder is None


def test_task_copies_decoder_configuration(memory):
    config = DecoderConfig("pymatching")
    task = Evaluation.from_stim(memory, decoder=config)
    config.on_decode_failure = "discard"
    task.decoder.params["unused"] = True
    result = task.verify_fault_tolerance(max_order=1)
    assert result.status == "passed_through_order"
    result.decoder.name = "other"
    assert task.decoder == task.run(shots=4).decoder == DecoderConfig("pymatching")
    with pytest.raises(TypeError, match="decoder"):
        Evaluation(memory, decoder=False)


def test_distance_uses_all_detectors_and_raw_logical_flips(memory, record_flips):
    _, patterns, det, obs = record_flips
    # Filtering on L0 would hide every witness. Neither selection applies to distance.
    ev = Evaluation(memory, postselect_detectors=range(20), postselect_observables=[0], required_fault_distance=3)
    shallow = ev.fault_distance(max_order=1)
    assert shallow.status == "lower_bound" and shallow.lower_bound == 2
    assert shallow.distance_verdict == "inconclusive"
    partial = ev.fault_distance(max_order=2)
    assert partial.status == "lower_bound" and partial.lower_bound == 3
    assert partial.minimum_order is None and partial.distance_verdict == "met"
    report = ev.fault_distance(max_order=3)
    silent_flip = ~det.any(axis=1) & obs[:, 0]
    first = patterns[np.flatnonzero(silent_flip)[0]]
    assert first == (24, 27, 30)
    assert report.criterion == "undetected_flip" and report.decoder is None
    assert report.status == "exact" and report.minimum_order == 3
    assert report.required_fault_distance == 3 and report.distance_verdict == "met"
    assert report.first_failure.faults == tuple((site, 0) for site in first)
    assert report.enumeration.per_order[3].harmful_configurations == silent_flip.sum() == 8


@pytest.mark.parametrize("schedule", ["parallel", "perpendicular"])
def test_check_distance_three_with_two_faults_and_replay(schedule):
    experiment = MemoryExperiment(
        qec_patch=RotatedSurfaceCode(distance=3), rounds=3, basis="X",
        extraction_block_class=RotatedSurfaceCodeExtractionBlock,
        se_block_kwargs={"scheduling": schedule}, noise_model="circuit_level",
        noise_params=NoiseConfig(p_1q=.001, p_2q=.001, p_meas=.001, p_reset=.001),
    )
    circuit = experiment.build()
    task = Evaluation(circuit, required_fault_distance=3)
    assert task.verify().observable_references == {0: False}
    assert not any(bits.any() for bits in circuit.reference_detector_and_observable_signs())
    assert task.verify_completeness().complete
    assert task.verify_classification(experiment).status == "correct_and_complete"
    result = task.fault_distance(max_order=2)
    assert result.checked_through == 2
    assert [row.configurations for row in result.enumeration.per_order] == [1, 1218, 733521]
    locations = result.enumeration.locations
    if schedule == "parallel":
        assert result.status == "exact" and result.minimum_order == 2
        assert result.distance_verdict == "below_target"
        faults = result.first_failure.faults
    else:
        assert result.status == "lower_bound" and result.lower_bound == 3
        assert result.minimum_order is None and result.distance_verdict == "met"
        # Independently supply the upper bound by flipping a full row of
        # the final X readouts. No search through all triples is needed.
        faults = tuple((i, 0) for i in range(len(locations) - 9, len(locations) - 6))
        assert [locations[i].gate for i, _ in faults] == ["Z_ERROR"] * 3
        assert [locations[i].qubits for i, _ in faults] == [(1,), (2,), (3,)]

    # Force just these physical Paulis. Probability-one noise preserves
    # the noiseless reference when checking Stim detector samples.
    replay = stim.Circuit()
    for offset, op in enumerate(circuit.flattened()):
        if op.name not in {"DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "Z_ERROR", "Y_ERROR"}:
            replay.append(op)
        for site, alternative in faults:
            if locations[site].instruction_index == offset:
                for q, pauli in locations[site].alternatives[alternative].paulis:
                    replay.append(pauli + "_ERROR", [q], 1)
    det, obs = replay.compile_detector_sampler().sample(16, separate_observables=True)
    assert not det.any() and obs.all()
