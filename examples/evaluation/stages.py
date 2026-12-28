"""Compare stage costs, patch footprints and accepted distillation errors.

Run with a local LightStim installation. The memory sampler always runs the
whole circuit. Early stopping is a resource model for a controller with
immediate decisions and a full restart on rejection.
"""
from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
import math

import numpy as np
import pymatching
import stim

from lightstim import Evaluation
from lightstim.evaluation import DecisionStage
from lightstim.noise import NoiseConfig
from lightstim.protocols import tg_distillation
from lightstim.protocols.memory import MemoryExperiment
from lightstim.protocols.rotated_surface_enlarge import RotatedSurfaceEnlargeExperiment
from lightstim.protocols.rotated_surface_shrink import RotatedSurfaceShrinkExperiment
from lightstim.qec_code.surface_code.rotated import RotatedSurfaceCode, RotatedSurfaceCodeExtractionBlock


def checked_circuit(experiment):
    circuit = experiment.build()
    task = Evaluation(circuit)
    assert task.verify().observable_references == {0: False}
    assert task.verify_classification(experiment).status == "correct_and_complete"
    coverage = task.verify_completeness()
    assert coverage.complete and coverage.detector_rank == circuit.num_detectors
    ideal = circuit.without_noise()
    assert coverage.covered_rank == ideal.count_determined_measurements()
    assert not any(bits.any() for bits in circuit.reference_detector_and_observable_signs())
    assert not ideal.compile_detector_sampler().sample(128, append_observables=True).any()
    return circuit


def staged_memory():
    shots, seed, p = 100_000, 817, .01
    names = ("round-1", "round-2", "live-boundary")
    circuit = checked_circuit(MemoryExperiment(
        qec_patch=RotatedSurfaceCode(distance=3), rounds=3, basis="Z", live_boundary=True,
        extraction_block_class=RotatedSurfaceCodeExtractionBlock,
        round_end_tags=names, postselect_groups=names,
        noise_model="circuit_level", noise_params=NoiseConfig(p_meas=p),
    ))
    task = Evaluation(circuit, evaluation_mode="live", stages=[DecisionStage(name) for name in names])
    result = task.run(shots=shots, seed=seed, batch_size=shots)
    summary = result.report()["metrics"]

    schedule = dict(until="live-boundary", active_qubits=17, result=result)
    late = task.estimate_resources(**schedule)
    early = task.estimate_resources(**schedule, stop_on_rejection="immediate")
    assert math.isclose(early.acceptance_rate, late.acceptance_rate)
    expected_ticks = 8 * sum(row.entered for row in result.stages) / result.metrics.accepted
    assert math.isclose(early.per_output.ticks, expected_ticks)
    assert math.isclose(early.per_output.qubit_ticks, 17 * expected_ticks)
    assert math.isclose(late.per_output.ticks, 24 / result.metrics.acceptance_rate)

    rows = replay_memory(task, result, p)
    return dict(shots=shots, seed=seed, stages=rows, errors=summary["errors"],
                conditional_ler=summary["logical_error_rate"], ler_interval_95=summary["ler_interval_95"],
                early_per_delivery=asdict(early.per_output), late_per_delivery=asdict(late.per_output))


def replay_memory(task, result, p):
    """Cross-check the tags and reported rates against this specific extraction schedule."""
    circuit = task.circuit
    shots = result.metrics.shots
    index = task.inspect()
    assert index.observable_records == {0: (24, 25, 26)}
    assert task.available_detector_indices == tuple(range(20))
    second = index.resolve_boundary("round-2")
    assert index.audit(detector_indices=[19], observable_indices=[],
                       available_records=range(second.available_measurements)).status == "violation"

    det, obs = circuit.compile_detector_sampler(seed=result.seed).sample(shots, separate_observables=True)
    keep = np.ones(shots, dtype=bool)
    rows = []
    groups = (range(4), range(4, 12), range(12, 20))
    for k, (row, group) in enumerate(zip(result.stages, groups, strict=True), start=1):
        boundary = index.resolve_boundary(row.decision_tick)
        assert boundary.end_tick == boundary.available_measurements == 8 * k
        assert index.detector_groups[row.decision_tick] == tuple(group)
        entered = int(keep.sum())
        passed = ~det[:, group].any(axis=1)
        keep &= passed
        survived = int(keep.sum())
        assert row.entered == entered and row.hard_passed == row.passed == survived
        assert row.conditional_rate == survived / entered and row.cumulative_rate == survived / shots
        # Four fixed checks must never flip. For each of four other checks
        # the readout faults have to be identical across all k rounds.
        expected = (1 - p)**(4*k) * ((1 - p)**k + p**k)**4
        assert abs(survived / shots - expected) < 6 * math.sqrt(expected * (1 - expected) / shots)
        rows.append(dict(tag=row.decision_tick, end_tick=boundary.end_tick, entered=row.entered, passed=row.passed,
                         conditional=row.conditional_rate, cumulative=row.cumulative_rate,
                         marginal=float(passed.mean())))

    # Final recovery can use the four additional detectors after delivery.
    model = circuit.detector_error_model(decompose_errors=True)
    prediction = pymatching.Matching.from_detector_error_model(model).decode_batch(det)
    failed = prediction[:, 0] != obs[:, 0]
    metrics = result.metrics
    assert metrics.accepted == metrics.scored == rows[-1]["passed"]
    assert metrics.errors == int(failed[keep].sum())
    return rows


def injection_faults():
    # In this TG schedule W0 is the output. The other three observables
    # are raw outer-code checks. No decoder or background noise is used.
    clean, _, system = tg_distillation.build_distillation_circuit(d=3, rounds_init=3, rounds_gate=1)
    with redirect_stdout(io.StringIO()):
        transform, target, checks, _, _ = tg_distillation.analyze_observables(clean, system)
    assert np.array_equal(transform, np.eye(4)) and list(target) == [0] and list(checks) == [1, 2, 3]
    assert not any(bits.any() for bits in clean.reference_detector_and_observable_signs())
    assert not clean.compile_detector_sampler().sample(128, append_observables=True).any()
    coverage = Evaluation(clean).verify_completeness()
    assert coverage.complete and coverage.detector_rank == clean.num_detectors
    assert coverage.covered_rank == clean.count_determined_measurements()

    magic = {q for q in system.data_indices
             if system.index_to_owner_map.get(q) in tg_distillation.TG_MAGIC_NAMES}
    p = .01
    noisy = tg_distillation.inject_noise(clean, magic, p=0, p_injected=p, mode="injection")
    task = Evaluation(noisy, target_observables=target, postselect_observables=checks, decoder=None)
    distance = task.fault_distance(max_order=1)
    policy = task.verify_fault_tolerance(max_order=7)
    report = policy.enumeration
    assert distance.status == "exact" and distance.minimum_order == 1
    assert policy.status == "counterexample" and policy.minimum_order == 3
    assert len(report.locations) == 7 and report.omitted_probability == 0
    assert [row.accepted_configurations for row in report.per_order] == [1, 0, 0, 7, 7, 0, 0, 1]
    assert [row.harmful_configurations for row in report.per_order] == [0, 0, 0, 7, 0, 0, 0, 1]
    # Weight enumerator of the classical [7,4,3] Hamming code. The odd
    # accepted words flip the output under this injection-only model.
    q = 1 - p
    wrong = 7 * p**3 * q**4 + p**7
    accepted = q**7 + 7 * p**4 * q**3 + wrong
    assert math.isclose(report.accepted_mass, accepted)
    assert math.isclose(report.conditional_loss, wrong / accepted)
    return dict(injection_rate=p, accepted_probability=accepted, conditional_ler=wrong / accepted,
                fault_distance=distance.minimum_order, first_accepted_failure=policy.minimum_order)


def changing_footprint():
    # Reserve the full patch for each phase, including idle allocations.
    # Keep the larger patch through the transition and the output patch
    # through final readout. Each physical layer lasts one tick here.
    result = {}
    for name, kind, profile in [
        ("grow", RotatedSurfaceEnlargeExperiment, [17] * 16 + [49] * 17),
        ("shrink", RotatedSurfaceShrinkExperiment, [49] * 17 + [17] * 16),
    ]:
        experiment = kind(basis="Z", source_rounds=2, rounds=2)
        circuit = checked_circuit(experiment)
        old = experiment.source_patch
        new = experiment.output_patch
        assert len(old.data_indices | old.syndrome_indices) == profile[0]
        assert len(new.data_indices | new.syndrome_indices) == profile[-1]
        task = Evaluation(circuit)
        occupied = task.estimate_resources(active_qubits=profile).full_run
        reserved = task.estimate_resources(active_qubits=max(profile)).full_run
        assert occupied.ticks == reserved.ticks == 33
        assert occupied.qubit_ticks == 1105 and reserved.qubit_ticks == 1617
        result[name] = dict(peak_qubits=max(profile), ticks=occupied.ticks,
                            occupied_qubit_ticks=occupied.qubit_ticks,
                            reserved_qubit_ticks=reserved.qubit_ticks)
    return result


if __name__ == "__main__":
    print(json.dumps(dict(stim=stim.__version__, pymatching=pymatching.__version__,
                          memory=staged_memory(), footprints=changing_footprint(), tg=injection_faults()),
                     indent=2, allow_nan=False))
