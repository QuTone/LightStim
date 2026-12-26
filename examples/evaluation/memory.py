"""Trade acceptance for conditional logical error rate in a d=3 Z memory.

Run with the core LightStim package installed. See docs/api/evaluation.md.
"""

from importlib.metadata import version
import json

import numpy as np
import pymatching

from lightstim import Evaluation
from lightstim.evaluation import ComplementaryGap, GapRejection
from lightstim.noise import NoiseConfig, NoiseInjector
from lightstim.protocols.memory import MemoryExperiment
from lightstim.qec_code.surface_code.rotated import (
    RotatedSurfaceCode,
    RotatedSurfaceCodeExtractionBlock,
)


SEED = 817
SHOTS = 10_000


def summarize(evaluation, metrics):
    # Assume all 17 qubits stay allocated until the decision, including idles.
    costs = evaluation.estimate_resources(
        until="live_boundary",
        active_qubits=evaluation.circuit.num_qubits,
        acceptance_rate=metrics.acceptance_rate,
    )
    return {
        "shots": metrics.shots,
        "accepted": metrics.accepted,
        "scored": metrics.scored,
        "unscored": metrics.unscored,
        "errors": metrics.errors,
        "acceptance_rate": metrics.acceptance_rate,
        "logical_error_rate": metrics.logical_error_rate,
        "qubit_ticks_per_accepted": costs.per_output.qubit_ticks if costs.per_output else None,
    }


def main():
    experiment = MemoryExperiment(
        qec_patch=RotatedSurfaceCode(distance=3),
        extraction_block_class=RotatedSurfaceCodeExtractionBlock,
        rounds=3, basis="Z", live_boundary=True,
    )
    circuit = experiment.build()
    clean = Evaluation(circuit)
    report = clean.verify(evaluation_mode="live")
    coverage = clean.verify_completeness()
    roles = clean.verify_classification(experiment)
    assert roles.complete, roles
    assert (coverage.detector_rank, coverage.observable_rank_mod_detectors) == (24, 1)
    assert coverage.covered_rank == coverage.determined_rank == 25
    assert circuit.count_determined_measurements() == 25
    assert not any(bits.any() for bits in circuit.reference_detector_and_observable_signs())
    assert report.observable_references == {0: False}
    assert clean.inspect().observable_records == {0: (24, 25, 26)}  # top row, logical Z
    ideal = clean.run(shots=256, evaluation_mode="live").metrics
    assert (ideal.accepted, ideal.scored, ideal.errors) == (256, 256, 0)

    noise = NoiseInjector.from_circuit_level_with_idling(
        NoiseConfig(p_idle=0.01, p_meas=0.01), list(range(circuit.num_qubits))
    )
    baseline = Evaluation(circuit, noise_injector=noise)
    selected = Evaluation(baseline.circuit, postselect_detectors=[19])
    visible = selected.available_detector_indices
    assert report.available_measurements == 24 and visible == tuple(range(20))
    # The default gap would read all detectors, including final data readout.
    try:
        selected.verify(evaluation_mode="live", soft_postselection=GapRejection(2))
    except ValueError as exc:
        assert "D20" in str(exc)
    else:
        raise AssertionError("The live decision used a detector from final readout")

    gap = ComplementaryGap(observable=0, detector_indices=visible)
    rule = GapRejection(minimum_gap=2, gap=gap)
    settings = dict(
        shots=SHOTS, seed=SEED, batch_size=SHOTS, evaluation_mode="live", decoder="pymatching"
    )
    unfiltered = baseline.run(**settings).metrics
    result = selected.run(**settings, soft_postselection=rule)
    assert result.verification.gap_inputs.status == "ok"
    metrics = result.metrics
    assert unfiltered.accepted == unfiltered.scored == SHOTS
    assert 0 < metrics.errors < metrics.scored == metrics.accepted < SHOTS

    # Replay the same Stim batch and count by hand. Only final recovery sees D20-D23.
    noisy = selected.circuit
    det, obs = noisy.compile_detector_sampler(seed=SEED).sample(SHOTS, separate_observables=True)
    scores = gap.compile(noisy).compute(det)
    keep = ~det[:, 19] & scores.valid & (scores.gap >= rule.minimum_gap)
    model = noisy.detector_error_model(decompose_errors=True)
    decoder = pymatching.Matching.from_detector_error_model(model)
    failed = decoder.decode_batch(det)[:, 0] != obs[:, 0]
    assert unfiltered.errors == failed.sum()
    assert metrics.accepted == keep.sum() and metrics.errors == failed[keep].sum()

    return {
        "versions": {name: version(name) for name in ("lightstim", "stim", "pymatching")},
        "seed": SEED,
        "classification": roles.status,
        "covered_rank": coverage.covered_rank,
        "available_measurements": report.available_measurements,
        "ideal": summarize(clean, ideal),
        "unfiltered": summarize(baseline, unfiltered),
        "D19_and_gap": summarize(selected, metrics),
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
