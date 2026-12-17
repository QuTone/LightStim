"""End-to-end unrotated resizing, including the sign of the readout."""

from inspect import signature

import pytest
import stim

from lightstim.noise.config import NoiseConfig
from lightstim.protocols import (
    RotatedSurfaceEnlargeExperiment,
    RotatedSurfaceShrinkExperiment,
    UnrotatedSurfaceEnlargeExperiment,
    UnrotatedSurfaceShrinkExperiment,
)


@pytest.mark.parametrize(("rotated", "unrotated"), [
    (RotatedSurfaceEnlargeExperiment, UnrotatedSurfaceEnlargeExperiment),
    (RotatedSurfaceShrinkExperiment, UnrotatedSurfaceShrinkExperiment),
])
def test_surface_resize_constructor_parity(rotated, unrotated):
    assert signature(unrotated) == signature(rotated)


@pytest.mark.parametrize("basis", ["X", "Z"])
@pytest.mark.parametrize(
    ("experiment_class", "distance", "target", "rounds"),
    [
        (UnrotatedSurfaceEnlargeExperiment, 3, 5, 1),
        (UnrotatedSurfaceEnlargeExperiment, 3, 7, 2),
        (UnrotatedSurfaceEnlargeExperiment, 5, 7, 1),
        (UnrotatedSurfaceShrinkExperiment, 5, 3, 0),
        (UnrotatedSurfaceShrinkExperiment, 7, 3, 2),
        (UnrotatedSurfaceShrinkExperiment, 7, 5, 1),
    ],
)
def test_unrotated_resize_readout(experiment_class, distance, target, rounds, basis):
    experiment = experiment_class(
        distance=distance, target_distance=target, basis=basis,
        source_rounds=2, rounds=rounds,
    )
    circuit = experiment.build()
    assert experiment.source_patch.distance_x == distance
    assert experiment.output_patch.distance_x == target
    assert experiment.system.patches["patch"][0].distance_x == target
    source = experiment.source_patch.data_indices
    output = experiment.output_patch.data_indices
    if distance < target:
        assert source < output
    else:
        assert output < source

    # Each data qubit is measured exactly once, including removed sites.
    assert circuit.num_qubits == (2 * max(distance, target) - 1) ** 2
    assert circuit.num_measurements == (
        2 * distance * (distance - 1) * experiment.source_rounds
        + 2 * target * (target - 1) * rounds
        + len(source | output)
    )
    flat = circuit.flattened()
    assert sum(op.name == "CX" for op in flat) == 4 * (experiment.source_rounds + rounds)
    assert not any(op.tag == "post-select" for op in flat)
    assert circuit.num_observables == 1
    assert circuit.count_determined_measurements() == circuit.num_detectors + 1
    circuit.detector_error_model(decompose_errors=True)
    assert not circuit.compile_detector_sampler(seed=52).sample(32, append_observables=True).any()

    # Detector sampling subtracts a reference. Verify both absolute signs
    # by flipping the prepared logical eigenstate before any entangling gate.
    assert flat.has_flow(stim.Flow("1 -> obs[0]"))
    flip = "Z" if basis == "X" else "X"
    logical = next(op for op in experiment.source_patch.logical_ops if op["type"] == flip)
    first_cx = next(i for i, op in enumerate(flat) if op.name == "CX")
    flat.insert(first_cx, stim.CircuitInstruction(flip, logical["data_indices"]))
    assert flat.has_flow(stim.Flow("-1 -> obs[0]"))
    assert experiment.build() == circuit


@pytest.mark.parametrize("experiment_class", [
    UnrotatedSurfaceEnlargeExperiment, UnrotatedSurfaceShrinkExperiment,
])
def test_unrotated_resize_idle_noise_tracks_active_data(experiment_class):
    experiment = experiment_class(
        rounds=1, noise_params=NoiseConfig(p_idle=.001), noise_model="code_capacity",
    )
    circuit = experiment.build()
    idle_targets = [
        {q.value for q in op.targets_copy()}
        for op in circuit.flattened() if op.name == "DEPOLARIZE1"
    ]
    assert idle_targets == [experiment.source_patch.data_indices, experiment.output_patch.data_indices]


@pytest.mark.parametrize(("experiment_class", "rounds"), [
    (UnrotatedSurfaceEnlargeExperiment, 1),
    (UnrotatedSurfaceShrinkExperiment, 0),
])
def test_unrotated_resize_default_and_noise(experiment_class, rounds):
    experiment = experiment_class(
        noise_params=NoiseConfig(p_1q=.001, p_2q=.001, p_meas=.001, p_reset=.001, p_idle=.001),
    )
    noisy = experiment.build()
    clean = experiment.builder.to_stim_circuit()
    assert experiment.source_rounds == 1
    assert experiment.rounds == rounds
    assert sum(op.name == "CX" for op in clean.flattened()) == 4 * (1 + rounds)
    assert noisy.without_noise() == clean
    assert not any(op.tag == "noiseless" for op in clean.flattened())
    assert "DEPOLARIZE2" in str(noisy)
    assert noisy.detector_error_model(decompose_errors=True).num_errors > 0


@pytest.mark.parametrize(("experiment_class", "kwargs"), [
    (UnrotatedSurfaceEnlargeExperiment, {"distance": 1}),
    (UnrotatedSurfaceEnlargeExperiment, {"target_distance": 3}),
    (UnrotatedSurfaceEnlargeExperiment, {"target_distance": 6}),
    (UnrotatedSurfaceEnlargeExperiment, {"rounds": 0}),
    (UnrotatedSurfaceEnlargeExperiment, {"rounds": True}),
    (UnrotatedSurfaceEnlargeExperiment, {"direction": "-x,-y"}),
    (UnrotatedSurfaceShrinkExperiment, {"distance": True}),
    (UnrotatedSurfaceShrinkExperiment, {"target_distance": 7}),
    (UnrotatedSurfaceShrinkExperiment, {"source_rounds": 0}),
    (UnrotatedSurfaceShrinkExperiment, {"rounds": -1}),
    (UnrotatedSurfaceShrinkExperiment, {"basis": "Y"}),
    (UnrotatedSurfaceShrinkExperiment, {"direction": "+x,+y"}),
])
def test_unrotated_resize_rejects_invalid_parameters(experiment_class, kwargs):
    with pytest.raises(ValueError):
        experiment_class(**kwargs)
