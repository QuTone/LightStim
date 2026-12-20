"""Check the logical Y verification boundary of rotated S teleportation."""

import pytest

from lightstim.noise.config import NoiseConfig
from lightstim.protocols.gate_teleport import SGateTeleportExperiment

from .tracker_test_utils import _annotations, _basis


@pytest.mark.parametrize("method", ["ZZ", "cnot_trans"])
@pytest.mark.parametrize("distance", [3, 5])
def test_rotated_s_teleport_verification(method, distance):
    exp = SGateTeleportExperiment(
        code="rotated_sc", state_prep="inject", method=method, distance=distance,
        noise_params=NoiseConfig.from_spec({"model": "circuit_level", "p": 0.001}),
    )
    circuit = exp.build().flattened()
    ideal = circuit.without_noise()
    physical, detectors, logicals = _annotations(ideal)
    assert len(logicals) == 1
    rows = detectors + logicals
    assert len(_basis(rows)) == len(rows) == ideal.count_determined_measurements()
    ref = int.from_bytes(ideal.reference_sample(bit_packed=True), "little")
    assert all((ref & row).bit_count() % 2 == 0 for row in rows)
    assert not ideal.compile_detector_sampler(seed=42).sample(128, append_observables=True).any()

    # Direct MY also has deterministic logical parity, but no terminal
    # syndrome constraints. Every final X readout bit must now be checked.
    output = set(exp.system.patches[exp.input_name][0].data_indices)
    assert physical[-1].name == "MX"
    assert {t.value for t in physical[-1].targets_copy()} == output
    start = ideal.num_measurements - len(output)
    terminal = [row >> start for row in detectors]
    assert len(_basis(terminal)) == (distance**2 - 1) // 2
    assert all(any(row & (1 << q) for row in terminal) for q in range(len(output)))

    # The fold is a noiseless SE round on the output alone. Do not perform
    # another extraction on the already measured resource or bridge.
    fold = next(i for i, op in enumerate(physical) if op.name == "CZ")
    reset = max(i for i in range(fold) if physical[i].name == "R")
    assert "S_DAG" in [op.name for op in physical[fold:]]
    for op in physical[reset:-1]:
        if op.name != "TICK":
            assert op.tag == "noiseless"
            assert all(exp.system.index_to_owner_map[t.value] == exp.input_name
                       for t in op.targets_copy())

    # Corner injection can itself flip the logical state. Isolate the
    # teleportation by dropping only noise through the last preparation
    # syndrome measurement, retaining noisy physical readout on both patches.
    remaining = exp.rounds_prep * 2 * (distance**2 - 1)
    for i, op in enumerate(circuit):
        remaining -= op.num_measurements
        if remaining == 0:
            break
    assert remaining == 0 and op.name == "M"
    probe = circuit[:i + 1].without_noise() + circuit[i + 1:]
    dem = probe.detector_error_model().flattened()
    assert dem.num_errors > 0
    for error in dem:
        if error.type == "error":
            assert any(t.is_relative_detector_id() for t in error.targets_copy())
