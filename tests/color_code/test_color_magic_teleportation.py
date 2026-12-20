"""S-gate teleportation by color-code lattice surgery, with selectable injection.

Covers the surgery coupler (noiseless contract and circuit distance in both bases), the full
teleportation circuit (noiseless contract, the Pauli-frame correction, both injections) and the
experiment's options.
"""

import sys
import pathlib

import numpy as np
import pytest
import stim

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from conftest import build_quiet

from lightstim.ir.builder import CircuitBuilder
from lightstim.ir.qec_system import QECSystem
from lightstim.ir.tracker import SyndromeTracker
from lightstim.noise.config import NoiseConfig
from lightstim.protocols.color_magic_teleportation import ColorMagicTeleportationExperiment
from lightstim.qec_code.color_code import (
    ColorCode,
    ColorCodeSurgeryBlock,
    ColorCodeZZSurgeryCoupler,
)

pytestmark = pytest.mark.smoke


def build(distance, **kwargs):
    return build_quiet(ColorMagicTeleportationExperiment(distance=distance, **kwargs).build)


def raw_observable(circuit, shots=200):
    """Parity of each observable's records in the raw (not reference-relative) measurement samples."""
    count, records = 0, {}
    for instruction in circuit.flattened():
        if instruction.name in ("M", "MX", "MY", "MR", "MRX"):
            count += len(instruction.targets_copy())
        elif instruction.name == "OBSERVABLE_INCLUDE":
            records.setdefault(int(instruction.gate_args_copy()[0]), []).extend(count + t.value for t in instruction.targets_copy())
    samples = circuit.compile_sampler(seed=3).sample(shots).astype(np.uint8)
    return {k: np.bitwise_xor.reduce(samples[:, v], axis=1) for k, v in records.items()}


def surgery_circuit(distance, basis):
    """Two patches initialized in ``basis``, merged for Z_A Z_B, split and read out; returns the builder."""
    system = QECSystem()
    system.add_patch(ColorCode(distance=distance, mirrored=True), name="lower")
    system.add_patch(ColorCode(distance=distance), name="upper", offset=(0, 3))
    system.register_coupler(ColorCodeZZSurgeryCoupler(), patch_names=["lower", "upper"], name="zz")
    builder = CircuitBuilder(SyndromeTracker(system.num_qubits, expected_num_logicals=system.num_logicals), system)
    builder.write_coordinates()
    extraction = lambda: ColorCodeSurgeryBlock(system).circuit
    init = {q: basis for q in system.data_indices if system.index_to_owner_map[q] in ("lower", "upper")}
    builder.initialize(init, n=system.num_qubits)
    builder.apply_syndrome_extraction(extraction(), rounds=2)
    builder.circuit.append("TICK")
    builder.activate_coupler("zz")
    ladder = sorted(system.local_to_global_map["zz"][q] for q in system.coupler_patches["zz"].data_indices)
    builder.initialize({q: "X" for q in ladder}, n=system.num_qubits)
    builder.apply_syndrome_extraction(extraction(), rounds=distance)
    builder.apply_mid_data_readout({q: "X" for q in ladder})
    builder.deactivate_coupler("zz")
    builder.apply_syndrome_extraction(extraction(), rounds=2)
    builder.apply_data_readout(init)
    return builder


def circuit_distance(builder, p=1e-3):
    noisy = builder.build_noisy_circuit(NoiseConfig(p_1q=p, p_2q=p, p_meas=p, p_reset=p), "circuit_level")
    stripped = stim.Circuit()
    for instruction in noisy:
        if not (instruction.name == "OBSERVABLE_INCLUDE" and instruction.tag == "logical-history"):
            stripped.append(instruction)
    errors = stripped.search_for_undetectable_logical_errors(
        dont_explore_detection_event_sets_with_size_above=6,
        dont_explore_edges_with_degree_above=6,
        dont_explore_edges_increasing_symptom_degree=False,
        canonicalize_circuit_errors=True,
    )
    return len(errors)


@pytest.mark.parametrize("offset", [(0, 0), (0.1, -0.2)])
def test_mirrored_layout_preserves_schedule_slots(offset):
    original = ColorCode(distance=5)
    patch = ColorCode(distance=5, mirrored=True, shift=offset)
    assert patch.mirrored and not original.mirrored
    assert patch.shift == offset
    assert patch.qubit_coords == {
        q: patch.snap_coord((x + offset[0], -y + offset[1]))
        for q, (x, y) in original.qubit_coords.items()
    }
    assert set(patch.lattice.data_coords) == set(patch.data_coords)
    by_center = {f.center: f for f in patch.lattice.faces}
    assert set(by_center) == set(patch.lattice.candidate_face_coords)
    assert set(patch.lattice.positions) == set(patch.data_coords) | set(by_center)
    for source, face in zip(original.faces, patch.faces):
        geometry = by_center[face["center"]]
        expected = tuple(None if n is None else patch.qubit_coords[n[1]] for n in source["data_neighbors"])
        assert geometry.ordered_data_coords == expected
        assert tuple(n[0] if n else None for n in face["data_neighbors"]) == expected
        for basis in ("x", "z"):
            tile = face[f"{basis}_tile"]
            assert tile in patch.tiles and tile.ordered_data_coords == expected
            assert tile.measurement_coord == getattr(geometry, f"{basis}_measurement_coord")
            assert tile.measurement_coord == face[f"{basis}_ancilla_coord"]
            assert tile.measurement_coord == patch.qubit_coords[face[f"{basis}_ancilla_idx"]]


@pytest.mark.parametrize("distance", [3, 5])
def test_ladder_at_fractional_offset(distance):
    system = QECSystem()
    upper = system.add_patch(ColorCode(distance=distance), name="upper", offset=(0.1, 3.2))
    lower = system.add_patch(ColorCode(distance=distance, mirrored=True), name="lower", offset=(0.1, 0.2))
    for patch in (upper, lower):
        assert set(patch.lattice.data_coords) == set(patch.data_coords)
    system.register_coupler(ColorCodeZZSurgeryCoupler(), patch_names=["lower", "upper"], name="zz")
    ladder = system.coupler_patches["zz"]
    assert len(ladder.data_indices) == 3 * distance - 2
    assert len(ladder.syndrome_indices) == 3 * distance - 1


@pytest.mark.parametrize("distance", [3, 5, 7])
@pytest.mark.parametrize("basis", ["Z", "X"])
def test_surgery_noiseless_contract(distance, basis):
    circuit = build_quiet(lambda: surgery_circuit(distance, basis).circuit)
    detectors, observables = circuit.compile_detector_sampler(seed=1).sample(200, separate_observables=True)
    assert circuit.num_detectors > 0
    assert not detectors.any() and not observables.any()
    circuit.detector_error_model()


@pytest.mark.parametrize("distance", [3, pytest.param(5, marks=pytest.mark.slow)])
@pytest.mark.parametrize("basis", ["Z", "X"])
def test_surgery_has_full_circuit_distance(distance, basis):
    """Removing the ladder with the mid-circuit readout keeps the merged -> original X-check transition
    detectors; with the closing readout the X basis has a weight-1 undetectable fault."""
    builder = build_quiet(lambda: surgery_circuit(distance, basis))
    assert circuit_distance(builder) >= distance


@pytest.mark.parametrize("distance", [3, 5, 7])
@pytest.mark.parametrize("injection", ["rzz", "unitary"])
def test_teleportation_noiseless_contract(distance, injection):
    c = build(distance, injection=injection)
    detectors, observables = c.compile_detector_sampler(seed=1).sample(200, separate_observables=True)
    assert c.num_detectors > 0 and c.num_observables == 1
    assert not detectors.any() and not observables.any()
    c.detector_error_model()


@pytest.mark.parametrize("injection", ["rzz", "unitary"])
def test_the_compute_patch_holds_S_up_to_the_Z_frame(injection):
    """Raw observable: p xor q is folded in, so the Y readout (S_DAG then X) is exactly +1; S instead of S_DAG gives -1."""
    experiment = ColorMagicTeleportationExperiment(distance=3, injection=injection, readout="none")
    build_quiet(experiment.build)
    builder, compute = experiment.builder, experiment.compute_patch
    experiment.logical_executor.apply_logical_operation(op_name="logical_y_readout", patches=[compute])
    assert set(raw_observable(builder.circuit)[0]) == {0}

    experiment = ColorMagicTeleportationExperiment(distance=3, injection=injection, readout="none")
    build_quiet(experiment.build)
    experiment.logical_executor.apply_logical_operation(op_name="transversal_s", patches=[experiment.compute_patch], noiseless=True)
    experiment.builder.apply_data_readout({q: "X" for q in sorted(experiment.compute_patch.data_indices)})
    assert set(raw_observable(experiment.builder.circuit)[0]) == {1}


def test_injection_is_post_selected_only_in_the_injection_stage():
    tagged = lambda c: [i for i in c if i.name == "DETECTOR" and i.tag == "post-select"]
    full = build(3, post_select_mode="full_postselection")
    assert 0 < len(tagged(full)) < full.num_detectors // 3
    assert not tagged(build(3, post_select_mode="full_qec"))


@pytest.mark.parametrize("distance", [3, 5])
@pytest.mark.parametrize("injection", ["rzz", "unitary"])
def test_injection_leaves_compute_patch_untouched(distance, injection):
    experiment = ColorMagicTeleportationExperiment(distance=distance, injection=injection)
    circuit = build_quiet(experiment.build)
    compute = experiment.compute_patch
    for op in circuit.flattened():
        if op.name == "QUBIT_COORDS":
            continue
        targets = {t.value for t in op.targets_copy() if t.is_qubit_target}
        if targets & (compute.data_indices | compute.syndrome_indices):
            assert op.name == "RX"
            assert compute.data_indices <= targets
            break
    else:
        pytest.fail("Missing compute initialization")


@pytest.mark.parametrize("injection", ["rzz", "unitary"])
def test_teleportation_uses_each_qubit_at_most_once_per_tick(injection):
    busy = set()
    for op in build(3, injection=injection).flattened():
        if op.name == "TICK":
            busy.clear()
        elif op.name != "QUBIT_COORDS":
            for target in op.targets_copy():
                if target.is_qubit_target:
                    assert target.value not in busy, op
                    busy.add(target.value)


def test_experiment_options():
    with pytest.raises(ValueError, match="superdense"):
        ColorCode(distance=3, layout="raw", mirrored=True)
    with pytest.raises(ValueError, match="injection"):
        ColorMagicTeleportationExperiment(injection="magic")
    with pytest.raises(ValueError, match="odd"):
        ColorMagicTeleportationExperiment(distance=4)
    with pytest.raises(ValueError, match="flag"):
        ColorMagicTeleportationExperiment(post_select_mode="flag_only", flag=False)
    with pytest.raises(ValueError, match="rounds_init"):
        ColorMagicTeleportationExperiment(rounds_init=0)
    unflagged = build(3, flag=False)
    assert unflagged.num_qubits == build(3, flag=True).num_qubits - 1
    assert build(3, rounds=5).num_detectors > build(3, rounds=3).num_detectors
    assert build(3, readout="none").num_observables == 0
