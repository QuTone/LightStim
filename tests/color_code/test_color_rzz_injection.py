"""Flagged R_Z(theta) injection on the superdense color code, for any odd distance.

Covers the geometry plan, the LightStim noiseless contract, the flag, the first-order logical
fault coefficient, the exact injected state (Clifft, real R_ZZ(theta)) and post-selection modes.
"""

import math
import sys
import pathlib

import numpy as np
import pytest
import stim

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from conftest import build_quiet

from lightstim.ir.qec_system import QECSystem
from lightstim.noise.config import NoiseConfig
from lightstim.noise.injector import NoiseInjector
from lightstim.protocols.color_rzz_injection import ColorRZZInjectionExperiment
from lightstim.qec_code.color_code import (
    RZ_STANDIN_TAG,
    RZZ_STANDIN_TAG,
    ColorCode,
    ColorCodeBellMultiplexingBlock,
    ColorCodeRZZInjectionPlan,
    ColorCodeWithFlag,
    to_clifft_text,
)

pytestmark = pytest.mark.smoke


@pytest.mark.parametrize("gate", ["S", "S_DAG"])
def test_rotation_export_rejects_unrelated_physical_proxy(gate):
    with pytest.raises(ValueError, match="Unresolved physical gate placeholder"):
        to_clifft_text(stim.Circuit(f"{gate}[true-T] 0"), math.pi / 4)


def build(distance, **kwargs):
    return build_quiet(ColorRZZInjectionExperiment(distance=distance, **kwargs).build)


def undetected_logical_coefficient(circuit, p):
    """Sum of the probabilities of the detector error model's mechanisms that flip the observable and no detector, over p."""
    dem = circuit.detector_error_model(approximate_disjoint_errors=True, ignore_decomposition_failures=True)
    total, count = 0.0, 0
    for error in dem.flattened():
        targets = error.targets_copy()
        if error.type == "error" and not any(t.is_relative_detector_id() for t in targets) \
                and any(t.is_logical_observable_id() for t in targets):
            total, count = total + error.args_copy()[0], count + 1
    return count, total / p


@pytest.mark.parametrize("distance", [3, 5, 7, 9, 11])
def test_plan_geometry(distance):
    system = QECSystem()
    patch = system.add_patch(ColorCodeWithFlag(distance=distance), name="p", offset=(10, 4))
    plan = ColorCodeRZZInjectionPlan.from_patch(patch)
    coords = patch.qubit_coords
    corner = coords[plan.corner]
    rel = lambda q: (coords[q][0] - corner[0], coords[q][1] - corner[1])
    assert (rel(plan.partner), rel(plan.centre), rel(plan.far)) == ((1, 1), (2, 1), (3, 0))
    assert len(plan.x_support) == len(plan.z_support) == distance
    assert set(plan.x_support) & set(plan.z_support) == {plan.centre}
    assert set(plan.init_bases) == patch.data_indices
    seed = {plan.corner, plan.partner, plan.centre, plan.far}
    assert all(plan.init_bases[q] == "X" for q in set(plan.x_support) - seed)
    assert all(plan.init_bases[q] == "Z" for q in set(plan.z_support) - seed)
    # one flag below each |+> qubit of the logical X, bottom edge minus the seed qubits
    assert len(plan.flags) == distance - 2
    assert {t for _, t in plan.flags} == set(plan.x_support) - {plan.centre, plan.partner}
    for ancilla, target in plan.flags:
        assert plan.init_bases[target] == "X" and rel(target)[1] == 0
        assert rel(ancilla) == (rel(target)[0], -1)
        assert ancilla not in patch.syndrome_indices_x | patch.syndrome_indices_z


def test_injection_requires_unmirrored_seed():
    with pytest.raises(ValueError, match="mirrored=False"):
        ColorCodeWithFlag(distance=3, mirrored=True)
    patch = QECSystem().add_patch(ColorCode(distance=3, mirrored=True), name="p")
    with pytest.raises(ValueError, match="mirrored=False"):
        ColorCodeRZZInjectionPlan.from_patch(patch, flag=False)


def test_plan_requires_flag_patch():
    system = QECSystem()
    patch = system.add_patch(ColorCode(distance=3), name="p")
    assert ColorCodeRZZInjectionPlan.from_patch(patch, flag=False).flags == ()
    with pytest.raises(ValueError, match="ColorCodeWithFlag"):
        ColorCodeRZZInjectionPlan.from_patch(patch, flag=True)


@pytest.mark.parametrize("distance", [3, 5, 7, 9])
@pytest.mark.parametrize("flag", [True, False])
@pytest.mark.parametrize("injection", ["rzz", "unitary"])
def test_noiseless_circuit(distance, flag, injection):
    c = build(distance, flag=flag, injection=injection)
    detectors, observables = c.compile_detector_sampler(seed=1).sample(300, separate_observables=True)
    assert c.num_detectors > 0 and c.num_observables == 1
    assert not detectors.any() and not observables.any()
    assert c.num_qubits == len(ColorCode(distance=distance).qubit_coords) + (distance - 2) * flag
    c.detector_error_model()


@pytest.mark.parametrize("distance", [3, 5, 7])
def test_each_flag_adds_one_detector(distance):
    assert build(distance, flag=True).num_detectors == build(distance, flag=False).num_detectors + distance - 2


def test_stand_in_is_tagged_once_and_noisy():
    p = 1e-3
    noise = NoiseConfig(p_1q=p, p_2q=p, p_meas=p, p_reset=p)
    c = build(5, noise_params=noise)
    instructions = list(c.flattened())
    gates = [i for i in instructions if i.name == "SQRT_ZZ"]
    assert len(gates) == 1 and gates[0].tag == RZZ_STANDIN_TAG
    i = instructions.index(gates[0])
    assert [op.name for op in instructions[i - 3:i]] == ["CX", "DEPOLARIZE2", "TICK"]
    after = instructions[i + 1]
    assert after.name == "DEPOLARIZE2" and after.targets_copy() == gates[0].targets_copy()


def test_biased_noise_on_rzz_seed_and_inverse():
    experiment = ColorRZZInjectionExperiment(distance=3)
    build_quiet(experiment.build)
    seed = experiment.plan.seed_circuit()
    noise = NoiseConfig(custom_params={"p_2q_x": 0.003, "p_2q_z": 0.001})
    injector = NoiseInjector.from_XZ_biased(noise, sorted(experiment.plan.init_bases))
    for block, gate in [(seed, "SQRT_ZZ"), (seed.inverse(), "SQRT_ZZ_DAG")]:
        ops = list(injector.inject_noise(block))
        i = next(i for i, op in enumerate(ops) if op.name == gate)
        targets = ops[i].targets_copy()
        assert ops[i + 1] == stim.CircuitInstruction("X_ERROR", targets, [0.003])
        assert ops[i + 2] == stim.CircuitInstruction("Z_ERROR", targets, [0.001])


def test_flag_removes_the_distance_3_reset_fault():
    p = 1e-4
    reset = NoiseConfig(p_reset=p)
    assert undetected_logical_coefficient(build(3, flag=False, noise_params=reset), p) == (1, pytest.approx(1.0))
    assert undetected_logical_coefficient(build(3, flag=True, noise_params=reset), p)[0] == 0


@pytest.mark.parametrize("distance", [5, 7])
@pytest.mark.parametrize("flag", [True, False])
def test_only_the_rzz_gate_is_first_order(distance, flag):
    """Every other single fault is detected or harmless, so the logical rate is p_2q / 15 (the ZZ after the R_ZZ)."""
    p = 1e-4
    noise = NoiseConfig(p_1q=p, p_2q=p, p_meas=p, p_reset=p)
    count, coefficient = undetected_logical_coefficient(build(distance, flag=flag, noise_params=noise), p)
    assert count == 1 and coefficient == pytest.approx(1 / 15, rel=1e-3)


def test_injection_post_selection_does_not_leak_into_later_rounds():
    experiment = ColorRZZInjectionExperiment(readout="none")
    build_quiet(experiment.build)
    builder = experiment.builder
    assert any(op.tag == "post-select" for op in builder.circuit.flattened())
    start = len(builder.circuit)
    extraction = ColorCodeBellMultiplexingBlock(experiment.system)
    builder.apply_syndrome_extraction(extraction.circuit, rounds=1)
    detectors = [op for op in builder.circuit[start:] if op.name == "DETECTOR"]
    assert len(detectors) == 6
    assert all(op.tag != "post-select" for op in detectors)


def test_post_selection_modes():
    tagged = lambda c: sum(1 for i in c if i.name == "DETECTOR" and i.tag == "post-select")
    full = tagged(build(5, post_select_mode="full_postselection"))
    flag_only = tagged(build(5, post_select_mode="flag_only"))
    none = tagged(build(5, post_select_mode="full_qec"))
    assert none == 0 and flag_only == 3 and full > flag_only
    with pytest.raises(ValueError):
        ColorRZZInjectionExperiment(post_select_mode="flag_only", flag=False)


def test_unitary_seed_is_a_single_qubit_rotation_and_an_encoder():
    c = build(5, injection="unitary", readout="none", noise_params=NoiseConfig(p_1q=1e-4, p_2q=1e-3))
    ops = list(c.flattened())
    assert not any(op.name == "SQRT_ZZ" for op in ops)
    rotations = [op for op in ops if op.tag == RZ_STANDIN_TAG]
    assert len(rotations) == 1 and rotations[0].name == "S"
    i = ops.index(rotations[0])
    seed = ops[i:i + 8]
    assert [op.name for op in seed] == [
        "S", "DEPOLARIZE1", "TICK", "CX", "DEPOLARIZE2", "TICK", "CX", "DEPOLARIZE2",
    ]
    for index, count in [(0, 1), (3, 2), (6, 4)]:
        assert len(seed[index].targets_copy()) == count
        assert seed[index + 1].targets_copy() == seed[index].targets_copy()
    with pytest.raises(ValueError, match="injection"):
        ColorRZZInjectionExperiment(injection="magic")


def test_unitary_injection_pays_the_physical_state_error():
    """The encoder contributes 8p_2q/15 in addition to the rotation and reset errors.

    IX, XI, YY and ZZ after the first CX are undetected logical faults.
    Each of the two final CX gates contributes XX and YY.
    """
    p = 1e-4
    coefficient = lambda **kw: undetected_logical_coefficient(build(5, injection="unitary", noise_params=NoiseConfig(**kw)), p)
    assert coefficient(p_1q=p) == (1, pytest.approx(2 / 3, rel=1e-3))
    assert coefficient(p_reset=p) == (1, pytest.approx(1.0, rel=1e-3))
    assert coefficient(p_2q=p) == (1, pytest.approx(8 / 15, rel=1e-3))
    assert coefficient(p_meas=p)[0] == 0
    all_noise = NoiseConfig(p_1q=p, p_2q=p, p_meas=p, p_reset=p)
    assert undetected_logical_coefficient(build(5, injection="rzz", noise_params=all_noise), p)[1] == pytest.approx(1 / 15, rel=1e-3)


def test_clifft_text_replaces_the_stand_in():
    c = build(3, readout="none")
    text = to_clifft_text(c, math.pi / 8)
    assert text.count("RZZ(0.125)") == 1 and "SQRT_ZZ" not in text and "DETECTOR" not in text
    text = to_clifft_text(build(3, injection="unitary", readout="none"), math.pi / 8)
    assert text.count("R_Z(0.125)") == 1 and "RZZ" not in text


def gf2_fit(matrix, y):
    """Parity of columns (plus a constant) equal to y over GF(2), as a bit vector over (columns, constant), or None."""
    a = np.concatenate([matrix.astype(np.uint8), np.ones((len(matrix), 1), np.uint8), y.astype(np.uint8)[:, None]], axis=1)
    n, pivots, r = a.shape[1] - 1, [], 0
    for c in range(n):
        p = next((i for i in range(r, len(a)) if a[i, c]), None)
        if p is None:
            continue
        a[[r, p]] = a[[p, r]]
        rows = a[:, c].astype(bool)
        rows[r] = False
        a[rows] ^= a[r]
        pivots.append(c)
        r += 1
    if a[r:, n].any():
        return None
    w = np.zeros(n, np.uint8)
    for row, c in enumerate(pivots):
        w[c] = a[row, n]
    return w


@pytest.mark.parametrize("distance", [3, 5, 7])
@pytest.mark.parametrize("flag", [True, False])
@pytest.mark.parametrize("injection", ["rzz", "unitary"])
def test_injected_state_is_exact(distance, flag, injection):
    """With the real R_ZZ(theta) the logical Bloch vector of every branch is (cos, sin, 0) after the angle-independent Pauli frame.

    The frame is a parity of the records (the superdense circuit leaves it on the data); it is fitted
    from theta = 0 (X is +1) and theta = pi/2 (Y is +1), then checked at other angles.
    """
    clifft = pytest.importorskip("clifft")
    experiment = ColorRZZInjectionExperiment(distance=distance, flag=flag, injection=injection, readout="none")
    circuit = build_quiet(experiment.build)
    plan, n = experiment.plan, circuit.num_qubits
    x, z = stim.PauliString(n), stim.PauliString(n)
    for q in plan.x_support:
        x[q] = "X"
    for q in plan.z_support:
        z[q] = "Z"
    y = 1j * x * z
    paulis = "\n".join("EXP_VAL " + "*".join(f"{'_XYZ'[p[i]]}{i}" for i in range(n) if p[i]) for p in (x, y, z))

    def sample(theta, shots):
        result = clifft.sample(clifft.compile(to_clifft_text(circuit, theta) + "\n" + paulis), shots, seed=7)
        return np.array(result.exp_vals), np.array(result.measurements, dtype=np.uint8)

    e0, m0 = sample(0.0, 400)
    e1, m1 = sample(math.pi / 2, 400)
    assert np.allclose(abs(e0[:, 0]), 1) and np.allclose(abs(e1[:, 1]), 1)
    frame_x = gf2_fit(m0, e0[:, 0] < 0)
    frame_y = gf2_fit(m1, y.sign.real * e1[:, 1] < 0)
    assert frame_x is not None and frame_y is not None
    parity = lambda m, f: (m.astype(int) @ f[:-1] + f[-1]) % 2
    for theta in (math.pi / 8, 0.3, 1.0):
        e, m = sample(theta, 200)
        fx, fy = parity(m, frame_x), parity(m, frame_y)
        bloch = np.stack([e[:, 0] * (1 - 2 * fx), y.sign.real * e[:, 1] * (1 - 2 * fy), e[:, 2] * (1 - 2 * (fx ^ fy))], axis=1)
        assert abs(bloch - np.array([math.cos(theta), math.sin(theta), 0.0])).max() < 1e-9
