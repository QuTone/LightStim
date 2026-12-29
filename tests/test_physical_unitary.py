"""The tracker sees a Clifford proxy. Physical export restores only declared gates."""

import math

import pytest
import stim

from lightstim import Evaluation
from lightstim.analysis.faults import FaultEnumerator, evaluate_fixed_circuit
from lightstim.config.runner import sample_full_postselection
from lightstim.ir.builder import CircuitBuilder
from lightstim.ir.qec_system import QECSystem
from lightstim.ir.tracker import SyndromeTracker
from lightstim.noise.config import NoiseConfig
from lightstim.noise.injector import NoiseInjector
from lightstim.qec_code.color_code import ColorCode, ColorCodeLogicalOpSet
from lightstim.simulation.simulator_backend import ClifftSampler, compile_sampler


pytestmark = pytest.mark.smoke


def _builder():
    system = QECSystem()
    patch = system.add_patch(
        ColorCode(distance=3, lattice_family="666", layout="superdense"), name="data",
    )
    return CircuitBuilder(SyndromeTracker(system.num_qubits, system.num_logicals), system), patch


def test_physical_phase_directions_and_atomic_trace():
    builder, _ = _builder()
    builder.initialize({0: "X", 1: "X"}, builder.system.num_qubits)
    builder.apply_unitary_block("T 0 # forward\nT_DAG 1")
    proxy = builder.to_stim_circuit()
    assert proxy == stim.Circuit("RX 0 1\nTICK\nS[true-T] 0\nS_DAG[true-T] 1")
    trace = builder.atomic_operations
    trace.validate(proxy)
    assert [op.kind for op in trace] == ["initialize", "unitary_block"]
    assert [(g.name, g.tag, g.qubits) for g in trace[1].gates] == [
        ("S", "true-T", (0,)), ("S_DAG", "true-T", (1,)),
    ]
    program = builder.to_clifft_text()
    assert program == "RX 0 1\nTICK\nT 0\nT_DAG 1"
    branch, = evaluate_fixed_circuit(program + "\nEXP_VAL X0 Y0 X1 Y1")
    a = math.sqrt(0.5)
    assert branch.expectations == pytest.approx((a, a, a, -a))
    assert builder.to_clifft_text() == program
    trace.validate(builder.to_stim_circuit())


def test_tagged_phase_never_changes_genuine_cliffords():
    builder, _ = _builder()
    builder.apply_unitary_block("H 0\nT 1\nT 2 3\nS 4\nTICK")
    builder.mark_boundary("stage")
    builder.apply_unitary_block(stim.Circuit("S_DAG 4"), noiseless=True)
    builder.apply_unitary_block("T_DAG 1 2")
    assert builder.to_clifft_text().splitlines() == [
        "H 0", "T 1 2 3", "S 4", "TICK", "S_DAG 4", "TICK", "T_DAG 1 2",
    ]
    assert "TICK[stage]\nS_DAG[noiseless] 4" in str(builder.to_stim_circuit())
    assert [op.kind for op in builder.atomic_operations] == ["unitary_block"] * 3


def test_adding_a_patch_moves_the_phase_with_its_instruction():
    builder, _ = _builder()
    system = builder.system
    system.register_tracker(builder.tracker)
    system.register_builder(builder)
    builder.write_coordinates()
    builder.apply_unitary_block("T 0")
    extra = system.add_patch(
        ColorCode(distance=3, lattice_family="666", layout="superdense"),
        name="extra", offset=(7, 0),
    )
    q = min(extra.data_indices)
    builder.apply_unitary_block(f"T_DAG {q}")
    assert builder.to_clifft_text().splitlines()[-3:] == ["T 0", "TICK", f"T_DAG {q}"]
    assert [op.qubits for op in builder.atomic_operations] == [(0,), (q,)]


def test_diagonal_layer_preserves_steane_z_readout_checks():
    builder, patch = _builder()
    ColorCodeLogicalOpSet().encode(builder, patch, method="cnot", logical_basis="X")
    builder.stabilizer_canonicalization()
    builder.apply_unitary_block("T 0 1\nT_DAG 2")
    builder.apply_data_readout({q: "Z" for q in sorted(patch.data_indices)})
    proxy = builder.to_stim_circuit()
    rows = ((0, 1, 2, 4), (1, 2, 3, 5), (2, 4, 5, 6))
    assert Evaluation(proxy).inspect().detector_records == rows
    assert proxy.count_determined_measurements() == 3
    assert builder.atomic_operations[-1].detector_indices == (0, 1, 2)
    program = builder.to_clifft_text()
    assert program.splitlines()[-4:] == str(proxy).splitlines()[-4:]
    # A diagonal phase changes amplitudes but leaves all Z probabilities intact.
    branches = evaluate_fixed_circuit(program)
    assert len({branch.records for branch in branches}) == 16
    for branch in branches:
        assert branch.probability == pytest.approx(1 / 16)
        assert all(sum(branch.records[q] for q in row) % 2 == 0 for row in rows)


@pytest.mark.parametrize("invalid", [
    "T", "T 999", "T[noiseless] 0", "S[true-T] 1", "RZ 0", "R_Z(0.125) 2",
    "M 1", "DEPOLARIZE1(0.1) 2", "REPEAT 3 {\nX 0\n}", "CX rec[-1] 0",
    "CX sweep[0] 1", "CS_DAG rec[-1] 1", "SPP X0*Z0", "SPP_DAG X0*Z0",
])
def test_invalid_text_does_not_commit_a_prefix_or_tick(invalid):
    builder, _ = _builder()
    builder.apply_unitary_block("H 0")
    with pytest.raises(ValueError):
        builder.apply_unitary_block("T 0\n" + invalid)
    assert builder.to_clifft_text() == "H 0"
    assert len(builder.atomic_operations) == 1


@pytest.mark.parametrize("block", ["T_DAG 0", stim.Circuit("S[ENUM_T] 0")])
def test_noiseless_cannot_erase_the_marker(block):
    builder, _ = _builder()
    with pytest.raises(ValueError, match="noiseless"):
        builder.apply_unitary_block(block, noiseless=True)
    assert len(builder.atomic_operations) == len(builder.circuit) == 0


def test_noiseless_repeated_gate_preserves_physical_state_and_repeat_labels():
    builder, _ = _builder()
    builder.initialize({0: "X"}, builder.system.num_qubits)
    block = stim.Circuit("REPEAT[outer] 3 {\nREPEAT[inner] 3 {\nH 0\n}\n}")
    builder.apply_unitary_block(block, noiseless=True)
    builder.apply_unitary_block("T 0")
    proxy = builder.to_stim_circuit()
    builder.atomic_operations.validate(proxy)
    assert "REPEAT[outer] 3" in str(proxy) and "REPEAT[inner] 3" in str(proxy)
    hadamards = [op for op in proxy.flattened() if op.name == "H"]
    assert sum(len(op.targets_copy()) for op in hadamards) == 9
    assert all(op.tag == "noiseless" for op in hadamards)
    program = builder.to_clifft_text()
    branch, = evaluate_fixed_circuit(program + "\nEXP_VAL Z0")
    assert branch.expectations == pytest.approx((1,))


@pytest.mark.parametrize("repetitions", [1, 3])
def test_noiseless_unitary_suppresses_idle_noise_in_empty_moments(repetitions):
    builder, _ = _builder()
    block = stim.Circuit("H 0\nTICK\nTICK") * repetitions
    builder.apply_unitary_block(block, noiseless=True)
    clean = builder.to_stim_circuit()
    assert clean.num_ticks == 2 * repetitions
    injector = NoiseInjector.from_circuit_level_with_idling(
        NoiseConfig(p_1q=0.01, p_idle=0.125), [0, 1],
    )
    assert injector.inject_noise(clean) == clean


def test_noiseless_extraction_cannot_erase_the_marker():
    builder, _ = _builder()
    with pytest.raises(ValueError, match="noiseless"):
        builder.apply_syndrome_extraction(stim.Circuit("R 7\nS[true-T] 0\nM 7"), noiseless=True)
    assert len(builder.atomic_operations) == len(builder.circuit) == 0


def test_export_rejects_missing_edited_and_unregistered_proxies():
    builder, _ = _builder()
    builder.apply_unitary_block("T 0")
    builder.circuit.pop()
    with pytest.raises(ValueError, match="moved or modified"):
        builder.to_clifft_text()
    builder.circuit.append("S", [1], tag="true-T")
    with pytest.raises(ValueError, match="moved or modified"):
        builder.to_clifft_text()
    builder, _ = _builder()
    builder.apply_unitary_block(stim.Circuit("S[true-T] 1"))
    with pytest.raises(ValueError, match="Unresolved"):
        builder.to_clifft_text()


@pytest.mark.parametrize("gate", ["T", "T_DAG"])
def test_physical_fault_checks_require_the_real_gate(gate):
    builder, _ = _builder()
    builder.apply_unitary_block(f"{gate} 0")
    builder.circuit += stim.Circuit("M(.05) 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
    proxy = builder.to_stim_circuit()
    for value in (proxy, str(proxy)):
        assert FaultEnumerator(value).rotation_standin == "true-T"
    task = Evaluation(proxy, decoder=None)
    for report in (task.fault_distance(max_order=1), task.verify_fault_tolerance(max_order=1)):
        assert report.status == "inconclusive" and "placeholder" in report.detail
    physical = FaultEnumerator(builder.to_clifft_text())
    assert physical.rotation_standin is None and physical.backend == "born"
    assert physical.enumerate(max_order=1).conditional_loss == pytest.approx(.05)


@pytest.mark.parametrize("gate", ["S[true-T]", "S_DAG[TRUE-T]"])
def test_default_execution_cannot_score_a_proxy_as_a_physical_phase(gate):
    # MY is deterministic for the Clifford proxy but random for the intended phase.
    proxy = stim.Circuit(f"RX 0\n{gate} 0\nMY 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
    task = Evaluation(proxy, decoder=None)
    assert task.inspect().num_measurements == 1
    with pytest.raises(ValueError, match="true-T placeholder"):
        task.run(shots=8)
    with pytest.raises(ValueError, match="true-T placeholder"):
        sample_full_postselection(proxy * 2, max_shots=8, max_errors=8, batch_size=4)
    with pytest.raises(ValueError, match="true-T placeholder"):
        with compile_sampler(proxy * 2):
            pytest.fail("Stim must not sample a repeated proxy")
    for source in (proxy, str(proxy)):
        experiment = FaultEnumerator(source)
        with pytest.raises(ValueError, match="true-T placeholder"):
            experiment.evaluate(())
        with pytest.raises(ValueError, match="true-T placeholder"):
            experiment.enumerate(max_order=1)
        with pytest.raises(ValueError, match="true-T placeholder"):
            evaluate_fixed_circuit(source)


def test_ordinary_phase_and_independent_tags_remain_executable():
    proxy = stim.Circuit("RX 0\nTICK[true-T]\nS 0\nMY 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
    assert Evaluation(proxy, decoder=None).run(shots=8).metrics.errors == 0
    assert FaultEnumerator(proxy).enumerate(max_order=1).conditional_loss == 0
    branch, = evaluate_fixed_circuit(proxy)
    assert branch.records == (False,)


@pytest.mark.parametrize("proxy", [
    "S[true-T] 0", "S_DAG[true-T] 0", "SQRT_Z_DAG[true-T] 0",
    "S[RZ_STANDIN] 0", "SQRT_ZZ[RZZ_STANDIN] 0 1",
    "S[ENUM_T] 0", "S[ENUM_T_DAG] 0", "MPP[ENUM_EXP_VAL] Z0",
])
def test_clifft_rejects_a_proxy_before_launching_the_worker(proxy):
    text = f"REPEAT 2 {{\n   {proxy}\n}}"
    with pytest.raises(ValueError, match="placeholder"):
        ClifftSampler(text)
    with pytest.raises(ValueError, match="placeholder"):
        with compile_sampler(stim.Circuit(text), backend="clifft"):
            pytest.fail("The proxy must never reach the worker")
