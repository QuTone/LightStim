"""Signed logical action and end-to-end checks for the toric CZ."""

import numpy as np
import pytest
import stim

from lightstim.ir.builder import CircuitBuilder
from lightstim.ir.logical_executor import LogicalExecutor
from lightstim.ir.qec_system import QECSystem
from lightstim.ir.tracker import SyndromeTracker
from lightstim.noise.config import NoiseConfig
from lightstim.protocols import ToricInBlockCZExperiment
from lightstim.qec_code.surface_code.toric import (
    ToricCode,
    ToricCodeLogicalOpSet,
)
from lightstim.utils.linear_algebra import row_echelon


def _setup(size):
    system = QECSystem()
    system.add_patch(ToricCode(distance=3), name="other")
    patch = system.add_patch(
        ToricCode(distance=size, shift=(3, -2)), name="target", offset=(10, 5)
    )
    tracker = SyndromeTracker(system.num_qubits, system.num_logicals)
    builder = CircuitBuilder(tracker, system)
    executor = LogicalExecutor(builder)
    executor.register_op_set(ToricCode, ToricCodeLogicalOpSet())
    builder.write_coordinates()
    builder.initialize({q: "X" for q in system.data_indices}, system.num_qubits)
    return patch, builder, executor


@pytest.mark.smoke
@pytest.mark.parametrize("size", [3, 4, 5, 6, 7, 8])
def test_signed_cz_on_shifted_second_patch(size):
    patch, builder, executor = _setup(size)
    start = len(builder.circuit)
    executor.apply_logical_operation("in_block_cz", [patch], noiseless=True)
    gate = builder.circuit[start:]
    ops = [op for op in gate if op.name != "TICK"]
    assert [op.name for op in ops] == ["CZ", "S", "S_DAG"]
    assert all(op.tag == "noiseless" for op in ops)
    cz, s, s_dag = [[t.value for t in op.targets_copy()] for op in ops]
    assert len(cz) == 2 * size**2 and set(cz) == patch.data_indices
    assert len(s) == len(s_dag) == size
    assert len(set(s + s_dag)) == 2 * size
    assert set(s + s_dag) <= patch.data_indices

    def pauli(record):
        p = stim.PauliString(builder.system.num_qubits)
        for q, axis in record["pauli"].items():
            p[q] = axis
        return p

    # The physical representatives can change by positive Z checks. Check
    # signs as well as GF(2) supports, including the two dependent checks.
    checks = list(map(pauli, patch.stabilizers))
    z_rows = [pauli(r).to_numpy()[1] for r in patch.stabilizers if r["type"] == "Z"]
    z0, x0, z1, x1 = map(pauli, patch.logical_ops)
    images = [(s, s) for s in checks] + [
        (z0, z0), (z1, z1), (x0, x0 * z1), (x1, z0 * x1)
    ]
    for source, target in images:
        residual = source.after(gate) * target
        x, z = residual.to_numpy()
        assert residual.sign == 1 and not x.any()
        z_rows.append(z)
    assert row_echelon(np.array(z_rows))[1] == size**2 - 1


@pytest.mark.smoke
@pytest.mark.parametrize("size,schedule,rounds", [(3, "4tick", 1), (4, "6tick", 3), (5, "6tick", 2)])
@pytest.mark.parametrize("basis", ["XZ", "ZX"])
def test_single_cz_graph_state_readout(size, schedule, rounds, basis):
    """Prepare ++ and check X_i Z_(1-i) with each checkerboard readout."""
    experiment = ToricInBlockCZExperiment(
        distance=size, basis=basis, scheduling=schedule, rounds=rounds,
    )
    c = experiment.build()
    patch = experiment.patch
    assert c.num_qubits == 4 * size**2
    assert c.num_measurements == 2 * size**2 * (2 * rounds + 1)
    assert sum(op.name == "CZ" for op in c.flattened()) == 1
    assert c.num_observables == 1
    assert not c.compile_detector_sampler(seed=3).sample(128, append_observables=True).any()

    # Probe the generated linear map with unit changes to raw record bits.
    # Periodic checks are redundant, so count independent parities by rank.
    rows = c.compile_m2d_converter(skip_reference_sample=True).convert(
        measurements=np.eye(c.num_measurements, dtype=bool), append_observables=True
    ).astype(np.uint8)
    assert not ((c.reference_sample() @ rows) % 2).any()
    rank = c.count_determined_measurements()
    assert row_echelon(rows.T)[1] == rank
    assert row_echelon(rows[:, :-1].T)[1] == rank - 1

    # A logical Pauli fault before readout leaves all detectors quiet.
    # Its effect on the observable must match its commutator with X_i Z_j.
    last, readout = {}, []
    for op in c.flattened():
        if op.name in ("M", "MX"):
            for t in op.targets_copy():
                last[t.value] = len(readout)
                readout.append("X" if op.name == "MX" else "Z")
    i = basis.index("X")
    for j, logical in enumerate(patch.logical_ops):  # Z0, X0, Z1, X1
        changed = [last[q] for q, axis in logical["pauli"].items() if axis != readout[last[q]]]
        flips = rows[changed].sum(axis=0) % 2
        assert not flips[:-1].any()
        assert flips[-1] == (j in (2 * i, 2 * (1 - i) + 1))


@pytest.mark.smoke
def test_toric_cz_noise_follows_each_physical_gate():
    c = ToricInBlockCZExperiment(
        noise_params=NoiseConfig(p_1q=1e-4, p_2q=1e-3),
    ).build().flattened()
    start = next(i for i, op in enumerate(c) if op.name == "CZ")
    block = c[start:start + 7]
    assert block[2].name == "TICK"
    for i, gate, channel, p in (
        (0, "CZ", "DEPOLARIZE2", 1e-3),
        (3, "S", "DEPOLARIZE1", 1e-4),
        (5, "S_DAG", "DEPOLARIZE1", 1e-4),
    ):
        assert block[i].name == gate
        assert block[i + 1] == stim.CircuitInstruction(channel, block[i].targets_copy(), [p])


@pytest.mark.smoke
@pytest.mark.parametrize("basis", ["XZ", "ZX"])
def test_default_schedule_excludes_undetected_two_fault_logicals_at_d3(basis):
    c = ToricInBlockCZExperiment(
        basis=basis,
        noise_params=NoiseConfig(p_1q=1e-4, p_2q=1e-3, p_meas=1e-3, p_reset=1e-3, p_idle=1e-4),
    ).build()
    # If two mechanisms yield the same detector pattern but opposite
    # logical values, their combination is an undetected logical flip.
    seen = {(): False}
    dem = c.detector_error_model().flattened()
    assert dem.num_observables == 1 and dem.num_errors > 0
    for error in dem:
        if error.type != "error":
            continue
        targets = error.targets_copy()
        detectors = tuple(sorted(t.val for t in targets if t.is_relative_detector_id()))
        flip = any(t.is_logical_observable_id() for t in targets)
        assert seen.setdefault(detectors, flip) == flip


@pytest.mark.smoke
@pytest.mark.parametrize("params", [{"distance": 2}, {"l_z": 3, "l_x": 4}])
def test_in_block_cz_rejects_unsupported_geometry(params):
    _, builder, executor = _setup(3)
    with pytest.raises(ValueError, match="square torus"):
        executor.apply_logical_operation("in_block_cz", [ToricCode(**params)])


@pytest.mark.smoke
def test_in_block_cz_requires_registered_patch():
    _, _, executor = _setup(3)
    with pytest.raises(ValueError, match="add_patch"):
        executor.apply_logical_operation("in_block_cz", [ToricCode(distance=3)])


@pytest.mark.smoke
@pytest.mark.parametrize("tiled", [False, True])
def test_in_block_cz_on_reused_sites(tiled):
    system = QECSystem()
    original = system.add_patch(ToricCode(distance=6), name="original", is_active=False)
    if tiled:
        # The same checkerboard can belong to two independent 6 x 3 tori.
        for i in range(2):
            system.add_patch(ToricCode(l_z=6, l_x=3), name=f"tile{i}", offset=(0, 6 * i))
    else:
        target = system.add_patch(ToricCode(distance=6), name="target")
    builder = CircuitBuilder(SyndromeTracker(system.num_qubits, system.num_logicals), system)
    builder.write_coordinates()
    builder.initialize({q: "X" for q in system.data_indices}, system.num_qubits)
    executor = LogicalExecutor(builder)
    executor.register_op_set(ToricCode, ToricCodeLogicalOpSet())
    before = builder.circuit.copy()
    if tiled:
        with pytest.raises(ValueError, match="add_patch"):
            executor.apply_logical_operation("in_block_cz", [original])
        assert builder.circuit == before
    else:
        executor.apply_logical_operation("in_block_cz", [target])
        cz, = [op for op in builder.circuit[len(before):] if op.name == "CZ"]
        assert {t.value for t in cz.targets_copy()} == target.data_indices


@pytest.mark.smoke
def test_in_block_cz_rejects_changed_registration_map():
    patch, builder, executor = _setup(3)
    mapping = patch._local_to_global_map
    mapping[0], mapping[2] = mapping[2], mapping[0]
    before = builder.circuit.copy()
    with pytest.raises(ValueError, match="add_patch"):
        executor.apply_logical_operation("in_block_cz", [patch])
    assert builder.circuit == before


@pytest.mark.smoke
@pytest.mark.parametrize("kwargs", [
    {"distance": 2}, {"rounds": 0}, {"basis": "XX"}, {"scheduling": "unknown"},
])
def test_invalid_experiment_parameters(kwargs):
    with pytest.raises(ValueError):
        ToricInBlockCZExperiment(**kwargs)
