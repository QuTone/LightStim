"""Signed isometries and tracker integration for triangular color-code encoders."""

import pytest
import stim

from lightstim.ir.builder import CircuitBuilder
from lightstim.ir.qec_patch import QECPatch
from lightstim.ir.qec_system import QECSystem
from lightstim.ir.tracker import SyndromeTracker
from lightstim.qec_code.color_code import (
    ColorCode,
    ColorCodeBellMultiplexingBlock,
    ColorCodeLogicalOpSet,
    ColorCodeTimeMultiplexingBlock,
)

pytestmark = pytest.mark.smoke

# Input in patch-local data order, entangling gate, count per parallel layer.
ENCODERS = {
    7: (6, "CZ", [3, 3, 3]),
    17: (14, "CZ", [4, 4, 5, 5, 6]),
    19: (14, "CX", [7, 4, 5, 6, 7]),
    31: (20, "CX", [9, 7, 11, 12, 9]),
}
PATCHES = [
    ("666", layout, d) for layout in ("superdense", "triangular") for d in (3, 5)
] + [("488", "triangular", d) for d in (3, 5, 7)]


class _Reference(QECPatch):
    def _process_params(self):
        pass

    def build(self):
        self.add_qubit(0, 0, "data")
        for basis in "XZ":
            self.create_stim_logical({(0, 0): basis}, basis)
        self.num_logicals = 1


def _setup(family, layout, distance, *, reference=False):
    system = QECSystem()
    if reference:
        system.add_patch(_Reference(), name="reference")
    patch = system.add_patch(
        ColorCode(distance=distance, lattice_family=family, layout=layout),
        name="color", offset=(100, 20),
    )
    return CircuitBuilder(SyndromeTracker(system.num_qubits, system.num_logicals), system), patch


def _pauli(n, factors):
    p = stim.PauliString(n)
    for q, axis in factors.items():
        p[q] = axis
    return p


def _logicals(n, patch):
    ops = {op["type"]: _pauli(n, op["pauli"]) for op in patch.logical_ops}
    ops["Y"] = 1j * ops["X"] * ops["Z"]
    return ops


@pytest.mark.parametrize("spec", PATCHES)
def test_encoder_preserves_signed_input_and_reference(spec):
    builder, patch = _setup(*spec, reference=True)
    ops = ColorCodeLogicalOpSet()
    n = builder.system.num_qubits
    index, gate, expected = ENCODERS[len(patch.data_indices)]
    q = ops.encoder_input(patch)
    assert q == sorted(patch.data_indices)[index]
    builder.initialize({0: "X", q: "Z"}, n=n)
    builder.apply_unitary_block(stim.Circuit(f"CX 0 {q}"))
    start = len(builder.circuit)
    assert ops.encode(builder, patch) == q
    encoder = builder.circuit[start:]

    # Check the channel alone, including the sign of the logical Y representative.
    for s in patch.stabilizers:
        assert encoder.has_flow(stim.Flow(output=_pauli(n, s["pauli"])))
    sim = stim.TableauSimulator()
    sim.do(builder.circuit)
    for axis, logical in _logicals(n, patch).items():
        assert encoder.has_flow(stim.Flow(input=_pauli(n, {q: axis}), output=logical))
        pair = _pauli(n, {0: axis}) * logical
        assert sim.peek_observable_expectation(pair) == (-1 if axis == "Y" else 1)

    reset, busy, layers = set(), set(), [0]
    for inst in encoder:
        if inst.name == "TICK":
            busy.clear()
            layers.append(0)
            continue
        targets = [t.value for t in inst.targets_copy()]
        assert set(targets) <= patch.data_indices
        assert len(set(targets)) == len(targets) and busy.isdisjoint(targets)
        busy.update(targets)
        if inst.name in ("R", "RX", "RY"):
            assert reset.isdisjoint(targets)
            reset.update(targets)
        else:
            info = stim.gate_data(inst.name)
            assert info.is_unitary
            if info.is_two_qubit_gate:
                assert inst.name == gate
                layers[-1] += len(targets) // 2
    assert reset == patch.data_indices - {q}
    assert [count for count in layers if count] == expected
    builder.stabilizer_canonicalization()
    assert builder.tracker.logicals.count == 2


@pytest.mark.parametrize("spec", PATCHES)
def test_reused_data_site_preserves_local_wire_order(spec):
    family, layout, distance = spec
    code = ColorCode(distance=distance, lattice_family=family, layout=layout)
    index, _, _ = ENCODERS[len(code.data_indices)]
    # Reuse a dormant site at the input. Its global ID sorts before every
    # other data qubit, even though it is not first in the encoder.
    system = QECSystem()
    system.add_patch(_Reference(), name="previous", offset=code.qubit_coords[index], is_active=False)
    patch = system.add_patch(code, name="color")
    builder = CircuitBuilder(SyndromeTracker(system.num_qubits, system.num_logicals), system)
    ops = ColorCodeLogicalOpSet()
    assert ops.encoder_input(patch) == 0
    assert ops.encode(builder, patch, logical_basis="X") == 0
    for s in patch.stabilizers:
        assert builder.circuit.has_flow(stim.Flow(output=_pauli(system.num_qubits, s["pauli"])))


@pytest.mark.parametrize("spec", PATCHES)
@pytest.mark.parametrize("basis", "XYZ")
def test_encoded_eigenstates_and_tracker(spec, basis):
    builder, patch = _setup(*spec)
    ops = ColorCodeLogicalOpSet()
    q = ops.encode(builder, patch, logical_basis=basis, noiseless=True)
    assert q == ops.encoder_input(patch)
    assert builder.system.active_qubit_indices == patch.data_indices
    assert all(g.tag == "noiseless" for g in builder.circuit if g.name != "TICK")
    logical = _logicals(builder.system.num_qubits, patch)[basis]
    assert builder.circuit.has_flow(stim.Flow(output=logical))
    builder.stabilizer_canonicalization()
    assert builder.tracker.logicals.count == 1
    assert builder.tracker.stabilizers.records == [[] for _ in patch.stabilizers]
    if patch.lattice_family == "666":
        block = (ColorCodeBellMultiplexingBlock if patch.layout == "superdense"
                 else ColorCodeTimeMultiplexingBlock)(builder.system)
        builder.apply_syndrome_extraction(block.circuit, measurement_blocks=block.measurement_blocks)
        assert builder.circuit.num_detectors == len(patch.stabilizers)
    builder.apply_data_readout({j: basis for j in patch.data_indices})
    circuit = builder.circuit
    circuit.detector_error_model()
    assert circuit.num_observables == 1
    assert circuit.count_determined_measurements() == circuit.num_detectors + 1


@pytest.mark.parametrize("spec", [
    ("666", "raw", 3), ("666", "rectangle", 3), ("488", "rectangle", 5),
    ("666", "superdense", 7), ("666", "triangular", 7), ("488", "triangular", 9),
])
def test_unsupported_encoders_fail_before_initialization(spec):
    builder, patch = _setup(*spec)
    with pytest.raises(ValueError):
        ColorCodeLogicalOpSet().encode(builder, patch, logical_basis="Z")
    assert not builder.system.active_qubit_indices and not len(builder.circuit)


def test_invalid_input_does_not_overwrite_live_data():
    builder, patch = _setup("666", "superdense", 3)
    ops = ColorCodeLogicalOpSet()
    for basis in (None, "Q", "x", ""):
        with pytest.raises(ValueError):
            ops.encode(builder, patch, logical_basis=basis)
    with pytest.raises(ValueError):
        ops.encode(builder, ColorCode(distance=3), logical_basis="X")
    assert not builder.system.active_qubit_indices and not len(builder.circuit)
    q = ops.encoder_input(patch)
    builder.initialize({q: "Y"}, n=builder.system.num_qubits)
    before = builder.circuit.copy()
    with pytest.raises(ValueError):
        ops.encode(builder, patch, logical_basis="Z")
    assert builder.circuit == before
    ops.encode(builder, patch)
    before = builder.circuit.copy()
    with pytest.raises(ValueError):
        ops.encode(builder, patch)
    assert builder.circuit == before
