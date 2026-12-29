"""Keep PQRM hypercube vertex labels separate from circuit indices."""

import pytest
import stim

from lightstim.ir.builder import CircuitBuilder
from lightstim.ir.qec_system import QECSystem
from lightstim.ir.tracker import SyndromeTracker
from lightstim.qec_code.PQRM import PQRMLogicalOpSet, PQRMPatch


def _builder(system):
    return CircuitBuilder(SyndromeTracker(system.num_qubits, system.num_logicals), system)


def _pauli(row):
    return stim.PauliString("*".join(f"{p}{q}" for q, p in row["pauli"].items()))


@pytest.mark.parametrize("m", [4, 5, 6])
@pytest.mark.parametrize("basis", ["X", "Y", "Z"])
def test_hypercube_uses_original_vertices_for_each_patch_view(m, basis):
    template = PQRMPatch(rx=1, rz=m - 2, m=m)
    system = QECSystem()
    ops = PQRMLogicalOpSet()

    for i, name in enumerate(("first", "second")):
        view = system.add_patch(template, name=name, offset=(100 * i, 0))

        def encode(patch, patch_name=None):
            builder = _builder(system)
            ops.hypercube_encode(builder, patch, basis, patch_name=patch_name)
            return builder.to_stim_circuit()

        circuit = encode(template, name)
        assert encode(view) == encode(view, name) == circuit
        assert encode(system.patches[name][0]) == circuit
        if i == 0:
            assert encode(template) == circuit
        # Each of the m layers drops just the edge incident on vertex 0.
        cx_count = sum(len(op.targets_copy()) // 2 for op in circuit if op.name == "CX")
        assert cx_count == m * (2 ** (m - 1) - 1)
        assert {t.value for op in circuit for t in op.targets_copy()} == view.data_indices
        sim = stim.TableauSimulator()
        sim.do_circuit(circuit)
        assert all(sim.peek_observable_expectation(_pauli(row)) == 1 for row in view.stabilizers)
        logical = {row["type"]: _pauli(row) for row in view.logical_ops}
        logical["Y"] = 1j * logical["X"] * logical["Z"]
        assert sim.peek_observable_expectation(logical[basis]) == 1


def test_mismatched_and_ambiguous_targets_fail_before_encoding():
    system = QECSystem()
    template = PQRMPatch(rx=1, rz=2, m=4)
    first = system.add_patch(template, name="first")
    system.add_patch(template, name="second", offset=(100, 0))
    builder = _builder(system)
    ops = PQRMLogicalOpSet()
    for patch, name in [(template, None), (template, "missing"), (first, "second")]:
        with pytest.raises(ValueError, match="patch_name"):
            ops.hypercube_encode(builder, patch, "Y", patch_name=name)
        with pytest.raises(ValueError, match="patch_name"):
            ops.transversal_s_dag(builder, patch, patch_name=name)
        assert len(builder.circuit) == 0


def test_global_view_rejected_as_template_for_a_second_block():
    system = QECSystem()
    template = PQRMPatch(rx=1, rz=2, m=4)
    first = system.add_patch(template, name="first")
    second = system.add_patch(first, name="second", offset=(20, 0))
    builder = _builder(system)
    ops = PQRMLogicalOpSet()
    for patch in (second, system.patches["second"][0]):
        with pytest.raises(ValueError, match="local PQRM template"):
            ops.hypercube_encode(builder, patch, "X")
        with pytest.raises(ValueError, match="local PQRM template"):
            ops.transversal_s(builder, patch)
    assert len(builder.circuit) == 0


def test_a_stale_view_cannot_initialize_reassigned_sites():
    system = QECSystem()
    template = PQRMPatch(rx=1, rz=2, m=4)
    old = system.add_patch(template, name="old")
    new = system.add_patch(template, name="new")
    assert old.data_indices == new.data_indices
    builder = _builder(system)
    with pytest.raises(ValueError, match="registered patch"):
        PQRMLogicalOpSet().hypercube_encode(builder, old, "X")
    assert len(builder.circuit) == 0
