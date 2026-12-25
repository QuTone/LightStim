"""Ownership and append costs at Stim's instruction fusion boundary."""

from copy import deepcopy

import pytest
import stim

from lightstim.ir.builder import CircuitBuilder
from lightstim.ir.qec_system import QECSystem
from lightstim.ir.tracker import SyndromeTracker
from lightstim.qec_code.surface_code.rotated import RotatedSurfaceCode


def make_builder(distance=3):
    system = QECSystem()
    system.add_patch(RotatedSurfaceCode(distance=distance))
    return CircuitBuilder(SyndromeTracker(system.num_qubits, 1), system, if_detector=False)


@pytest.mark.parametrize("expose", [False, True])
def test_appending_blocks_after_unitary_does_not_recount_history(monkeypatch, expose):
    b = make_builder()
    b.initialize({1: "Z"}, b.system.num_qubits)
    b.apply_unitary_block(stim.Circuit("H 1"))
    assert not b._journal.exposed
    if expose:
        alias = b.circuit
    block = stim.Circuit("TICK\nR 0\nM 0")
    count = stim.Circuit.num_measurements

    def checked_count(circuit):
        if circuit is b._circuit and len(circuit) > 1:
            pytest.fail("recounted measurements across the full construction buffer")
        return count.__get__(circuit)

    with monkeypatch.context() as probe:
        probe.setattr(stim.Circuit, "num_measurements", property(checked_count))
        for _ in range(32):
            b.apply_syndrome_extraction(block)

    if expose:
        assert alias is b.circuit
    assert b._journal.exposed is expose
    measured = [g for g in b.atomic_operations.gates if g.measurement_index is not None]
    assert [(g.operation_id, g.measurement_index) for g in measured] == [
        (i + 2, i) for i in range(32)
    ]


@pytest.mark.parametrize("owned, extra", [("M 0", "M 3"), ("MPP X0*X2", "MPP Z3")])
def test_saved_export_can_extend_a_measurement_after_a_prefix(owned, extra):
    b = make_builder()
    b.initialize({1: "Z"}, b.system.num_qubits)
    alias = b.to_stim_circuit()
    block = stim.Circuit(f"TICK\nR 0\n{owned}")
    b.apply_syndrome_extraction(block)
    size = len(alias)
    alias += stim.Circuit(extra)
    assert len(alias) == size
    b.apply_syndrome_extraction(block)
    measured = [g for g in b.atomic_operations.gates if g.measurement_index is not None]
    assert [(g.operation_id, g.measurement_index) for g in measured] == [
        (1, 0), (None, 1), (2, 2)
    ]
    assert measured[1].qubits == (3,)


@pytest.mark.parametrize("expose", [False, True])
def test_many_extractions_keep_one_instruction_and_distinct_owners(monkeypatch, expose):
    b = make_builder(15)
    qubits = sorted(b.system.syndrome_indices)
    if expose:
        buffer = b.circuit
    # Deterministic cost check: attribute the appended chunks without asking
    # for a suffix of the already fused, ever-growing measurement batch.
    def unexpected_scan(circuit):
        pytest.fail("unexpected scan of the build buffer during an append")

    with monkeypatch.context() as probe:
        probe.setattr(b._journal, "pending", unexpected_scan)
        for q in qubits:
            chunk = stim.Circuit()
            chunk.append("M", q)
            b.apply_syndrome_extraction(chunk)
            chunk.clear()  # The builder owns its own copy.

    if expose:
        assert b.circuit is buffer
    assert type(b.to_stim_circuit()) is stim.Circuit
    assert len(b.circuit) == 1
    assert [t.value for t in b.circuit[0].targets_copy()] == qubits
    trace = b.atomic_operations
    assert [(g.qubits, g.operation_id, g.measurement_index) for g in trace.gates] == [
        ((q,), i, i) for i, q in enumerate(qubits)
    ]


def test_reset_batches_do_not_scan_previous_targets(monkeypatch):
    b = make_builder()
    qubits = sorted(b.system.data_indices)
    with monkeypatch.context() as probe:
        probe.setattr(b._journal, "pending", lambda _: pytest.fail("unexpected reset batch scan"))
        for q in qubits:
            b.initialize({q: "Z"}, b.system.num_qubits)
    assert len(b.circuit) == 1
    assert [op.qubits for op in b.atomic_operations] == [(q,) for q in qubits]


@pytest.mark.parametrize("reset", [False, True])
def test_empty_tail_and_saved_alias_keep_unowned_writes(reset):
    b = make_builder()
    name = "R" if reset else "M"
    qubits = sorted(b.system.data_indices if reset else b.system.syndrome_indices)
    q, r, s, t = qubits[:4]
    alias = stim.Circuit(name)
    b.circuit = alias

    def append(site):
        if reset:
            b.initialize({site: "Z"}, b.system.num_qubits)
        else:
            b.apply_syndrome_extraction(stim.Circuit(f"M {site}"))

    append(q)
    before = b.atomic_operations
    alias.append(name, r)
    append(s)
    alias.append(name, t)
    assert b.circuit is alias and len(alias) == 1
    assert [g.qubits for g in before.gates] == [(q,)]
    assert [(g.qubits[0], g.operation_id) for g in b.atomic_operations.gates] == [
        (q, 0), (r, None), (s, 1), (t, None)
    ]


def test_copied_buffer_and_repeat_have_independent_histories():
    b = make_builder()
    q, r, s = sorted(b.system.syndrome_indices)[:3]
    b.apply_syndrome_extraction(stim.Circuit(f"M {q}"))
    other = deepcopy(b)
    other.apply_syndrome_extraction(stim.Circuit(f"M {r}"), rounds=4)
    b.apply_syndrome_extraction(stim.Circuit(f"M {s}"))
    assert [g.qubits[0] for g in b.atomic_operations.gates] == [q, s]
    assert [g.qubits[0] for g in other.atomic_operations.gates] == [q, r, r, r, r]
    assert other.atomic_operations[1].ticks == (0, 1, 2, 3)
    assert isinstance(other.circuit[-1], stim.CircuitRepeatBlock)


def test_failed_initialization_can_leave_a_fused_unowned_target(monkeypatch):
    b = make_builder()
    q, r, s = sorted(b.system.data_indices)[:3]
    b.initialize({q: "Z"}, b.system.num_qubits)

    def reject(*args, **kwargs):
        raise RuntimeError("rejected")

    with monkeypatch.context() as patch:
        patch.setattr(b.tracker, "process_initialization", reject)
        with pytest.raises(RuntimeError, match="rejected"):
            b.initialize({r: "Z"}, b.system.num_qubits)
    b.initialize({s: "Z"}, b.system.num_qubits)
    assert len(b.circuit) == 1
    assert [(g.qubits[0], g.operation_id) for g in b.atomic_operations.gates] == [
        (q, 0), (r, None), (s, 1)
    ]
