"""Independent physical checks for atomic operation ownership."""

from copy import deepcopy
from dataclasses import FrozenInstanceError
from hashlib import sha256
import json

import pytest
import stim

from lightstim.ir.builder import CircuitBuilder, DataReadoutStage
from lightstim.ir.qec_system import QECSystem
from lightstim.ir.trace import capture_builders
from lightstim.ir.tracker import SyndromeTracker
from lightstim.protocols.color_clifford import ColorCodeCliffordExperiment, ColorCodeSteaneExperiment
from lightstim.protocols.fold_transversal import build_gate_verification_circuit
from lightstim.protocols.memory import MemoryExperiment
from lightstim.protocols.rotated_logical_s import build_rotated_s_two_way_circuit
from lightstim.qec_code.surface_code.rotated import RotatedSurfaceCode, RotatedSurfaceCodeExtractionBlock
from lightstim.visualize import detslice_data


def memory(rounds=3):
    return MemoryExperiment(qec_patch=RotatedSurfaceCode(distance=3), rounds=rounds)


def test_snapshot_and_repeat_counts():
    exp = memory(10)
    with pytest.raises(ValueError, match="build"):
        _ = exp.atomic_operations
    c = exp.build()
    assert any(isinstance(op, stim.CircuitRepeatBlock) for op in c)
    trace = exp.atomic_operations
    assert len(trace) == 3 and trace.count_by_type()["syndrome_extraction"] == 1
    assert trace.count_by_type(expand_rounds=True)["syndrome_extraction"] == 10
    assert trace[1].gate_counts()["CX"] == 10 * 24
    assert len(trace[1].measurement_indices) == 80
    assert trace.summary()["unassigned_gates"] == 0
    trace.validate(c)
    before = trace.to_dict()
    assert json.loads(json.dumps(before)) == before
    with pytest.raises(FrozenInstanceError):
        trace[0].rounds = 3
    exp.builder.circuit.append("X", [0])
    assert exp.atomic_operations.gates[-1].operation_id is None
    assert trace.to_dict() == before
    with pytest.raises(ValueError, match="does not match"):
        trace.validate(c)


def test_rotated_h_shared_tick_and_detector_provenance():
    with capture_builders() as builders:
        circuit = build_gate_verification_circuit(
            3, ["fold_transversal_hadamard"], "Z", "X",
            code_patch_class=RotatedSurfaceCode,
            extraction_block_class=RotatedSurfaceCodeExtractionBlock, rounds=2)
    builder, = builders
    trace = builder.atomic_operations
    init, first, h, second, readout = trace
    assert trace.at_tick(0) == (init, first)
    assert len(init.gates) == 9
    assert set(init.qubits).isdisjoint(q for g in first.gates if g.tick == 0 for q in g.qubits)
    assert h.logical_operation == "fold_transversal_hadamard"
    assert h.ticks == (16, 17, 18, 19)
    assert h.gate_counts() == {"H": 9, "SWAP": 6}
    assert trace.at_tick(19) == (h, second)
    assert [g.qubits for g in h.gates if g.tick == 19] == [(1, 3), (2, 9)]
    assert [(g.name, g.qubits[0]) for g in second.gates if g.tick == 19] == [
        ("R", q) for q in [0, 4, 5, 6, 10, 11, 12, 16]]
    d = trace.inspect_detector(12)
    assert d.emitted_by == second
    assert d.measurements == (12, 16)
    assert d.source_operations == (first, second)
    assert trace.for_measurement(16) == second
    data = detslice_data(circuit, trace=trace)
    assert data.drawing_circuit == circuit
    snapshot = data.to_dict()
    assert snapshot["num_ticks"] == 35 and len(snapshot["frames"]) == 36
    assert snapshot["frames"][19]["operation_ids"] == [2, 3]
    assert [next(r["basis"] for r in snapshot["frames"][t]["regions"] if r["detector"] == 4)
            for t in (0, 1, 6, 14)] == ["Z", "X", "mixed", "Z"]


def test_steane_separates_three_adjacent_layers():
    exp = ColorCodeSteaneExperiment(3, basis="Y", rounds=2)
    c = exp.build()
    trace = exp.atomic_operations
    trace.validate(c)
    s, cx, mx = [trace.at_tick(t)[0] for t in range(20, 23)]
    assert [op.ticks for op in (s, cx, mx)] == [(20,), (21,), (22,)]
    assert s.gate_counts() == {"S_DAG": 7} and s.qubits == tuple(range(13, 20))
    assert cx.targets == ("zero", "data")
    assert [(g.name, g.qubits) for g in cx.gates] == [("CX", (i, 13+i)) for i in range(7)]
    assert mx.gate_counts() == {"MX": 7} and mx.qubits == tuple(range(7))


def test_identical_timing_different_circuit_rejected(tmp_path):
    h, s = [ColorCodeCliffordExperiment(3, gate, rounds=2) for gate in ("H", "S")]
    ch, cs = h.build(), s.build()
    assert ch.num_ticks == cs.num_ticks == 40
    assert [op.ticks for op in h.atomic_operations] == [op.ticks for op in s.atomic_operations]
    assert h.atomic_operations[2].gate_counts() == {"H": 7}
    assert s.atomic_operations[2].gate_counts() == {"S_DAG": 7}
    for c, trace in ((ch, s.atomic_operations), (cs, h.atomic_operations)):
        with pytest.raises(ValueError, match="does not match"):
            detslice_data(c, trace=trace)
    with pytest.raises(ValueError, match="schedules differ"):
        detslice_data(ch, clean=cs)
    source = tmp_path / "source.stim"
    source.write_bytes(b"# comment\r\n" + str(ch).encode())
    data = detslice_data(source, trace=h.atomic_operations)
    payload = data.to_dict()
    assert payload["source"]["circuit_sha256"] == sha256(source.read_bytes()).hexdigest()
    path = data.write_json(tmp_path / "view.json")
    data.validate(json.loads(path.read_text()))
    payload["operations"][2]["ticks"] = [1]
    with pytest.raises(ValueError, match="snapshot"):
        data.validate(payload)


def test_compact_preserves_both_owners_and_locations():
    with capture_builders() as builders:
        c = build_rotated_s_two_way_circuit(3, rounds=2)
    trace = builders[0].atomic_operations
    before, during = trace.at_tick(15)
    assert during.logical_operation == "fold_transversal_s"
    assert during.kind == "syndrome_extraction"
    raw = detslice_data(c, trace=trace)
    view = detslice_data(c, trace=trace, compact=True)
    assert raw.drawing_circuit == c and view.drawing_circuit != c
    assert c.num_ticks == view.drawing_circuit.num_ticks
    assert c.detecting_regions() == view.drawing_circuit.detecting_regions()
    payload = view.to_dict()
    glyphs = payload["frames"][15]["glyphs"]
    assert [g["qubits"] for g in glyphs] == [[q] for q in [0, 4, 5, 6, 10, 11, 12, 16]]
    for glyph in glyphs:
        assert glyph["name"] == "MR"
        assert glyph["operation_ids"] == [before.id, during.id]
        assert [(trace.gates[i].name, trace.gates[i].qubits) for i in glyph["source_gate_ids"]] == [
            (name, tuple(glyph["qubits"])) for name in ("M", "R")]


def test_staged_readout_uses_qubits_even_when_semantic_order_differs():
    system = QECSystem()
    system.add_patch(RotatedSurfaceCode(distance=3), name="block")
    builder = CircuitBuilder(SyndromeTracker(system.num_qubits, 1), system, if_detector=False)
    q, r, s = sorted(system.data_indices)[:3]
    builder.initialize({q: "Z", r: "X", s: "Z"}, system.num_qubits)
    builder.apply_staged_data_readout(
        {q: "Z", r: "X", s: "Z"}, [DataReadoutStage((s, q)), DataReadoutStage((r,))])
    _, a, b = builder.atomic_operations
    assert a.ticks == b.ticks == (1,)
    assert a.measurement_indices == (1, 2) and b.measurement_indices == (0,)
    assert a.readout_id == b.readout_id == 0


def test_raw_stim_unknown_semantics_and_empty_ticks():
    # Raw Stim fixture tests external input and typed target encoding.
    c = stim.Circuit("R 0 1 2\nTICK\nTICK\nMPP !Z0*Z1 Z2\nCX rec[-1] 1\nTICK")
    data = detslice_data(c).to_dict()
    assert data["operations"] == []
    assert len(data["frames"]) == 3 and data["frames"][1]["glyphs"] == []
    assert all(g["operation_id"] is None for g in data["gates"])
    assert [g["targets"] for g in data["gates"][-3:]] == [["!Z0", "Z1"], ["Z2"], ["rec[-1]", "1"]]


def test_mutation_and_failed_call_do_not_fabricate_ownership():
    exp = memory()
    exp.build()
    b = deepcopy(exp.builder)
    b.apply_syndrome_extraction(stim.Circuit(), rounds=0)
    with pytest.raises(ValueError):
        b.apply_mid_data_readout({})
    assert len(b.atomic_operations) == 3
    i = next(i for i, op in enumerate(b.circuit) if op.name == "CX")
    inst = b.circuit.pop(i)
    b.circuit.insert(i, stim.CircuitInstruction("CZ", inst.targets_copy()))
    with pytest.raises(ValueError, match="Recorded instructions differ"):
        b.atomic_operations.summary()


def test_initial_reset_permutation_uses_targets_and_rejects_substitution():
    system = QECSystem()
    system.add_patch(RotatedSurfaceCode(distance=3), name="block")
    builder = CircuitBuilder(SyndromeTracker(system.num_qubits, 1), system)
    q, r, s = sorted(system.data_indices)[:3]
    builder.initialize({q: "Z"}, system.num_qubits)
    builder.initialize({r: "Z"}, system.num_qubits)
    builder.circuit = stim.Circuit(f"R {r} {q}")
    a, b = builder.atomic_operations
    assert a.qubits == (q,) and b.qubits == (r,)
    assert a.gates[0].id == 1 and b.gates[0].id == 0
    builder.circuit = stim.Circuit(f"R {r} {s}")
    with pytest.raises(ValueError, match="Recorded instructions"):
        builder.atomic_operations.summary()


def test_noncontiguous_layers_and_live_boundary_keep_earlier_snapshot():
    system = QECSystem()
    system.add_patch(RotatedSurfaceCode(distance=3), name="block")
    b = CircuitBuilder(SyndromeTracker(system.num_qubits, 1), system)
    q = min(system.data_indices)
    b.initialize({q: "Z"}, system.num_qubits)
    b.apply_unitary_block(stim.Circuit(f"H {q}\nTICK\nTICK\nH {q}\nTICK"))
    before = b.atomic_operations
    c = b.circuit.copy()
    b.mark_live_boundary()
    before.validate(c)
    after = b.atomic_operations
    after.validate(b.circuit)
    assert after[1].ticks == (1, 3)
    assert after.at_tick(2) == ()
    assert before.circuit_sha256 != after.circuit_sha256


def test_doc_examples_execute(tmp_path, monkeypatch):
    from pathlib import Path
    import re

    monkeypatch.chdir(tmp_path)
    namespace = {}
    source = Path(__file__).resolve().parents[1] / "docs/api/atomic_operations.md"
    for example in re.findall(r"```python\n(.*?)```", source.read_text(), re.S):
        exec(example, namespace)
    assert (tmp_path / "hadamard.html").is_file()
    assert (tmp_path / "hadamard.json").is_file()


def test_compact_respects_stim_trailing_repeat_frame_convention():
    # External Stim input. Flattening the repeat would remove a displayed interval.
    c = stim.Circuit("R 0\nTICK\nM 0\nR 0\nREPEAT 2 {\nH 1\nTICK\n}")
    data = detslice_data(c, compact=True)
    assert data.drawing_circuit == c
    assert len(data.to_dict()["frames"]) == 4
    assert data.to_dict()["source"]["transform"] == "identity"


def test_live_boundary_on_existing_separator():
    system = QECSystem()
    system.add_patch(RotatedSurfaceCode(distance=3), name="block")
    b = CircuitBuilder(SyndromeTracker(system.num_qubits, 1), system, if_detector=False)
    q = min(system.data_indices)
    b.initialize({q: "Z"}, system.num_qubits)
    b.circuit.append("TICK")
    b.apply_data_readout({q: "Z"}, live_boundary=True)
    b.atomic_operations.validate(b.circuit)
    assert b.atomic_operations[-1].ticks == (1,)


def test_failed_staged_measurement_is_never_claimed_by_a_later_operation():
    class FailingTracker(SyndromeTracker):
        def process_data_measurement(self, **kwargs):
            raise RuntimeError("Readout failed")

    system = QECSystem()
    system.add_patch(RotatedSurfaceCode(distance=3), name="block")
    b = CircuitBuilder(FailingTracker(system.num_qubits, 1), system)
    q, r = sorted(system.data_indices)[:2]
    b.initialize({q: "Z"}, system.num_qubits)
    with pytest.raises(RuntimeError, match="Readout failed"):
        b.apply_staged_data_readout({q: "Z"}, [DataReadoutStage((q,))])
    assert b.atomic_operations.for_measurement(0) is None
    b.initialize({r: "Z"}, system.num_qubits)
    assert b.atomic_operations.for_measurement(0) is None
    assert b.atomic_operations[-1].qubits == (r,)


@pytest.mark.parametrize("axis", ["X", "Y", "Z"])
@pytest.mark.parametrize("records", ["", " rec[-2]"])
def test_compact_never_moves_reset_across_observable(axis, records):
    # External Stim input with a wire-sensitive annotation between two batches.
    suffix = "" if axis == "Z" else axis
    reset, measure = "R" + suffix, "M" + suffix
    circuit = stim.Circuit(
        f"{reset} 0 1\nTICK\n{measure} 0 1\n"
        f"OBSERVABLE_INCLUDE(0) {axis}0{records}\n{reset} 0 1\nDETECTOR rec[-1]"
    )
    data = detslice_data(circuit, compact=True)
    drawing = data.drawing_circuit
    assert drawing == stim.Circuit(
        f"{reset} 0 1\nTICK\n{measure} 0\nM{reset} 1\n"
        f"OBSERVABLE_INCLUDE(0) {axis}0{records}\n{reset} 0\nDETECTOR rec[-1]"
    )
    assert drawing.detecting_regions() == circuit.detecting_regions()
    assert drawing.reference_sample().tolist() == circuit.reference_sample().tolist()
    assert len(data.to_dict()["frames"]) == 2
    assert [g["source_gate_ids"] for g in data.to_dict()["frames"][1]["glyphs"]] == [
        [2], [3, 5], [4]
    ]


@pytest.mark.parametrize("initial,terms", [("R", "Z0"), ("RX", "Z0 rec[-1]")])
def test_observable_barrier_keeps_original_slice(initial, terms):
    circuit = stim.Circuit(f"{initial} 0\nTICK\nM 0\nOBSERVABLE_INCLUDE(0) {terms}\nR 0")
    data = detslice_data(circuit, compact=True)
    assert data.drawing_circuit == circuit
    assert data.to_dict()["source"]["transform"] == "identity"
    assert data.drawing_circuit.detecting_regions() == circuit.detecting_regions()
    assert [g["name"] for g in data.to_dict()["frames"][1]["glyphs"]] == ["M", "R"]


@pytest.mark.parametrize("repeat", [False, True])
def test_clean_mpad_flip_must_be_zero(repeat):
    def make(p):
        op = f"MPAD{p} 0\nDETECTOR rec[-1]"
        if repeat:
            op = f"REPEAT 2 {{\n REPEAT 3 {{\n{op}\n}}\n}}"
        return stim.Circuit(op)

    source = make("")
    for probability in ("(1)", "(0.125)"):
        noisy = make(probability)
        with pytest.raises(ValueError, match="noiseless.*MPAD"):
            detslice_data(source, clean=noisy)
        assert detslice_data(noisy).drawing_circuit == source
    assert detslice_data(source, clean=make("(0)")).drawing_circuit == make("(0)")


def _assert_schedule_mismatch(source, other):
    for original, clean in [(source, other), (other, source)]:
        with pytest.raises(ValueError, match="schedules differ"):
            detslice_data(original, clean=clean)
        b = CircuitBuilder(SyndromeTracker(original.num_qubits, 1), QECSystem(), if_detector=False)
        b.circuit = original
        with pytest.raises(ValueError, match="does not match"):
            b.atomic_operations.validate(clean)


@pytest.mark.parametrize("ending", ["TICK\nSHIFT_COORDS(1)", "REPEAT 2 {\nTICK\n}"])
def test_clean_and_trace_reject_different_display_intervals(ending):
    source = stim.Circuit("R 0\nTICK\nM 0\n" + ending)
    other = source.flattened()
    assert len(detslice_data(source).to_dict()["frames"]) == source.num_ticks + 1
    assert len(detslice_data(other).to_dict()["frames"]) == source.num_ticks
    _assert_schedule_mismatch(source, other)


def test_repeated_qubit_coordinates_survive_compaction_and_validation():
    source = stim.Circuit("""
        QUBIT_COORDS(0, 0) 1
        REPEAT 2 {
            QUBIT_COORDS(1, 1) 0
            M 0
            R 0
            DETECTOR(0, 0) rec[-1]
            SHIFT_COORDS(1, 1)
            TICK
        }
        M 1
    """)
    data = detslice_data(source, compact=True)
    coords = source.get_final_qubit_coordinates()
    assert data.drawing_circuit.get_final_qubit_coordinates() == coords
    # Stim 1.15 concatenates coordinates after flattening. Other versions
    # may preserve them, in which case flattening is a valid representation.
    flat = source.flattened()
    if flat.get_final_qubit_coordinates() != coords:
        assert data.drawing_circuit == source
        assert data.to_dict()["source"]["transform"] == "identity"
        _assert_schedule_mismatch(source, flat)


@pytest.mark.parametrize("tagged", ["REPEAT[tag] 2 {\nM 0\n}", "SHIFT_COORDS[tag](1)\nM 0"])
def test_clean_and_trace_preserve_nested_structural_tags(tagged):
    source = stim.Circuit(f"REPEAT 2 {{\n{tagged}\nTICK\n}}\nM 0")
    other = stim.Circuit(str(source).replace("[tag]", "[other]"))
    _assert_schedule_mismatch(source, other)
    _assert_schedule_mismatch(source, source.flattened())
    untagged = source.without_tags()
    for original, clean in [(source, source.copy()), (untagged, untagged.flattened())]:
        b = CircuitBuilder(SyndromeTracker(1, 1), QECSystem(), if_detector=False)
        b.circuit = original
        detslice_data(original, clean=clean, trace=b.atomic_operations)


def test_trace_checks_history_before_expanding_repeats(monkeypatch):
    from lightstim.ir import trace

    def unexpected(*args):
        pytest.fail("invalid or oversized history was expanded")

    monkeypatch.setattr(trace, "_instructions", unexpected)
    b = CircuitBuilder(SyndromeTracker(1, 1), QECSystem(), if_detector=False)
    b.circuit = stim.Circuit("REPEAT 2000001 {\nTICK\n}")
    b.apply_data_readout({0: "Z"})
    with pytest.raises(ValueError, match="budget"):
        b.atomic_operations.summary()
    b.circuit = stim.Circuit("TICK\nTICK\nM 0")
    with pytest.raises(ValueError, match="budget|Recorded instructions|append history"):
        b.atomic_operations.summary()

    # Two individually small enough deltas must be budgeted together.
    part = stim.Circuit("REPEAT 1000001 {\nH 0\n}")
    history = [trace._Delta(part, None), trace._Delta(part, None)]
    with pytest.raises(ValueError, match="budget"):
        trace._Index((), history, stim.Circuit("H 0"))
    with pytest.raises(ValueError, match="Recorded instructions"):
        trace._Index((), history[:1], stim.Circuit("H 0"))
