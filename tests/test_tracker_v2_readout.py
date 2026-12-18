"""Readout completeness, explicit stage records, and postselection transport."""
import numpy as np
import pytest
import stim

from lightstim.ir.tracker import SyndromeTracker
from tests.tracker_test_utils import (
    _annotations, _basis, _bits, _full_record_parities,
)


def _rows(*paulis, n):
    return np.asarray([np.concatenate(stim.PauliString(pauli).to_numpy())
                       for pauli in paulis], dtype=np.uint8).reshape(len(paulis), 2*n)


def _tracker(n, *, stabilizers=(), logicals=(), dressed=(), selected=(),
             stab_records=None, logical_records=None):
    tracker = SyndromeTracker(n, logical_tracking="slabs")
    tracker.stabilizers.add_stabilizers(_rows(*stabilizers, n=n), stab_records)
    tracker.logicals.add_stabilizers(_rows(*logicals, n=n), logical_records)
    tracker._dressed_stabilizer_rows = set(dressed)
    tracker.post_select_row_indices = set(selected)
    tracker._v2_rebuild_absorbed()
    tracker._v2_sync_budget()
    return tracker


def _read(tracker, circuit, qubits, *, active=(), absolute=None):
    n = tracker.num_qubits
    if absolute is None:
        circuit.append("M", qubits)
    paulis = []
    for qubit in qubits:
        letters = ["I"] * n
        letters[qubit] = "Z"
        paulis.append("".join(letters))
    tracker.process_data_measurement(
        circuit, _rows(*paulis, n=n), {q: (q, 0) for q in range(n)},
        active_stabilizers=_rows(*active, n=n),
        measurement_record_indices=absolute)


def _assert_complete(tracker, circuit):
    physical, detectors, observables = _annotations(circuit)
    emitted = detectors + observables
    assert len(_basis(emitted)) == len(_basis(_full_record_parities(physical)))
    assert physical.has_all_flows([
        stim.Flow(measurements=list(_bits(row))) for row in emitted
    ], unsigned=False)
    n = tracker.num_qubits
    for tableau in (tracker.stabilizers, tracker.logicals, tracker.absorbed_ops):
        for row, records in zip(tableau.matrix, tableau.records):
            if any(record < 0 for record in records):
                continue
            pauli = stim.PauliString.from_numpy(xs=row[:n].astype(bool),
                                               zs=row[n:].astype(bool))
            assert physical.has_flow(stim.Flow(output=pauli, measurements=records),
                                     unsigned=False)
    circuit.detector_error_model()


@pytest.mark.parametrize("order", [("ZZ", "IZ"), ("IZ", "ZZ")])
def test_v2_readout_closes_product_of_live_logicals(order):
    tracker = _tracker(2, logicals=order)
    circuit = stim.Circuit("R 0 1")
    _read(tracker, circuit, [0])
    assert circuit.num_observables == 1
    assert tracker.expected_num_logicals == 1
    _assert_complete(tracker, circuit)
    _read(tracker, circuit, [1])
    assert circuit.num_observables == 2
    assert tracker.expected_num_logicals == 0
    _assert_complete(tracker, circuit)


def test_v2_readout_noncontiguous_absolute_records_share_one_physical_layer():
    tracker = _tracker(3, logicals=("ZII", "IZI", "IIZ"))
    circuit = stim.Circuit("R 0 1 2\nM 0 1 2")
    tracker.total_measurements = 3
    _read(tracker, circuit, [0, 2], absolute=[0, 2])
    assert tracker.total_measurements == 3
    assert tracker.expected_num_logicals == 1
    _read(tracker, circuit, [1], absolute=[1])
    assert tracker.total_measurements == 3
    assert tracker.expected_num_logicals == 0
    _, _, observables = _annotations(circuit)
    assert sorted(observables) == [1, 2, 4]
    _assert_complete(tracker, circuit)


def test_v2_readout_transports_selected_constraint_across_partial_stages():
    tracker = _tracker(3, stabilizers=("ZIZ",), logicals=("ZII", "IZI"),
                       dressed=(0,), selected=(0,))
    circuit = stim.Circuit("R 0 1 2")
    _read(tracker, circuit, [0], active=("IIZ",))
    assert tracker.post_select_row_indices
    selected = sorted(tracker.post_select_row_indices)
    assert any(np.array_equal(tracker.stabilizers.matrix[index], _rows("IIZ", n=3)[0])
               and tracker.stabilizers.records[index] == [0] for index in selected)
    _read(tracker, circuit, [2])
    selected_detectors = [instruction for instruction in circuit
                          if instruction.name == "DETECTOR" and instruction.tag == "post-select"]
    assert len(selected_detectors) == 1
    assert [target.value for target in selected_detectors[0].targets_copy()] == [-2, -1]
    assert not tracker.post_select_row_indices
    _read(tracker, circuit, [1])
    _assert_complete(tracker, circuit)
    faulty = stim.Circuit("R 0 1 2\nX_ERROR(1) 2") + circuit[1:]
    detectors, _ = faulty.compile_detector_sampler(seed=7).sample(8, separate_observables=True)
    assert detectors.all()


@pytest.mark.parametrize("spectator", [False, True])
def test_v2_selected_product_cannot_replace_a_later_syndrome(spectator):
    # After reading Z0, Z0 Z1 and the bare Z1 have the same Pauli support.
    # Only the selected product carries the earlier logical result.
    tracker = _tracker(3, stabilizers=("IZI", "ZZI"), logicals=("ZII", "IIZ"),
                       dressed=(1,), selected=(1,))
    circuit = stim.Circuit("R 0 1 2")
    _read(tracker, circuit, [0], active=("IZI",))
    if spectator:
        _read(tracker, circuit, [2], active=("IZI",))
    _read(tracker, circuit, [1])
    _assert_complete(tracker, circuit)
    _, detectors, observables = _annotations(circuit)
    assert detectors == [0b100 if spectator else 0b10]
    assert observables == ([0b001, 0b010, 0b101] if spectator else [0b01, 0b11])
    selected, = [op for op in circuit if op.tag == "post-select"]
    assert selected.name == "OBSERVABLE_INCLUDE"
    assert selected.gate_args_copy() == [len(observables) - 1]


@pytest.mark.parametrize("extract_syndrome", [False, True])
def test_v2_selected_logical_history_survives_code_boundary(extract_syndrome):
    from types import SimpleNamespace
    from lightstim.ir.builder import CircuitBuilder, DataReadoutStage

    tracker = _tracker(3, stabilizers=("IZI", "ZZI"), logicals=("ZII",),
                       dressed=(1,), selected=(1,))
    check = {"pauli": {1: "Z"}, "syn_idx": 2, "data_indices": [1]}
    system = SimpleNamespace(
        num_qubits=3, data_indices={0, 1}, syndrome_indices={2},
        active_syndrome_indices={2}, active_qubit_indices={0, 1},
        qubit_coords={q: (q, 0) for q in range(3)}, active_stabilizers=[check],
        active_stabilizer_indices={0}, stabilizers=[check],
        coupler_patches={"aux": None}, deactivate_coupler=lambda name: None,
    )
    builder = CircuitBuilder(tracker, system)
    builder.circuit.append("R", [0, 1])
    if extract_syndrome:
        builder.apply_data_readout({0: "Z"})
        builder.apply_syndrome_extraction(stim.Circuit("R 2\nCX 1 2\nM 2"))
        builder.apply_data_readout({1: "Z"})
    else:
        builder.apply_staged_data_readout({0: "Z", 1: "Z"}, stages=(
            DataReadoutStage((0,)), DataReadoutStage((), ("aux",)), DataReadoutStage((1,))))
    circuit = builder.to_stim_circuit(include_logical_history=False)
    _assert_complete(tracker, circuit)
    _, detectors, observables = _annotations(circuit)
    assert detectors == ([0b010, 0b110] if extract_syndrome else [0b10])
    assert observables == ([0b001, 0b101] if extract_syndrome else [0b01, 0b11])
    assert [op.name for op in circuit if op.tag == "post-select"] == ["OBSERVABLE_INCLUDE"]


def test_v2_disabling_selection_keeps_logical_faults_hidden_from_decoder():
    from lightstim.evaluation import Evaluation

    tracker = _tracker(2, stabilizers=("IZ", "ZZ"), logicals=("ZI",),
                       dressed=(1,), selected=(1,))
    circuit = stim.Circuit("R 0 1\nX_ERROR(0.1) 0")
    _read(tracker, circuit, [0], active=("IZ",))
    _read(tracker, circuit, [1])
    fault, = [op for op in circuit.detector_error_model() if op.type == "error"]
    assert fault.targets_copy() == [stim.target_logical_observable_id(i) for i in (0, 1)]
    ev = Evaluation(circuit, postselect_detectors=[], postselect_observables=[],
                    target_observables=[0])
    with pytest.warns(UserWarning, match="Observable selection overrides"):
        metrics = ev.run(shots=10000, seed=5, decoder="pymatching").metrics
    assert metrics.accepted == 10000
    assert 700 < metrics.errors < 1300


def test_v2_readout_closes_selected_products_before_individual_selected_rows():
    tracker = _tracker(3, stabilizers=("ZIZ", "IZZ"), logicals=("IIZ",),
                       selected=(0, 1))
    circuit = stim.Circuit("R 0 1 2")
    _read(tracker, circuit, [0, 1])
    # Neither selected input row is supported on the measured pair. Their
    # product is, and its postselection role must be visible at this boundary.
    selected = [instruction for instruction in circuit
                if instruction.name == "DETECTOR" and instruction.tag == "post-select"]
    assert len(selected) == 1
    assert [target.value for target in selected[0].targets_copy()] == [-2, -1]
    assert tracker.post_select_row_indices
    _assert_complete(tracker, circuit)
    _read(tracker, circuit, [2])
    # m0 XOR m1 was already selected. Selecting L1 = m0 XOR m2
    # completes both requested checks. Neither L1 nor L1 XOR D0
    # may appear as extra syndrome information.
    _, detectors, observables = _annotations(circuit)
    assert detectors == [0b011]
    assert observables == [0b001, 0b101]
    selected = [op for op in circuit if op.tag == "post-select"]
    assert [op.name for op in selected] == ["DETECTOR", "OBSERVABLE_INCLUDE"]
    assert selected[1].gate_args_copy() == [1]
    _assert_complete(tracker, circuit)


def test_v2_projection_does_not_or_tag_an_unselected_pivot_into_postselection():
    tracker = _tracker(3, stabilizers=("ZIZ", "IZZ"), logicals=("XXX",),
                       selected=(1,))
    circuit = stim.Circuit("R 0 1 2\nH 0\nCX 0 1 0 2\nMX 2")
    tracker.process_data_measurement(
        circuit, _rows("IIX", n=3), {q: (q, 0) for q in range(3)},
        active_stabilizers=_rows("ZZI", n=3))
    # ZIZ is the unselected pivot; IZZ is selected but is destroyed as an
    # independently readable constraint. ZIZ*IZZ survives without selection.
    assert not tracker.post_select_row_indices
    _read(tracker, circuit, [0, 1])
    assert not any(instruction.name == "DETECTOR" and instruction.tag == "post-select"
                   for instruction in circuit)
    _assert_complete(tracker, circuit)


@pytest.mark.parametrize("spectator_first", [False, True])
def test_v2_postselection_and_logical_overlap_uses_physical_rank(spectator_first):
    tracker = _tracker(2, stabilizers=("ZI",), logicals=("ZI", "IZ"),
                       dressed=(0,), selected=(0,))
    assert tracker.expected_num_logicals == 2
    circuit = stim.Circuit("R 0 1")
    if spectator_first:
        _read(tracker, circuit, [1])
        assert tracker.expected_num_logicals == 1
        assert tracker.post_select_row_indices
        _read(tracker, circuit, [0])
    else:
        _read(tracker, circuit, [0, 1])
    assert circuit.num_observables == 2
    assert circuit.num_detectors == 0
    assert tracker.expected_num_logicals == 0
    selected = [op for op in circuit if op.tag == "post-select"]
    assert len(selected) == 1
    assert selected[0].name == "OBSERVABLE_INCLUDE"
    assert selected[0].gate_args_copy() == [int(spectator_first)]
    assert selected[0].targets_copy() == [stim.target_rec(-1 if spectator_first else -2)]
    _assert_complete(tracker, circuit)


@pytest.mark.parametrize("dressed", [(), (1, 2), (0, 1, 2)])
def test_v2_selects_only_the_product_and_preserves_its_role(dressed):
    tracker = _tracker(2, stabilizers=("ZI", "IZ", "ZZ"), dressed=dressed, selected=(2,))
    circuit = stim.Circuit("R 0 1")
    _read(tracker, circuit, [0, 1])
    selected = [op for op in circuit if op.tag == "post-select"]
    assert len(selected) == 1
    assert selected[0].name == ("OBSERVABLE_INCLUDE" if dressed else "DETECTOR")
    assert selected[0].targets_copy() == [stim.target_rec(-2), stim.target_rec(-1)]
    # Both individual flips fail the check. Their product is accepted.
    records = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=bool)
    dets, obs = circuit.compile_m2d_converter().convert(
        measurements=records, separate_observables=True)
    bits = obs[:, -1] if dressed else dets[:, -1]
    np.testing.assert_array_equal(bits, [False, True, True, False])
    _assert_complete(tracker, circuit)


@pytest.mark.parametrize("rounds", [1, 3])
def test_surface_initial_selection_survives_promotion_to_logical(rounds):
    from lightstim.ir.builder import CircuitBuilder
    from lightstim.ir.qec_system import QECSystem
    from lightstim.qec_code.surface_code.rotated import (
        RotatedSurfaceCode, RotatedSurfaceCodeExtractionBlock,
    )

    system = QECSystem()
    system.add_patch(RotatedSurfaceCode(distance=3), name="A")
    tracker = SyndromeTracker(system.num_qubits, expected_num_logicals=1)
    builder = CircuitBuilder(tracker, system)
    data = {q: "Z" for q in system.data_indices}
    builder.initialize(data, n=system.num_qubits)
    # Of the selected Z preparations, only their logical product survives
    # the first X checks. Promotion must preserve this exact selection.
    tracker.post_select_row_indices = {0, 1, 2}
    builder.apply_syndrome_extraction(RotatedSurfaceCodeExtractionBlock(system).circuit,
                                      rounds=rounds)
    builder.apply_data_readout(data)
    circuit = builder.to_stim_circuit()
    _assert_complete(tracker, circuit)
    _, detectors, observables = _annotations(circuit)
    assert observables == [0b111 << (circuit.num_measurements - 9)]
    assert len(_basis(detectors)) == len(detectors) == 8 * rounds
    assert len(_basis(detectors + observables)) == len(detectors) + 1
    assert [op.name for op in circuit if op.tag == "post-select"] == ["OBSERVABLE_INCLUDE"]


@pytest.mark.parametrize("z_only", [False, True])
def test_builder_preserves_selected_logical_at_surface_readout(z_only):
    from lightstim.ir.builder import CircuitBuilder
    from lightstim.ir.qec_system import QECSystem
    from lightstim.qec_code.surface_code.rotated import (
        RotatedSurfaceCode, RotatedSurfaceCodeExtractionBlock,
    )

    system = QECSystem()
    system.add_patch(RotatedSurfaceCode(distance=3), name="A")
    tracker = SyndromeTracker(system.num_qubits, expected_num_logicals=1)
    builder = CircuitBuilder(tracker, system)
    data = {q: "Z" for q in system.data_indices}
    builder.initialize(data, n=system.num_qubits)
    builder.apply_syndrome_extraction(RotatedSurfaceCodeExtractionBlock(system).circuit,
                                      z_only=z_only)
    # Declare the prepared Z logical as a redundant, selected dressed row.
    selected = tracker.stabilizers.count
    tracker.stabilizers.add_stabilizers(tracker.logicals.matrix.copy(), tracker.logicals.records)
    tracker._dressed_stabilizer_rows.add(selected)
    # Also select one Z check and the product of two other Z checks.
    stabs = tracker.stabilizers
    a, b, c, _ = np.flatnonzero(~stabs.matrix[:selected, :system.num_qubits].any(axis=1))
    stabs.add_stabilizers(stabs.matrix[[a]] ^ stabs.matrix[[b]],
                          [stabs.records[a] + stabs.records[b]])
    tracker.post_select_row_indices = {selected, selected + 1, int(c)}
    tracker._v2_rebuild_absorbed()
    tracker._v2_sync_budget()
    builder.apply_data_readout(data, z_only=z_only)
    circuit = builder.to_stim_circuit()
    assert circuit.num_observables == 1
    tagged = [op for op in circuit if op.tag == "post-select"]
    assert [op.name for op in tagged] == ["DETECTOR", "DETECTOR", "OBSERVABLE_INCLUDE"]
    _, detectors, observables = _annotations(circuit)
    assert len(detectors) == 9
    assert detectors[-1] == detectors[4] ^ detectors[5]
    assert len(_basis(detectors + observables)) == len(_basis(detectors)) + 1
    _assert_complete(tracker, circuit)


def test_repeated_rounds_preserve_earlier_syndrome_for_selected_logical_products():
    from types import SimpleNamespace
    from lightstim.ir.builder import CircuitBuilder

    system = SimpleNamespace(
        num_qubits=3, data_indices={0, 1}, syndrome_indices={2},
        active_syndrome_indices={2}, active_qubit_indices={0, 1},
        qubit_coords={0: (0, 0), 1: (1, 0), 2: (2, 0)},
        active_stabilizers=[], active_stabilizer_indices=set(), stabilizers=[],
    )
    # The first round reads Z0 as syndrome. The second reads logical Z1.
    # The selected product Z0 Z1 still has a logical component.
    tracker = _tracker(3, stabilizers=("ZII", "IZI", "ZZI"), logicals=("IZI",),
                       dressed=(1, 2), selected=(1, 2))
    builder = CircuitBuilder(tracker, system)
    builder.circuit.append("R", [0, 1])
    builder.apply_syndrome_extraction(stim.Circuit("R 2\nSWAP 0 2 0 1\nM 2"), rounds=2)
    circuit = builder.to_stim_circuit(include_logical_history=False)
    _, detectors, observables = _annotations(circuit)
    assert detectors == [0b01]
    assert set(observables) == {0b10, 0b11}
    assert [op.name for op in circuit if op.tag == "post-select"] == ["OBSERVABLE_INCLUDE"] * 2
    _assert_complete(tracker, circuit)


def test_v2_selected_logical_measured_by_syndrome_ancilla_keeps_history_separate():
    from types import SimpleNamespace
    from lightstim.ir.builder import CircuitBuilder

    tracker = _tracker(2, stabilizers=("ZI",), logicals=("ZI",),
                       dressed=(0,), selected=(0,))
    system = SimpleNamespace(
        num_qubits=2, data_indices={0}, syndrome_indices={1},
        active_syndrome_indices={1}, active_qubit_indices={0},
        qubit_coords={0: (0, 0), 1: (1, 0)},
        active_stabilizers=[], active_stabilizer_indices=set(), stabilizers=[],
    )
    builder = CircuitBuilder(tracker, system)
    builder.circuit.append("R", [0])
    builder.apply_syndrome_extraction(stim.Circuit("R 1\nSWAP 0 1\nM 1"))
    circuit = builder.to_stim_circuit(include_logical_history=False)
    assert circuit.num_detectors == 0
    assert circuit.num_observables == 1
    assert circuit[-1].name == "OBSERVABLE_INCLUDE"
    assert circuit[-1].tag == "post-select"
    assert builder.append_logical_history_observables() == [1]
    assert builder.append_logical_history_observables() == []
    assert circuit[-1].tag == "logical-history"
    assert _annotations(circuit)[2] == [1, 1]
    _assert_complete(tracker, circuit)


def test_v2_record_only_logical_dependency_is_closed_before_deduplication():
    # Both measurements prepare the same known Z value; their equality is a
    # genuine un-emitted record-only constraint represented by redundant rows.
    tracker = _tracker(1, stabilizers=("Z",), logicals=("Z",), dressed=(0,),
                       stab_records=[[0]], logical_records=[[1]])
    tracker.total_measurements = 2
    circuit = stim.Circuit("RX 0\nM 0 0")
    tracker.process_data_measurement(circuit, _rows(n=1), {0: (0, 0)},
                                     active_stabilizers=_rows(n=1))
    assert circuit.num_observables == 1
    assert circuit.has_flow(stim.Flow(measurements=[0, 1]), unsigned=False)
    assert tracker.expected_num_logicals == 1
    _assert_complete(tracker, circuit)


def test_v2_unknown_placeholders_do_not_cancel_into_a_known_detector():
    tracker = _tracker(2, stabilizers=("ZI", "IZ"), stab_records=[[-1], [-1]])
    circuit = stim.Circuit("RX 0 1")
    _read(tracker, circuit, [0, 1])
    assert circuit.num_detectors == circuit.num_observables == 0
    _assert_complete(tracker, circuit)


@pytest.mark.parametrize("stabilizers,logicals,measurements", [
    ((), ("ZZ",), ("ZI", "IZ")),
    (("IZ",), ("ZZ",), ("ZI",)),
    ((), ("ZI", "IZ"), ("ZZ",)),
])
def test_v2_unknown_logical_closure_refuses_unbanked_records(stabilizers, logicals, measurements):
    tracker = _tracker(2, stabilizers=stabilizers, logicals=logicals,
                       logical_records=[[-1] for _ in logicals])
    with pytest.raises(RuntimeError, match="UNMEASURED sentinel"):
        tracker.process_data_measurement(stim.Circuit(), _rows(*measurements, n=2),
                                         {0: (0, 0), 1: (1, 0)})


def test_v2_unknown_logical_destroyed_by_projection_does_not_raise():
    tracker = _tracker(1, logicals=("X",), logical_records=[[-1]])
    circuit = stim.Circuit("RX 0\nM 0")
    tracker.process_data_measurement(circuit, _rows("Z", n=1), {0: (0, 0)})
    assert circuit.num_observables == circuit.num_detectors == 0
    _assert_complete(tracker, circuit)


def test_v2_projection_keeps_unknown_when_two_placeholder_records_would_cancel():
    tracker = _tracker(2, stabilizers=("XX", "XI"), stab_records=[[-1], [-1]])
    circuit = stim.Circuit("RX 0\nR 1")
    _read(tracker, circuit, [0], active=("IX",))
    assert tracker.stabilizers.count == 1
    assert -1 in tracker.stabilizers.records[0]
    circuit.append("MX", [1])
    tracker.process_data_measurement(circuit, _rows("IX", n=2), {0: (0, 0), 1: (1, 0)})
    assert circuit.num_detectors == circuit.num_observables == 0
    _assert_complete(tracker, circuit)


def test_v2_native_unrotated_transversal_cnot_partial_readout():
    from lightstim.ir.builder import CircuitBuilder
    from lightstim.ir.qec_system import QECSystem
    from lightstim.qec_code.surface_code.unrotated import (
        UnrotatedSurfaceCode, UnrotatedSurfaceCodeExtractionBlock,
    )
    system = QECSystem()
    system.add_patch(UnrotatedSurfaceCode(distance=3), name="A")
    system.add_patch(UnrotatedSurfaceCode(distance=3), name="B", offset=(0, 6))
    tracker = SyndromeTracker(system.num_qubits, expected_num_logicals=2)
    builder = CircuitBuilder(tracker, system)
    builder.write_coordinates()
    builder.initialize({q: "Z" for q in system.data_indices}, n=system.num_qubits)
    builder.apply_syndrome_extraction(UnrotatedSurfaceCodeExtractionBlock(system).circuit)
    unitary = stim.Circuit()
    for local, qubit in sorted(system.local_to_global_map["A"].items()):
        if qubit in system.data_indices:
            unitary.append("CX", [system.local_to_global_map["B"][local], qubit])
    builder.apply_unitary_block(unitary)
    A = [q for q in sorted(system.data_indices) if system.index_to_owner_map[q] == "A"]
    B = [q for q in sorted(system.data_indices) if system.index_to_owner_map[q] == "B"]
    builder.apply_data_readout({q: "Z" for q in A})
    assert builder.circuit.num_observables == 1
    _assert_complete(tracker, builder.circuit)
    builder.apply_data_readout({q: "Z" for q in B})
    assert builder.circuit.num_observables == 2
    _assert_complete(tracker, builder.circuit)
