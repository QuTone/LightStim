"""Signed physical-flow and channel checks for the paper gross LPU."""
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
import stim

from lightstim.qec_code.BB_code.ppm.native import build_native_measurement
from lightstim.qec_code.BB_code.ppm.shift import build_tour_de_gross_code


LABELS = [a + b for a, b in product("IXYZ", repeat=2) if a + b != "II"]


def _ps(support, n):
    p = stim.PauliString(n)
    for q, b in support.items():
        p[q] = b
    return p


def _rank(paulis):
    pivots = {}
    for p in paulis:
        x, z = p.to_numpy()
        value = sum(int(b) << i for i, b in enumerate(np.concatenate((x, z))))
        while value:
            pivot = value.bit_length() - 1
            if pivot in pivots:
                value ^= pivots[pivot]
            else:
                pivots[pivot] = value
                break
    return len(pivots)


@pytest.fixture(scope="module")
def gross():
    return build_tour_de_gross_code()


@pytest.fixture(scope="module")
def natives(gross):
    offsets = {"L": (0, 1), "R": (1, 0), "X": (0, 0), "Z": (1, 1)}
    maps = {s: {(s, i, j): gross.index_map[(2 * i + dx, 2 * j + dy)]
                for i in range(12) for j in range(6)} for s, (dx, dy) in offsets.items()}
    return {label: build_native_measurement(*label,
                data_index=maps["L"] | maps["R"],
                bb_check_indices=maps["X"] | maps["Z"], ancilla_start=288)
            for label in LABELS}


@pytest.mark.parametrize("label", LABELS)
def test_checks_have_correct_rank_target_and_physical_backprop(label, natives, gross):
    native = natives[label]
    native.validate()
    assert len(native.all_lpu_qubits) == 90
    assert _rank([ch.pauli for ch in native.checks]) == 132 + len(native.edge_qubits) + 1
    expected = stim.PauliString(native.num_qubits)
    xs = [_ps(op["pauli"], native.num_qubits) for op in gross.logical_ops if op["type"] == "X"]
    zs = [_ps(op["pauli"], native.num_qubits) for op in gross.logical_ops if op["type"] == "Z"]
    for j, p in zip((0, 6), label):
        if p == "X":
            expected *= xs[j]
        elif p == "Z":
            expected *= zs[j]
        elif p == "Y":
            expected *= 1j * xs[j] * zs[j]
    assert native.target_pauli == expected
    for ch in native.checks:
        assert len(ch.ancillas) <= 2
        if len(ch.ancillas) == 2:
            assert set(ch.parts[0]).isdisjoint(ch.parts[1])
            assert max(map(len, ch.parts)) <= 4
    assert all(inst.name not in {"MPP", "DETECTOR", "OBSERVABLE_INCLUDE"}
               for inst in native.round_circuit)


def test_subgraphs_and_fixed_allocation(natives):
    # The merged vertex keeps its Fig. 5(a) wiring in a half LPU: 342 holds the
    # X1/Z1 site and 377 the X7/Z7 site, so only X1 and X7 fit on one of them.
    merged_check_qubits = {"XI": (342,), "IX": (377,), "IZ": (342, 377),
                           "XZ": (342, 377), "ZI": (342, 377), "ZX": (342, 377)}
    for label, expected in merged_check_qubits.items():
        n = natives[label]
        assert len(n.graph_vertices) == 12
        assert len(n.graph_edges) == 18
        [merged] = [ch for ch in n.checks if set(ch.ancillas) & {342, 377}]
        assert merged.ancillas == expected
        assert n.bell_pairs == (((342, 377),) if len(expected) == 2 else ())
    for label in set(LABELS) - set(merged_check_qubits):
        n = natives[label]
        assert len(n.graph_vertices) == 23
        assert len(n.graph_edges) == 47
        assert n.bell_pairs == ((342, 377),)
    assert len({tuple(n.auxiliary_roles.items()) for n in natives.values()}) == 1


def test_schedule_depth_of_each_mode(natives):
    """TICKs inside one LPU round: one after the resets and one per gate layer.

    The depth sets the idle noise of every benchmark, so it changes only on
    purpose. These are the counts of this scheduler, not of the paper; a
    better schedule fails here and should fail nowhere else.
    """
    ticks = {"IX": 11, "XI": 11, "IZ": 11, "ZI": 11, "XZ": 13, "ZX": 13,
             "IY": 12, "XX": 12, "YI": 12, "ZZ": 12,
             "XY": 14, "YX": 14, "YY": 14, "YZ": 14, "ZY": 14}
    assert {label: native.round_circuit.num_ticks for label, native in natives.items()} == ticks


def test_bell_preparation_shares_the_tick_of_the_first_gate_layer(natives):
    for native in natives.values():
        moments, gates = [[]], [[]]
        for inst in native.round_circuit:
            if inst.name == "TICK":
                moments.append([])
                gates.append([])
            else:
                moments[-1] += [t.value for t in inst.targets_copy()]
                if stim.gate_data(inst.name).is_unitary:
                    gates[-1] += [t.value for t in inst.targets_copy()]
        # One tick after the resets and one per gate layer, none for the Bell CNOT.
        assert len(moments) - 1 == len(native.gate_layers) + 1
        assert all(len(set(used)) == len(used) for used in moments)
        assert sorted(gates[1]) == sorted(
            [q for _, a, b in native.gate_layers[0] for q in (a, b)]
            + [q for pair in native.bell_pairs for q in pair])


def test_round_prepares_and_reads_its_check_qubits_in_x_but_one(natives):
    """docs/api/bb_ppm.md, item 5: the Z-prepared partner of the Bell check is the one exception.

    The round has no single-qubit gate in any mode.
    """
    for label, native in natives.items():
        resets, readouts, gates = {}, {}, set()
        for inst in native.round_circuit:
            data = stim.gate_data(inst.name)
            qubits = {t.value for t in inst.targets_copy()}
            if data.is_reset:
                resets.setdefault(inst.name, set()).update(qubits)
            elif data.produces_measurements:
                readouts.setdefault(inst.name, set()).update(qubits)
            elif data.is_unitary:
                gates.add(inst.name)
        checks = set(native.syndrome_qubits)
        partner = {b for _, b in native.bell_pairs}
        assert partner == (set() if label in ("XI", "IX") else {377}), label
        assert resets == {"RX": checks - partner, **({"R": partner} if partner else {})}, label
        assert readouts == {"MX": checks}, label
        assert gates <= {"CX", "CY", "CZ"}, label


def test_check_qubits_are_reset_late_and_read_out_early(natives):
    """App. A.5: check qubits are initialized as late and measured as early as possible.

    Each check qubit is reset in the timestep just before its first gate of the
    round and read out in the timestep just after its last one, so no idle
    location lies between its reset and its readout but those between two of
    its gates. The readouts keep the order of ``syndrome_qubits``.
    """
    for label, native in natives.items():
        moment, first, last, reset_at, read_at, order = 0, {}, {}, {}, {}, []
        for inst in native.round_circuit:
            if inst.name == "TICK":
                moment += 1
                continue
            data = stim.gate_data(inst.name)
            qubits = [t.value for t in inst.targets_copy()]
            if data.is_reset:
                reset_at.update((q, moment) for q in qubits)
            elif data.produces_measurements:
                read_at.update((q, moment) for q in qubits)
                order += qubits
            else:
                for q in qubits:
                    first.setdefault(q, moment)
                    last[q] = moment
        checks = set(native.syndrome_qubits)
        assert set(reset_at) == set(read_at) == checks, label
        assert {q: reset_at[q] for q in checks} == {q: first[q] - 1 for q in checks}, label
        assert {q: read_at[q] for q in checks} == {q: last[q] + 1 for q in checks}, label
        assert tuple(order) == native.syndrome_qubits, label


def test_first_gate_layer_must_leave_the_bell_pair_free(natives):
    native = natives["YI"]
    busy = {q for _, a, b in native.gate_layers[0] for q in (a, b)}
    gate = next(g for layer in native.gate_layers for g in layer
                if g[1] in (342, 377) and g[2] not in busy)
    layers = (native.gate_layers[0] + (gate,),) + native.gate_layers[1:]
    with pytest.raises(ValueError, match="first gate layer uses a Bell check qubit"):
        replace(native, gate_layers=layers).validate()


@pytest.mark.parametrize("label", LABELS)
def test_emitted_round_measures_and_preserves_every_check(label, natives):
    """Signed Stim flows of the round as emitted, an oracle apart from validate()."""
    native = natives[label]
    record = {q: i - len(native.syndrome_qubits) for i, q in enumerate(native.syndrome_qubits)}
    flows = []
    for ch in native.checks:
        flows.append(stim.Flow(input=ch.pauli, measurements=[record[q] for q in ch.ancillas]))
        flows.append(stim.Flow(input=ch.pauli, output=ch.pauli))
    assert native.round_circuit.has_all_flows(flows, unsigned=False)
    # One half of a Bell pair alone reveals nothing about its check.
    for ch in native.checks:
        if len(ch.ancillas) == 2:
            assert not any(native.round_circuit.has_flow(
                stim.Flow(input=ch.pauli, measurements=[record[q]]), unsigned=True)
                for q in ch.ancillas)


@pytest.mark.parametrize("label", LABELS)
def test_gauging_preserves_all_commuting_logical_information(label, natives, gross):
    """Choi-style check: a random PPM preserves all 23 commuting Bell checks.

    This tests actual ancilla CNOT/CY/CZ/readout and gauge-out corrections, not
    just algebraic commutation or the desired measurement bit in one input basis.
    """
    native = natives[label]
    n = native.num_qubits + 12
    initial_stabilizers = [_ps(op["pauli"], n) for op in gross.stabilizers]
    logical_bell = []
    for basis in "XZ":
        for j, op in enumerate(op for op in gross.logical_ops if op["type"] == basis):
            bell = _ps(op["pauli"], n)
            bell[native.num_qubits + j] = basis
            logical_bell.append(bell)
    initial = stim.Tableau.from_stabilizers(initial_stabilizers + logical_bell,
                                          allow_redundant=True, allow_underconstrained=True)
    target = native.target_pauli + stim.PauliString(12)
    commuting = [p for p in logical_bell if p.commutes(target)]
    anti = [p for p in logical_bell if not p.commutes(target)]
    commuting += [anti[0] * p for p in anti[1:]]
    assert len(commuting) == 23
    for seed in (81, 117):
        sim = stim.TableauSimulator(seed=seed)
        sim.set_inverse_tableau(initial.inverse())
        sim.do(native.prepare_circuit)
        sim.do(native.round_circuit)
        first = sim.current_measurement_record()[-len(native.syndrome_qubits):]
        sim.do(native.round_circuit)
        second = sim.current_measurement_record()[-len(native.syndrome_qubits):]
        # Bell halves can fluctuate independently; their parity cannot.
        for ch in native.checks:
            positions = [native.syndrome_qubits.index(q) for q in ch.ancillas]
            assert sum(first[i] for i in positions) % 2 == sum(second[i] for i in positions) % 2
        outcome = sum(second[i] for i in native.outcome_parity) % 2
        sim.do(native.gaugeout_circuit)
        edge_results = sim.current_measurement_record()[-len(native.edge_qubits):]
        for correction in native.frame_corrections:
            if sum(edge_results[i] for i in correction.edge_result_indices) % 2:
                for q, basis in correction.pauli.items():
                    {"X": sim.x, "Y": sim.y, "Z": sim.z}[basis](q)
        assert sim.peek_observable_expectation(target) == (-1 if outcome else 1)
        assert all(sim.peek_observable_expectation(p) == 1 for p in initial_stabilizers)
        assert all(sim.peek_observable_expectation(p) == 1 for p in commuting)


def test_bad_native_and_overlapping_allocations_are_rejected():
    for a, b in (("I", "I"), ("XX", "I"), ("x", "Z")):
        with pytest.raises(ValueError):
            build_native_measurement(a, b)
    with pytest.raises(ValueError, match="distinct"):
        build_native_measurement("X", "I", ancilla_start=140)
