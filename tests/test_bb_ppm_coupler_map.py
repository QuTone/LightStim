"""All 15 native LPU modes must run on one fixed physical coupler map.

Tour de gross (arXiv:2506.03094), Section 2.3 and Fig. 5: "The LPU and BB code
together form a fixed-connectivity system", v_Bell is measured "using an
entangled pair of check qubits ... so that the maximum degree of the
connectivity graph does not exceed seven. Each side of the Bell pair has degree
five", and "only Y1Y7 uses all edges".

Bounding the degree of each mode separately is not enough: a mode that moves a
coupling to another check qubit stays below degree eight on its own. Every
two-qubit coupling of every mode, Bell preparation included, is therefore
compared with the same explicit graph.
"""
import contextlib
import hashlib
import io
import json
from collections import Counter
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
import stim

from lightstim.protocols.bb_ppm import BBPPMExperiment, BBPPMStep
from lightstim.qec_code.BB_code.ppm.native import build_native_measurement, lpu_coupler_graph
from lightstim.qec_code.BB_code.ppm.shift import build_tour_de_gross_code


LABELS = [a + b for a, b in product("IXYZ", repeat=2) if a + b != "II"]
START = 288
BELL_LEFT, BELL_RIGHT = START + 47 + 7, START + 89   # 342 and 377

# Fig. 5(b), gross LPU census: {degree: number of qubits} per set. The two
# check qubits of v_Bell are not in the table; the caption gives their degree.
PAPER_CENSUS = {
    "V_l": {6: 11}, "E_l": {4: 1, 5: 2, 6: 13, 7: 2}, "U_l": {4: 2, 5: 3},
    "B": {3: 1, 4: 10}, "U_B": {3: 1, 4: 10},
    "U_r": {4: 2, 5: 1}, "E_r": {4: 2, 5: 8, 6: 8}, "V_r": {6: 11},
    "v_Bell": {5: 2},
}
# The graph as a literal: sha256 of its sorted edge list in the default
# indices (data 0..143, BB checks 144..287, LPU 288..377).
GRAPH_SHA256 = "d0bbbf577c8a11c896adee7a2a46ff33e5619d7bd827411972ea9b80d615f6db"


@pytest.fixture(scope="module")
def maps():
    gross = build_tour_de_gross_code()
    offsets = {"L": (0, 1), "R": (1, 0), "X": (0, 0), "Z": (1, 1)}
    sites = {s: {(s, i, j): gross.index_map[(2 * i + dx, 2 * j + dy)]
                 for i in range(12) for j in range(6)} for s, (dx, dy) in offsets.items()}
    return sites["L"] | sites["R"], sites["X"] | sites["Z"]


@pytest.fixture(scope="module")
def natives(maps):
    data, checks = maps
    return {label: build_native_measurement(*label, data_index=data, bb_check_indices=checks,
                                            ancilla_start=START) for label in LABELS}


@pytest.fixture(scope="module")
def graph(maps):
    return lpu_coupler_graph(*maps, START)


def couplings(*circuits):
    """Unordered qubit pairs of every two-qubit gate that the circuits contain."""
    pairs = set()
    for circuit in circuits:
        for instruction in circuit.flattened():
            if stim.gate_data(instruction.name).is_two_qubit_gate:
                targets = instruction.targets_copy()
                assert all(t.is_qubit_target for t in targets)
                pairs.update(frozenset((a.value, b.value))
                             for a, b in zip(targets[::2], targets[1::2]))
    return pairs


def mode_couplings(native):
    """All a mode emits: edge preparation, a round with its Bell preparation, gauge-out."""
    pairs = couplings(native.prepare_circuit, native.round_circuit, native.gaugeout_circuit)
    assert all(frozenset(pair) in pairs for pair in native.bell_pairs)
    return pairs


def degrees(pairs):
    return Counter(q for pair in pairs for q in pair)


def test_fixed_graph_is_the_paper_module(graph, natives, maps):
    data, _ = maps
    degree = degrees(graph)
    assert len(graph) == 1156 and len(degree) == 378
    assert max(degree.values()) == 7
    neighbours = lambda q: {next(iter(pair - {q})) for pair in graph if q in pair}
    # Fig. 5(a): one side of v_Bell holds the Y1 site x^4 R, the other the Y7 site x^9 y L.
    # App. A.5: two check qubits joined by a Bell coupler share no data qubit.
    assert BELL_RIGHT in neighbours(BELL_LEFT)
    assert data["R", 4, 0] in neighbours(BELL_LEFT) and data["L", 9, 1] in neighbours(BELL_RIGHT)
    assert neighbours(BELL_LEFT).isdisjoint(neighbours(BELL_RIGHT))
    sets = {"E_l": range(START, START + 18), "E_r": range(START + 18, START + 36),
            "B": range(START + 36, START + 47), "U_l": range(START + 70, START + 75),
            "U_r": range(START + 75, START + 78), "U_B": range(START + 78, START + 89),
            "v_Bell": (BELL_LEFT, BELL_RIGHT), "V_l": [], "V_r": []}
    construction = natives["YY"].construction
    for vertex in construction.vertices:
        if vertex.label != construction.merged_vertex:
            [half] = vertex.halves
            sets["V_l" if half == "left" else "V_r"].append(START + 47 + vertex.index)
    assert sorted(q for qubits in sets.values() for q in qubits) == list(range(START, START + 90))
    census = {name: dict(Counter(degree[q] for q in qubits)) for name, qubits in sets.items()}
    assert census == PAPER_CENSUS
    # BB qubits keep degree six, or seven where the LPU attaches to them.
    assert Counter(degree[q] for q in range(START)) == {6: 170, 7: 118}


def test_fixed_graph_is_pinned_edge_by_edge():
    """The graph comes from the incidence data that also builds the measurements.

    The census does not say which qubits a coupler joins, so a change that
    moved the graph and all modes together could keep it. The digest cannot
    follow such a change.
    """
    edges = sorted(sorted(pair) for pair in lpu_coupler_graph())
    assert len(edges) == 1156
    assert hashlib.sha256(json.dumps(edges, separators=(",", ":")).encode()).hexdigest() == GRAPH_SHA256


@pytest.mark.parametrize("start", [100, -5])
def test_graph_and_builder_refuse_colliding_indices(start):
    """LPU qubits that overlap the module would silently merge couplers of the graph."""
    for build in (lpu_coupler_graph, lambda **indices: build_native_measurement("Y", "Y", **indices)):
        with pytest.raises(ValueError, match="distinct nonnegative"):
            build(ancilla_start=start)


@pytest.mark.parametrize("label", LABELS)
def test_mode_uses_only_fixed_couplers(label, natives, graph):
    stray = mode_couplings(natives[label]) - graph
    assert not stray, f"{label} leaves the fixed graph: {sorted(map(sorted, stray))}"


def test_union_of_all_modes_is_the_fixed_graph(natives, graph):
    per_mode = {label: mode_couplings(native) for label, native in natives.items()}
    union = set().union(*per_mode.values())
    # Equal, not merely contained: Y1Y7 alone already uses every coupler
    # (Fig. 5 caption), so the graph holds nothing that no measurement needs.
    assert union == graph
    assert max(degrees(union).values()) == 7
    assert [label for label in LABELS if per_mode[label] == graph] == ["YY"]


def test_y1y7_then_x7_share_one_map(natives, maps):
    """The reviewed defect: X7 drove the merged check from 342 instead of 377."""
    data, _ = maps
    degree = degrees(mode_couplings(natives["YY"]) | mode_couplings(natives["IX"]))
    assert max(degree.values()) == 7
    assert degree[BELL_LEFT] == degree[BELL_RIGHT] == 5
    assert degree[data["L", 9, 1]] == degree[data["R", 4, 0]] == 7


@pytest.mark.parametrize("label,ancillas", [
    ("XI", (BELL_LEFT,)), ("IX", (BELL_RIGHT,)),
    ("IZ", (BELL_LEFT, BELL_RIGHT)), ("XZ", (BELL_LEFT, BELL_RIGHT)),
    ("ZI", (BELL_LEFT, BELL_RIGHT)), ("ZX", (BELL_LEFT, BELL_RIGHT)),
])
def test_half_lpu_merged_check_keeps_the_bell_wiring(label, ancillas, natives, graph, maps):
    data, _ = maps
    native = natives[label]
    construction = native.construction
    index = next(v.index for v in construction.vertices if v.label == construction.merged_vertex)
    [check] = [c for c in native.checks if c.name == f"v_{index}"]
    assert check.ancillas == ancillas
    assert native.bell_pairs == ((BELL_LEFT, BELL_RIGHT),) * (len(ancillas) == 2)
    for ancilla, part in zip(check.ancillas, check.parts):
        assert part and all(frozenset((ancilla, q)) in graph for q in part)
    wired = {q: ancilla for ancilla, part in zip(check.ancillas, check.parts) for q in part}
    assert wired.get(data["R", 4, 0], BELL_LEFT) == BELL_LEFT      # X1 / Z1 port
    assert wired.get(data["L", 9, 1], BELL_RIGHT) == BELL_RIGHT    # X7 / Z7 port


def _retarget(circuit, old, new):
    out = stim.Circuit()
    for instruction in circuit:
        out.append(instruction.name,
                   [new if t.value == old else t.value for t in instruction.targets_copy()],
                   instruction.gate_args_copy(), tag=instruction.tag)
    return out


def test_validate_rejects_couplings_outside_the_fixed_map(natives, maps):
    """Drive X7 from 342 again, in the declared layers or only in the emitted circuit."""
    data, _ = maps
    native = natives["IX"]
    native.validate()
    layers = tuple(tuple((gate, BELL_LEFT if a == BELL_RIGHT else a, b) for gate, a, b in layer)
                   for layer in native.gate_layers)
    circuit = _retarget(native.syndrome_circuit, BELL_RIGHT, BELL_LEFT)
    assert layers != native.gate_layers and circuit != native.syndrome_circuit
    stray = sorted([q, BELL_LEFT] for q in (data["L", 9, 1], START + 29, START + 32, START + 33))
    for corrupted in (replace(native, gate_layers=layers),
                      replace(native, syndrome_circuit=circuit)):
        with pytest.raises(ValueError) as error:
            corrupted.validate()
        assert str(error.value) == f"Couplings outside the fixed LPU coupler map: {stray}"


def _compile(*steps):
    """Build a Z-basis experiment and require it to be silent without noise."""
    experiment = BBPPMExperiment(None, [BBPPMStep(step) for step in steps], rounds=1)
    with contextlib.redirect_stdout(io.StringIO()):
        circuit = experiment.build()
    assert circuit.detector_error_model().num_errors == 0
    assert not circuit.compile_detector_sampler(seed=141).sample(32, append_observables=True).any()
    return experiment, circuit, lpu_coupler_graph(*experiment._site_maps(), START)


def test_compiled_y1y7_then_x7_stays_on_the_fixed_map():
    """The reviewer's sequence through the whole compiler, BB rounds and gauge-out included."""
    _, circuit, graph = _compile(((1, "Y"), (7, "Y")), ((7, "X"),))
    used = couplings(circuit)
    # Y1Y7 needs every coupler; nothing else in the experiment adds one.
    assert used == graph
    assert max(degrees(used).values()) == 7


@pytest.mark.parametrize("z,x", [((7, "Z"), (1, "X")), ((1, "Z"), (7, "X"))])
def test_compiled_half_lpu_bell_checks_give_consistent_outcomes(z, x):
    """Z7, X1Z7, Z1 and Z1X7 are Bell checks in a half LPU; follow them through the tracker."""
    experiment, circuit, graph = _compile((z,), (x,), (z, x))
    assert couplings(circuit) < graph
    raw = circuit.compile_sampler(seed=377).sample(64)
    z_bit, x_bit, joint = (experiment.ppm_outcomes[i].evaluate(raw) for i in range(3))
    assert not z_bit.any() and set(x_bit) == {False, True}
    assert np.array_equal(joint, x_bit)
