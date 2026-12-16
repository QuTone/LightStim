"""End-to-end comparisons with Clorco's 4.8.8 CX memories (see data/README.md)."""

from hashlib import sha256
from pathlib import Path

import pytest
import stim

from lightstim.noise.config import NoiseConfig
from lightstim.protocols.memory import MemoryExperiment
from lightstim.qec_code.color_code import ColorCode


def _logical_remainder(observable, detectors):
    """Canonical representative modulo the measured detector parities over GF(2)."""
    pivots = {}
    for row in detectors:
        while row:
            pivot = row.bit_length() - 1
            if pivot not in pivots:
                pivots[pivot] = row
                break
            row ^= pivots[pivot]
    for pivot in sorted(pivots, reverse=True):
        if (observable >> pivot) & 1:
            observable ^= pivots[pivot]
    assert observable, "L0 must be independent of the detectors"
    return observable


def _signature(circuit):
    """Align parallel gates and measurement records by tick and physical site."""
    coords = circuit.get_final_qubit_coordinates()
    assert len(coords) == circuit.num_qubits
    sites = sorted(coords, key=coords.get)
    site_id = {q: k for k, q in enumerate(sites)}
    gates, records, detectors = [], [], []
    logical = tick = 0
    for op in circuit.flattened():
        targets = op.targets_copy()
        if op.name == "QUBIT_COORDS":
            continue
        if op.name == "TICK":
            tick += 1
        elif op.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            row = 0
            for target in targets:
                assert target.is_measurement_record_target
                row ^= records[target.value]
            if op.name == "DETECTOR":
                detectors.append(row)
            else:
                assert op.gate_args_copy() == [0]
                logical ^= row
        else:
            assert op.name in ("R", "RX", "CX", "M", "MX")
            assert all(t.is_qubit_target and not t.is_inverted_result_target for t in targets)
            qubits = [site_id[t.value] for t in targets]
            size = 2 if op.name == "CX" else 1
            for i in range(0, len(qubits), size):
                gates.append((tick, op.name, *qubits[i:i + size]))
            if op.name in ("M", "MX"):
                records.extend(1 << (tick * len(sites) + q) for q in qubits)

    def digest(value):
        return sha256(repr(value).encode("ascii")).hexdigest()

    return (
        digest(([coords[q] for q in sites], sorted(gates))),
        digest([hex(row) for row in sorted(detectors)]),
        digest(hex(_logical_remainder(logical, detectors))),
    )


def _cases():
    source = Path(__file__).with_name("data") / "midout_488.sha256"
    for line in source.read_text().splitlines():
        width, basis, rounds, *expected = line.split()
        yield pytest.param(int(width), basis, int(rounds), tuple(expected),
                           id=f"w{width}-{basis}-r{rounds}")


@pytest.mark.parametrize("width,basis,rounds,expected", _cases())
def test_midout_488_matches_clorco(width, basis, rounds, expected):
    circuit = MemoryExperiment(
        qec_patch=ColorCode(distance=width, lattice_family="488", layout="rectangle"),
        rounds=rounds,
        basis=basis,
    ).build()
    assert circuit.num_observables == 1
    circuit.detector_error_model()
    assert circuit.count_determined_measurements() == circuit.num_detectors + 1
    assert not circuit.reference_sample().any()
    if rounds >= 10:
        assert any(isinstance(op, stim.CircuitRepeatBlock) for op in circuit)
    gates, detectors, logical = _signature(circuit)
    assert gates == expected[0], "physical layout or gate schedule differs"
    assert detectors == expected[1], "detector parity multiset differs"
    assert logical == expected[2], "L0 differs modulo the detector span"


@pytest.mark.parametrize("basis", ["X", "Z"])
def test_midout_488_width_five_graphlike_distance(basis):
    # The static code distance does not determine the circuit's fault distance.
    circuit = MemoryExperiment(
        qec_patch=ColorCode(distance=5, lattice_family="488", layout="rectangle"),
        rounds=5,
        basis=basis,
        noise_params=NoiseConfig(p_1q=0.001, p_2q=0.001, p_meas=0.001, p_reset=0.001),
    ).build()
    assert len(circuit.shortest_graphlike_error()) == 2


def test_midout_488_two_reset_faults_escape_detection():
    """Reproduce the reference Z-memory failure at two distinct reset sites."""
    circuit = MemoryExperiment(
        qec_patch=ColorCode(distance=5, lattice_family="488", layout="rectangle"),
        rounds=5,
        basis="Z",
    ).build()
    sites = {tuple(xy): q for q, xy in circuit.get_final_qubit_coordinates().items()}
    q1, q2 = sites[1, 0], sites[2, 4]
    first_tick = next(i for i, op in enumerate(circuit) if op.name == "TICK")
    for faults in ([q1], [q2], [q1, q2]):
        trial = circuit[:first_tick]
        trial.append("X_ERROR", faults, 1)
        trial += circuit[first_tick:]
        det, obs = trial.compile_detector_sampler().sample(1, separate_observables=True)
        if len(faults) == 1:
            assert det.any()
        else:
            assert not det.any() and obs[0, 0]
