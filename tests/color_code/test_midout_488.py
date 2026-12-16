"""End-to-end comparisons with Clorco's 4.8.8 CX memories (see data/README.md)."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import stim

from lightstim.ir.qec_system import QECSystem
from lightstim.noise.config import NoiseConfig
from lightstim.protocols.memory import MemoryExperiment
from lightstim.qec_code.color_code import ColorCode, ColorCodeMiddleOutBlock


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


@pytest.mark.parametrize("rounds", [2, 3, 4, 5, 10, 11])
@pytest.mark.parametrize("model", ["code_capacity", "phenomenological", "circuit_level", "XZ_biased"])
def test_488_idle_channel_per_measurement_layer(rounds, model):
    circuit = MemoryExperiment(
        qec_patch=ColorCode(distance=5, lattice_family="488", layout="rectangle"),
        rounds=rounds, noise_model=model, noise_params=NoiseConfig(p_idle=0.01),
    ).build()
    tick = 0
    idle_ticks = []
    for op in circuit.flattened():
        if op.name == "TICK":
            tick += 1
        if op.name == "DEPOLARIZE1":
            assert sorted(q.value for q in op.targets_copy()) == list(range(21))
            idle_ticks.append(tick)
    # Each layer starts with a reset, then six CX ticks and one measurement.
    assert idle_ticks == list(range(1, 8 * rounds, 8))


def test_666_idle_channel_still_counts_full_cycles():
    circuit = MemoryExperiment(
        qec_patch=ColorCode(distance=5, layout="rectangle"),
        extraction_block_class=ColorCodeMiddleOutBlock,
        rounds=4, noise_model="code_capacity", noise_params=NoiseConfig(p_idle=0.01),
    ).build()
    assert sum(op.name == "DEPOLARIZE1" for op in circuit.flattened()) == 4


@pytest.mark.parametrize("invalid", ["two_patches", "masked_check", "disabled_site", "inactive"])
def test_488_block_requires_one_complete_active_patch(invalid):
    patch = ColorCode(distance=5, lattice_family="488", layout="rectangle")
    system = QECSystem()
    system.add_patch(patch, name="first", is_active=invalid != "inactive")
    if invalid == "two_patches":
        system.add_patch(patch, name="second", offset=(10, 0))
    elif invalid == "masked_check":
        system.active_stabilizer_indices.remove(0)
    elif invalid == "disabled_site":
        system.disable_data_qubits({0})
    with pytest.raises(ValueError, match="one complete active"):
        ColorCodeMiddleOutBlock(system)


@pytest.mark.parametrize("kwargs", [
    {"rounds": 1}, {"rounds": 3.1}, {"rounds": 7.5},
    {"data_basis_map": dict.fromkeys(range(21), "Z")},
])
def test_invalid_488_memory_does_not_activate_sites(kwargs):
    system = QECSystem()
    system.add_patch(ColorCode(distance=5, lattice_family="488", layout="rectangle"), name="p")
    with pytest.raises(ValueError):
        MemoryExperiment(qec_system=system, **kwargs).build()
    assert not system.active_qubit_indices


def test_488_inherited_basis_map_matches_one_patch_system():
    class DerivedBlock(ColorCodeMiddleOutBlock):
        pass

    patch = ColorCode(distance=5, lattice_family="488", layout="rectangle")
    system = QECSystem()
    system.add_patch(patch, name="memory")
    options = dict(extraction_block_class=DerivedBlock, basis="X", rounds=3)
    assert MemoryExperiment(qec_patch=patch, **options).build() == MemoryExperiment(
        qec_system=system, **options,
    ).build()


def test_488_unsigned_round_count():
    patch = ColorCode(distance=5, lattice_family="488", layout="rectangle")
    assert MemoryExperiment(qec_patch=patch, rounds=np.uint64(11)).build() == MemoryExperiment(
        qec_patch=patch, rounds=11,
    ).build()
