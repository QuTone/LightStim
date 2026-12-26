"""Logical parity, sign and extraction-boundary tests for the 6.6.6 protocols."""

from itertools import product

import pytest

from lightstim.noise.config import NoiseConfig
from lightstim.protocols.cnot_trans import CNOTTransExperiment
from lightstim.protocols.color_clifford import (
    COLOR_CLIFFORD_SCHEDULES,
    ColorCodeCliffordExperiment,
    ColorCodeSteaneExperiment,
)
from lightstim.qec_code.color_code import (
    ColorCode, ColorCodeSurgeryBlock, ColorCodeBellMultiplexingBlock,
    ColorCodeBellFlaggingBlock, ColorCodeSpaceMultiplexingBlock, ColorCodeTimeMultiplexingBlock,
)
from ..tracker_test_utils import _annotations, _basis, _mask


pytestmark = pytest.mark.smoke


def _check(experiment, readouts, expected, *, negative=False):
    circuit = experiment.build()
    circuit.detector_error_model()
    clean = circuit.without_noise()
    _, detectors, observables = _annotations(clean)
    rows = detectors + observables
    assert len(observables) == len(expected)
    assert len(_basis(rows)) == len(rows) == clean.count_determined_measurements()
    assert not clean.compile_detector_sampler(seed=12).sample(16, append_observables=True).any()

    # Construct independent logical representatives along the horizontal edge.
    # Only data readouts enter these masks, never the syndrome records.
    system = experiment.system
    sites = {name: [] for name in readouts}
    index = 0
    y_mask = 0
    for op in clean.flattened():
        if op.name in ("MX", "MY", "M"):
            for target in op.targets_copy():
                q = target.value
                if q in system.data_indices:
                    owner = system.index_to_owner_map[q]
                    assert op.name == {"X": "MX", "Y": "MY", "Z": "M"}[readouts[owner]]
                    if op.name == "MY":
                        y_mask |= 1 << index
                    if system.qubit_coords[q][1] == 0:
                        sites[owner].append(index)
                index += 1
    assert index == clean.num_measurements
    assert all(len(s) == experiment.distance for s in sites.values())
    # A logical fault flips the edge records and leaves every detector quiet.
    # The raw edge parity can depend on a random syndrome, so compare the
    # observable responses to logical faults rather than just raw data bits.
    edges = [_mask(indices) for indices in sites.values()]

    def response(row):
        return _mask(i for i, edge in enumerate(edges) if (row & edge).bit_count() % 2)

    assert not any(response(row) for row in detectors)
    predicted = [_mask(list(readouts).index(name) for name in group) for group in expected]
    assert len(_basis([*predicted, *map(response, observables)])) == len(expected)
    assert len(_basis(map(response, observables))) == len(expected)

    # Products of Y readouts contribute a sign (-1)^floor(weight/2)
    # from Y = iXZ. S_DAG contributes one further logical minus sign.
    sample = int.from_bytes(clean.reference_sample(bit_packed=True), "little")
    for row in rows:
        sign = (row & y_mask).bit_count() // 2
        assert (row & sample).bit_count() % 2 == (sign + (negative and row in observables)) % 2
    return clean, rows, sites


@pytest.mark.parametrize("schedule", COLOR_CLIFFORD_SCHEDULES)
@pytest.mark.parametrize("gate,basis", [("H", "X"), ("S", "Y"), ("S_DAG", "Y")])
def test_signed_logical_gate(schedule, gate, basis):
    experiment = ColorCodeCliffordExperiment(3, gate, schedule=schedule, rounds=2)
    _check(experiment, {"patch": basis}, [("patch",)], negative=gate == "S_DAG")


@pytest.mark.parametrize("schedule", COLOR_CLIFFORD_SCHEDULES)
@pytest.mark.parametrize("basis", ["X", "Z"])
def test_bell_parity_on_both_patches(schedule, basis):
    experiment = ColorCodeCliffordExperiment(
        5, "CNOT", schedule=schedule, control_meas=basis, target_meas=basis,
    )
    circuit, rows, edges = _check(
        experiment, {"control": basis, "target": basis}, [("control", "target")],
    )
    # Each marginal remains random. Both blocks measure every stabilizer
    # before and after the gate, plus one flag per stabilizer for flagging.
    assert len(_basis(rows + [_mask(edges["control"])])) == len(rows) + 1
    assert circuit.num_measurements == 2 * 19 + 4 * 18 * (2 if schedule == "bell_flagging" else 1)


@pytest.mark.parametrize("ci,ti,cm,tm", product("XZ", repeat=4))
def test_cnot_logical_subspace(ci, ti, cm, tm):
    experiment = ColorCodeCliffordExperiment(
        3, "CNOT", control_init=ci, target_init=ti, control_meas=cm, target_meas=tm,
    )
    # +0 produces a Bell pair. The other three inputs are product eigenstates.
    if ci + ti == "XZ":
        expected = [("control", "target")] if cm == tm else []
    else:
        expected = ([("control",)] if ci == cm else []) + ([("target",)] if ti == tm else [])
    _check(experiment, {"control": cm, "target": tm}, expected)


@pytest.mark.parametrize("distance,basis", product((3, 5), "XYZ"))
def test_steane_preserves_data_without_fixing_ancilla_logicals(distance, basis):
    experiment = ColorCodeSteaneExperiment(distance, rounds=2, basis=basis)
    _, rows, edges = _check(
        experiment, {"zero": "X", "data": basis, "plus": "Z"}, [("data",)],
    )
    assert len(_basis(rows + [_mask(edges["zero"]), _mask(edges["plus"])])) == len(rows) + 2


@pytest.mark.parametrize("schedule,layout,block", [
    ("bell_multiplexing", "superdense", ColorCodeSurgeryBlock),
    ("bell_multiplexing", "superdense", ColorCodeBellMultiplexingBlock),
    ("bell_flagging", "superdense", ColorCodeBellFlaggingBlock),
    ("space_multiplexing", "superdense", ColorCodeSpaceMultiplexingBlock),
    ("time_multiplexing", "triangular", ColorCodeTimeMultiplexingBlock),
])
def test_generic_css_cnot_extracts_both_color_patches(schedule, layout, block):
    noise = NoiseConfig(p_2q=0.001, p_meas=0.002)
    reference = CNOTTransExperiment(
        ColorCode, block, {"distance": 3, "layout": layout},
        offset_target=(8, 0), initial_basis_control="X", initial_basis_target="Z",
        measure_basis_control="X", measure_basis_target="X", noise_params=noise,
    )
    experiment = ColorCodeCliffordExperiment(3, "CNOT", schedule=schedule, rounds=2, noise_params=noise)
    assert experiment.build() == reference.build()


def test_unsupported_settings():
    with pytest.raises(ValueError, match="full-patch"):
        ColorCodeCliffordExperiment(3, "H", schedule="middle_out")
    with pytest.raises(ValueError, match="X or Z"):
        ColorCodeCliffordExperiment(3, "CNOT", target_init="Y")
    with pytest.raises(ValueError, match="rounds"):
        ColorCodeSteaneExperiment(3, rounds=0)
    with pytest.raises(ValueError, match="distance"):
        ColorCodeSteaneExperiment(4)
