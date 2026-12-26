"""Independent rank and logical sign checks for three-patch experiments."""

import numpy as np
import pytest
import stim

from lightstim import Evaluation
from lightstim.noise.config import NoiseConfig
from lightstim.protocols.three_patch import ThreePatchExperiment
from lightstim.utils.linear_algebra import row_echelon


def _conjugate_string(system, name, basis):
    # On both lattices a horizontal logical Z reverses an X eigenvalue,
    # and a vertical logical X reverses a Z eigenvalue.
    data = [q for q in system.data_indices if system.index_to_owner_map[q] == name]
    axis = 1 if basis == "X" else 0
    edge = min(system.qubit_coords[q][axis] for q in data)
    return [q for q in data if system.qubit_coords[q][axis] == edge]


@pytest.mark.smoke
@pytest.mark.parametrize("rotated", [True, False])
@pytest.mark.parametrize("basis", ["X", "Z"])
@pytest.mark.parametrize("protocol,scheme", [
    ("ghz", "tg"), ("ghz", "ls_zz"),
    ("bell_teleportation", "tg"), ("bell_teleportation", "ls_zz"),
    ("bell_teleportation", "ls_xx"),
])
def test_three_patch_logical_parities(rotated, basis, protocol, scheme):
    experiment = ThreePatchExperiment(
        3, protocol=protocol, scheme=scheme, rotated=rotated,
        basis=basis, rounds=2, noise_params=NoiseConfig(p_2q=0.001),
    )
    noisy = experiment.build()
    assert noisy.detector_error_model().num_errors > 0
    report = Evaluation(noisy).verify_classification(experiment)
    assert report.complete, report.detail
    circuit = noisy.without_noise()
    assert circuit.num_observables == (2 if protocol == "ghz" and basis == "Z" else 1)
    assert not circuit.compile_detector_sampler(seed=14).sample(32, append_observables=True).any()

    # Each column is the raw measurement parity of a detector or observable.
    rows = circuit.compile_m2d_converter(skip_reference_sample=True).convert(
        measurements=np.eye(circuit.num_measurements, dtype=bool), append_observables=True,
    ).astype(np.uint8)
    assert row_echelon(rows.T)[1] == rows.shape[1] == circuit.count_determined_measurements()
    assert not ((circuit.reference_sample() @ rows) % 2).any()

    last = {}
    n = 0
    for op in circuit.flattened():
        if op.name in ("M", "MX"):
            for i, target in enumerate(op.targets_copy()):
                last[target.value] = n + i
        n += op.num_measurements

    def flip_readout(name):
        string = _conjugate_string(experiment.system, name, basis)
        assert len(string) == 3
        parity = rows[[last[q] for q in string]].sum(axis=0) % 2
        assert not parity[:circuit.num_detectors].any()
        return parity[circuit.num_detectors:]

    if protocol == "ghz":
        # XXX changes sign for any single flip. Two independent ZZ
        # parities distinguish all three single flips up to a global flip.
        flips = [tuple(flip_readout(f"patch{i}")) for i in (1, 2, 3)]
        assert set(flips) == ({(1,)} if basis == "X" else {(1, 0), (0, 1), (1, 1)})
    else:
        # Opposite input and output eigenvalues must each reverse L0 alone.
        assert flip_readout("patch3").tolist() == [1]
        split = next(i for i, op in enumerate(circuit) if op.name == "TICK")
        sim = stim.TableauSimulator(seed=11)
        sim.do(circuit[:split])
        flip = sim.z if basis == "X" else sim.x
        flip(*_conjugate_string(experiment.system, "patch1", basis))
        sim.do(circuit[split:])
        parity = (np.asarray(sim.current_measurement_record()) @ rows) % 2
        assert np.flatnonzero(parity).tolist() == [circuit.num_detectors]


@pytest.mark.parametrize("change", [
    dict(distance=4), dict(rounds=0), dict(protocol="invalid"), dict(rotated="False"),
    dict(scheme="ls_xx"), dict(scheme="ls_yy"), dict(basis="Y"),
])
def test_three_patch_rejects_invalid_settings(change):
    with pytest.raises(ValueError):
        ThreePatchExperiment(**{"distance": 3, "protocol": "ghz", **change})
