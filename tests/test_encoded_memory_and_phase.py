"""Signed logical readout and detector coverage for single-patch experiments."""

import pytest

from lightstim.noise.config import NoiseConfig
from lightstim.protocols.fold_transversal import build_s_oneway_circuit
from lightstim.protocols.pqrm_memory import PQRMMemoryExperiment

from .tracker_test_utils import _annotations, _basis, _contains, _mask


def _check_readout(circuit, logical, negative):
    circuit.detector_error_model()
    clean = circuit.without_noise()
    _, checks, observables = _annotations(clean)
    assert len(observables) == 1
    assert len(_basis(checks + observables)) == len(checks) + 1
    assert len(checks) + 1 == clean.count_determined_measurements()
    assert _contains(_basis(checks), logical ^ observables[0])
    # A detector sampler subtracts the reference sign, so test it separately.
    reference = int.from_bytes(clean.reference_sample(bit_packed=True), "little")
    assert (reference & logical).bit_count() % 2 == negative
    assert (reference & observables[0]).bit_count() % 2 == negative
    assert not clean.compile_detector_sampler(seed=7).sample(32, append_observables=True).any()


@pytest.mark.parametrize("m", [4, 5, 6])
@pytest.mark.parametrize("basis", ["X", "Y", "Z"])
def test_encoded_pqrm_memory(m, basis):
    exp = PQRMMemoryExperiment(m, basis=basis, rounds=2, patch_name="block")
    circuit = exp.build()
    n = (1 << m) - 1
    assert len(exp.system.data_indices) == n
    assert circuit.num_measurements == 2 * (n - 1 - m) + n
    # All-data X and Z represent the logical Paulis. Since n = 3 mod 4,
    # i X_L Z_L equals minus the product of all physical Y measurements.
    logical = _mask(range(circuit.num_measurements - n, circuit.num_measurements))
    _check_readout(circuit, logical, negative=basis == "Y")


def test_pqrm_noise_reuses_encoded_builder():
    noise = NoiseConfig(p_2q=0.001)
    exp = PQRMMemoryExperiment(4, rounds=1, noise_params=noise)
    noisy = exp.build()
    assert any(op.name == "DEPOLARIZE2" for op in noisy.flattened())
    assert noisy.without_noise() == exp.builder.to_stim_circuit()


@pytest.mark.parametrize("rotated", [False, True])
@pytest.mark.parametrize("gate", ["S", "S_DAG"])
def test_oneway_phase(rotated, gate):
    noise = NoiseConfig(p_1q=0.001, p_2q=0.002, p_meas=0.003, p_idle=0.004)
    circuit = build_s_oneway_circuit(3, gate=gate, rotated=rotated, noise_params=noise)
    ops = circuit.flattened()
    boundary = next(i for i, op in enumerate(ops) if op.tag == "noiseless")
    assert any(op.name == "DEPOLARIZE2" for op in ops[:boundary])
    assert ops[boundary:] == ops[boundary:].without_noise()

    # The vertical string on the left edge measures logical X after the ideal S†.
    coords = circuit.get_final_qubit_coordinates()
    readout = [op for op in ops if op.name == "MX"][-1]
    first = circuit.num_measurements - readout.num_measurements
    edge = [
        first + i for i, t in enumerate(readout.targets_copy())
        if coords[t.value][0] == int(rotated)
    ]
    assert len(edge) == 3
    _check_readout(circuit, _mask(edge), negative=gate == "S_DAG")


def test_invalid_settings():
    with pytest.raises(ValueError, match="m must"):
        PQRMMemoryExperiment(3)
    with pytest.raises(ValueError, match="rounds"):
        PQRMMemoryExperiment(4, rounds=0)
    with pytest.raises(ValueError, match="basis"):
        PQRMMemoryExperiment(4, basis="I")
    with pytest.raises(ValueError, match="patch_name"):
        PQRMMemoryExperiment(4, patch_name="")
    with pytest.raises(ValueError, match="gate"):
        build_s_oneway_circuit(3, gate="H")
