"""Direction, syndrome coverage and live output of a PQRM magic state."""

import numpy as np
import pytest
import stim

from lightstim.evaluation import DeliveryContext, LogicalIntent, verify_logical_intent
from lightstim.protocols.pqrm_transversal_t import PQRMTransversalTExperiment
from lightstim.simulation.simulator_backend import ClifftSampler

from .test_clifft_backend import clifft_python


def test_invalid_settings():
    with pytest.raises(ValueError):
        PQRMTransversalTExperiment(gate="S")
    exp = PQRMTransversalTExperiment()
    with pytest.raises(ValueError):
        exp.build_readout("Z")
    with pytest.raises(ValueError):
        exp.build_readout("X", p=-0.1)


def test_phase_direction_from_code_words():
    ctx = PQRMTransversalTExperiment().build_delivery()
    assert len(ctx.data_qubits) == 15 and len(ctx.checks) == 14
    # Enumerate the two computational-basis cosets independently of Clifft.
    zero = {frozenset()}
    for row in ctx.checks:
        p = stim.PauliString(row.pauli)
        if all(p[q] == 1 for q in p.pauli_indices()):
            zero |= {word ^ frozenset(p.pauli_indices()) for word in zero}
    x, z = (stim.PauliString(row.pauli) for row in ctx.logical_xz[0])
    one = {word ^ frozenset(x.pauli_indices()) for word in zero}
    assert len(zero) == len(one) == 16
    assert {len(word) for word in zero} == {0, 8}
    assert {len(word) for word in one} == {7, 15}
    assert (1j * x * z).sign == -1


def test_no_extraction_or_proxy_confirmation():
    experiment = PQRMTransversalTExperiment()
    ctx = experiment.build_delivery()
    proxy = experiment.build_proxy()
    assert proxy.num_observables == proxy.num_measurements == proxy.num_detectors == 0
    assert proxy[-1].tag == "true-T"
    layer, = [op for op in proxy if op.tag == "true-T"]
    assert layer.name == "S_DAG" and tuple(q.value for q in layer.targets_copy()) == ctx.data_qubits
    substitute = DeliveryContext(
        proxy, data_qubits=ctx.data_qubits, checks=ctx.checks,
        logical_xz=ctx.logical_xz, postselect=(),
    )
    assert verify_logical_intent(substitute, LogicalIntent("T")).status == "inconclusive"


@pytest.mark.usefixtures("clifft_python")
@pytest.mark.parametrize("gate, physical, sign", [("T", "T_DAG", 1), ("T_DAG", "T", -1)])
def test_transversal_phase_on_encoded_plus(gate, physical, sign):
    ctx = PQRMTransversalTExperiment(gate=gate).build_delivery()
    assert ctx.postselect == ()
    assert f"{physical} {' '.join(map(str, ctx.data_qubits))}" in ctx.prefix.splitlines()
    # The all-qubit representatives give Y_L = i X^15 Z^15 = -Y^15.
    axes = ["*".join(f"{axis}{q}" for q in ctx.data_qubits) for axis in "XYZ"]
    with ClifftSampler(ctx.prefix + "EXP_VAL " + " ".join(axes), seed=17) as sampler:
        batch = sampler.sample_batch(16)
    assert batch.detectors.shape == (16, 0)
    assert batch.observables.shape == (16, 0)
    expected = np.array([1, -sign, 0]) / np.sqrt(2)
    np.testing.assert_allclose(batch.expectations, np.tile(expected, (16, 1)), atol=1e-9)

    # Verification also checks all fourteen stabilizers on every trajectory.
    good = verify_logical_intent(ctx, LogicalIntent(gate), shots=16)
    bad = verify_logical_intent(ctx, LogicalIntent(physical), shots=16)
    assert good.status == "consistent" and good.accepted == 16
    assert bad.status == "mismatch" and bad.mismatches == 16 and "logical" in bad.detail


@pytest.mark.parametrize("basis,sign", [("X", 1), ("Y", -1)])
def test_direct_readout_distance_and_direction(basis, sign, clifft_python):
    from itertools import combinations

    text = PQRMTransversalTExperiment().build_readout(basis, p=0.01)
    assert text.count("DEPOLARIZE1") == 1
    assert "ERROR" not in text and "DEPOLARIZE2" not in text and "MPP" not in text
    assert text.index("T_DAG ") < text.index("DEPOLARIZE1") < text.index("EXP_VAL")
    readout = stim.Circuit(text.split("EXP_VAL")[1].split("\n", 1)[1])
    assert readout.num_measurements == 15 and readout[1].name == "M" + basis
    # All singles have different, nonzero syndromes. All pairs are detected.
    # The 35 silent triples reverse the total parity.
    columns = [0] * 15
    for i, row in enumerate(op for op in readout if op.name == "DETECTOR"):
        assert len(row.targets_copy()) == 8
        for bit in row.targets_copy():
            columns[bit.value] |= 1 << i
    assert sorted(columns) == list(range(1, 16))
    assert sum(a ^ b ^ c == 0 for a, b, c in combinations(columns, 3)) == 35
    with ClifftSampler(text, seed=42) as sampler:
        batch = sampler.sample_batch(65536)
    assert batch.detectors.shape == (65536, 4)
    flag = batch.detectors.any(axis=1)
    np.testing.assert_array_equal(batch.observables[:, 0], batch.measurements.sum(axis=1) % 2)
    np.testing.assert_allclose(abs(batch.expectations[:, 0]), 1 / np.sqrt(2), atol=1e-9)
    wrong = (sign * batch.expectations[:, 0] < 0) ^ flag
    lam = 1 - 4 * 0.01 / 3
    theory = (1 - (15*lam**7 - 7*lam**15)/8) / 2
    assert abs(wrong.mean() - theory) < 6 * (theory / len(wrong))**0.5
    negative = batch.observables[:, 0] ^ flag ^ (sign < 0)
    assert abs(negative.mean() - (1 - (1 - 2 * theory) / np.sqrt(2)) / 2) < 0.01
