"""Ideal terminal recovery uses only the newly measured code checks."""

import numpy as np
import pytest
import stim

from lightstim.evaluation import DeliveryContext, FramedPauli
from lightstim.evaluation._magic_readout import magic_readout
from lightstim.evaluation._magic_recovery import _corrections, css_recovery
from lightstim.protocols.color_code_cultivation import ColorCodeCultivationExperiment
from lightstim.protocols.pqrm_transversal_t import PQRMTransversalTExperiment
from lightstim.protocols.steane_t_teleportation import SteaneTTeleportationExperiment
from lightstim.simulation.simulator_backend import ClifftSampler

from .test_clifft_backend import clifft_python


CASES = [
    (ColorCodeCultivationExperiment(), "T_DAG"),
    (SteaneTTeleportationExperiment(), "T"),
    (PQRMTransversalTExperiment(), "T"),
]


@pytest.mark.parametrize("experiment", [e for e, _ in CASES])
def test_table_corrects_every_single_site_and_respects_data_order(experiment):
    ctx = experiment.build_delivery()
    for axis in (1, 3):
        paulis = [stim.PauliString(row.pauli) for row in ctx.checks]
        checks = [p.pauli_indices() for p in paulis if p[p.pauli_indices()[0]] == axis]
        data = ctx.data_qubits
        table = _corrections(data, checks)
        assert table[0] == 0
        for i, q in enumerate(data):
            syndrome = int("".join(str(int(q in row)) for row in checks), 2)
            assert table[syndrome] == 1 << (len(data) - i - 1)
        if len(checks) == 10:
            # PQRM has a weight-four tie between these two data supports.
            for order, choice in [(data, {0, 1, 3, 7}), (data[::-1], {6, 10, 12, 13})]:
                syndrome = int("".join(str(len(choice.intersection(row)) % 2) for row in checks), 2)
                mask = _corrections(order, checks)[syndrome]
                chosen = {q for i, q in enumerate(order) if mask & (1 << (len(order) - i - 1))}
                assert chosen == choice


@pytest.mark.parametrize("experiment,target", CASES)
def test_physical_recovery_corrects_single_qubit_and_preserves_logical_fault(
    experiment, target, clifft_python,
):
    ctx = experiment.build_delivery()
    suffix = magic_readout(ctx, target=target, ancilla=experiment.build_proxy().num_qubits, recover=True)
    z = stim.PauliString(ctx.logical_xz[0][1].pauli)
    logical_z = "Z " + " ".join(map(str, z.pauli_indices())) + "\n"
    for fault in ("X_ERROR(0.5) 0\nZ_ERROR(0.5) 0\n", logical_z):
        with ClifftSampler(ctx.prefix + fault + suffix, seed=1919, python_executable=clifft_python) as s:
            batch = s.sample_batch(128)
        checks = batch.detectors[:, -len(ctx.checks):]
        if fault == logical_z:
            assert not checks.any() and batch.observables.all()
        else:
            # I, X, Y and Z all occurred, and all yield the requested state.
            assert len(np.unique(checks, axis=0)) == 4 and not batch.observables.any()


def test_recovery_rejects_unsupported_or_dependent_checks():
    ctx = ColorCodeCultivationExperiment().build_delivery()

    def with_first(check):
        return DeliveryContext(
            ctx.prefix, data_qubits=ctx.data_qubits, logical_xz=ctx.logical_xz,
            checks=(check, *ctx.checks[1:]), postselect=ctx.postselect,
        )

    for invalid in (
        FramedPauli("-" + ctx.checks[0].pauli, ()),
        FramedPauli(ctx.checks[0].pauli, (0,)),
        ctx.checks[1],
    ):
        with pytest.raises(ValueError):
            css_recovery(with_first(invalid))
    with pytest.raises(ValueError, match="one seven- or fifteen-qubit"):
        css_recovery(SteaneTTeleportationExperiment(reference=True).build_delivery())
