"""Terminal magic-state diagnostics, independent of the live acceptance rule."""

import numpy as np
import pytest
import stim

from lightstim.evaluation import DeliveryContext, FramedPauli, LogicalIntent
from lightstim.evaluation._magic_readout import magic_readout
from lightstim.protocols.color_code_cultivation import ColorCodeCultivationExperiment
from lightstim.protocols.pqrm_transversal_t import PQRMTransversalTExperiment
from lightstim.protocols.steane_t_teleportation import SteaneTTeleportationExperiment
from lightstim.simulation.simulator_backend import ClifftSampler

from .test_clifft_backend import clifft_python


def _probe(p):
    return "*".join(f"{'IXYZ'[p[q]]}{q}" for q in p.pauli_indices())


@pytest.mark.usefixtures("clifft_python")
@pytest.mark.parametrize("experiment,target", [
    (SteaneTTeleportationExperiment(), "T"),
    (PQRMTransversalTExperiment(), "T"),
    (PQRMTransversalTExperiment(gate="T_DAG"), "T_DAG"),
    (ColorCodeCultivationExperiment(), "T_DAG"),
    (ColorCodeCultivationExperiment(gate="T"), "T"),
])
def test_ideal_projection_matches_undeformed_logical_axes(experiment, target):
    ctx = experiment.build_delivery()
    proxy = experiment.build_proxy()
    suffix = magic_readout(ctx, target=target, ancilla=proxy.num_qubits)
    assert "MPP" not in suffix
    x, z = (stim.PauliString(row.pauli) for row in ctx.logical_xz[0])
    y = 1j * x * z
    probes = f"EXP_VAL {_probe(x)} {_probe(y)}\n"
    logical_z = "Z " + " ".join(map(str, z.pauli_indices())) + "\n"
    for fault, expected in [("", 0), (logical_z, 1)]:
        with ClifftSampler(ctx.prefix + fault + probes + suffix, seed=31) as sampler:
            batch = sampler.sample_batch(16)
        assert batch.detectors.shape == (16, proxy.num_detectors + len(ctx.checks))
        assert not batch.detectors.any()
        assert batch.observables.shape == (16, 1)
        assert (batch.observables == expected).all()
        means = batch.expectations.mean(axis=0) * [x.sign.real, y.sign.real]
        fidelity = LogicalIntent(target).fidelity(dict(zip("XY", means)))[0].fidelity
        assert 1 - batch.observables.mean() == pytest.approx(fidelity)


@pytest.mark.usefixtures("clifft_python")
def test_silent_checks_do_not_verify_the_target_phase():
    ctx = ColorCodeCultivationExperiment().build_delivery()
    opposite = magic_readout(ctx, target="T", ancilla=15)
    with ClifftSampler(ctx.prefix + opposite, seed=39) as sampler:
        batch = sampler.sample_batch(1024)
    assert not batch.detectors.any()
    assert batch.observables.mean() == pytest.approx(0.5, abs=0.08)


@pytest.mark.usefixtures("clifft_python")
@pytest.mark.parametrize("experiment", [
    ColorCodeCultivationExperiment(), PQRMTransversalTExperiment(),
])
def test_physical_error_after_delivery_only_changes_terminal_checks(experiment):
    ctx = experiment.build_delivery()
    proxy = experiment.build_proxy()
    suffix = magic_readout(ctx, target=experiment.gate, ancilla=proxy.num_qubits)
    with ClifftSampler(ctx.prefix + "Z 0\n" + suffix, seed=71) as sampler:
        batch = sampler.sample_batch(8)
    live = proxy.num_detectors
    assert not batch.detectors[:, :live].any()
    expected = [not stim.PauliString(row.pauli).commutes(stim.PauliString("Z0")) for row in ctx.checks]
    assert any(expected)
    np.testing.assert_array_equal(batch.detectors[:, live:], np.tile(expected, (8, 1)))


def _with_axes(ctx, x, z):
    return DeliveryContext(
        ctx.prefix, data_qubits=ctx.data_qubits, checks=ctx.checks, logical_xz=((x, z),),
        postselect=ctx.postselect,
    )


@pytest.mark.usefixtures("clifft_python")
def test_fixed_negative_axis_signs_change_the_projection():
    ctx = ColorCodeCultivationExperiment().build_delivery()
    (x, z), = ctx.logical_xz
    for x_sign, expected in [("", 0), ("-", 1)]:
        signed = _with_axes(ctx, FramedPauli(x_sign + x.pauli, ()), FramedPauli("-" + z.pauli, ()))
        suffix = magic_readout(signed, target="T", ancilla=15)
        with ClifftSampler(ctx.prefix + suffix, seed=9) as sampler:
            batch = sampler.sample_batch(8)
        assert (batch.observables == expected).all()


def test_reject_invalid_magic_readouts():
    ctx = ColorCodeCultivationExperiment().build_delivery()
    with pytest.raises(ValueError, match="target"):
        magic_readout(ctx, target="+Y", ancilla=15)
    with pytest.raises(ValueError, match="ancilla"):
        magic_readout(ctx, target="T", ancilla=0)
    with pytest.raises(TypeError, match="bool"):
        magic_readout(ctx, target="T", ancilla=15, recover=1)
    bell = SteaneTTeleportationExperiment(reference=True).build_delivery()
    with pytest.raises(ValueError, match="one live"):
        magic_readout(bell, target="T", ancilla=39)
    (x, z), = ctx.logical_xz
    for records in (None, (0,)):
        altered = _with_axes(ctx, FramedPauli(x.pauli, records), z)
        with pytest.raises(ValueError, match="record-independent"):
            magic_readout(altered, target="T", ancilla=15)
    with pytest.raises(ValueError, match="pure X"):
        magic_readout(_with_axes(ctx, z, x), target="T", ancilla=15)
