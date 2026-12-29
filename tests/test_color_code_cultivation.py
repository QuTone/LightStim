"""Check the physical schedule, stage decisions and signed live state."""

from hashlib import sha256

import numpy as np
import pytest

from lightstim.evaluation import (
    DeliveryContext, Evaluation, FramedPauli, LogicalIntent, verify_logical_intent,
)
from lightstim.protocols.color_code_cultivation import ColorCodeCultivationExperiment
from lightstim.simulation.simulator_backend import ClifftSampler

from .test_clifft_backend import clifft_python


def test_schedule_matches_noiseless_benchmark_through_last_flag():
    experiment = ColorCodeCultivationExperiment()
    assert experiment.gate == "T_DAG"
    ctx = experiment.build_delivery()
    proxy = experiment.build_proxy()
    assert ctx.data_qubits == tuple(range(7))
    assert len(ctx.checks) == 6
    assert (proxy.num_qubits, proxy.num_ticks, proxy.num_observables) == (15, 39, 0)
    assert [op.name for op in proxy if op.tag == "true-T"] == ["S_DAG", "S_DAG", "S"]

    # Independent fingerprint of Clifft's reference pinned in experiment.py.
    # Stop before the analysis T layer, remove annotations and noise including
    # M/MX error rates, retain all TICKs and use no trailing newline.
    coords = proxy.get_final_qubit_coordinates()
    ids = {str(q): str(i) for i, q in enumerate(sorted(coords, key=coords.__getitem__))}
    lines = []
    for line in ctx.prefix.splitlines():
        op, *targets = line.split()
        if op.startswith(("QUBIT_COORDS", "SHIFT_COORDS", "DETECTOR")):
            continue
        assert op in {"TICK", "RX", "R", "CX", "T_DAG", "T", "MX", "M"}
        lines.append(" ".join([op, *(ids[q] for q in targets)]))
    assert sha256("\n".join(lines).encode()).hexdigest() == (
        "7a49b5c318cd57598bb7a93e7dcac58f1588cd879dba4079d7359207024e9a00"
    )


def test_t_variant_conjugates_only_the_phase_gates():
    reference = ColorCodeCultivationExperiment().build_delivery()
    experiment = ColorCodeCultivationExperiment(gate="T")
    conjugated = experiment.build_delivery()
    expected = []
    for line in reference.prefix.splitlines():
        gate, space, targets = line.partition(" ")
        expected.append({"T": "T_DAG", "T_DAG": "T"}.get(gate, gate) + space + targets)
    assert conjugated.prefix.splitlines() == expected
    assert [op.name for op in experiment.build_proxy() if op.tag == "true-T"] == ["S", "S", "S_DAG"]
    assert conjugated.checks == reference.checks
    assert conjugated.data_qubits == reference.data_qubits
    assert conjugated.logical_xz == reference.logical_xz == (
        (FramedPauli("X0*X4*X6", ()), FramedPauli("Z0*Z4*Z6", ())),
    )
    assert conjugated.postselect == reference.postselect


def test_invalid_output_gate():
    with pytest.raises(ValueError, match="gate"):
        ColorCodeCultivationExperiment(gate="S")


@pytest.mark.parametrize("gate", ["T_DAG", "T"])
def test_tracker_covers_both_postselection_stages(gate):
    experiment = ColorCodeCultivationExperiment(gate=gate)
    proxy = experiment.build_proxy()
    task = Evaluation(proxy)
    index = task.inspect()
    assert [(b.tag, b.tick, b.available_measurements) for b in index.boundaries] == [
        ("injection", 24, 7), ("live-boundary", 38, 14),
    ]
    assert index.detector_groups == {
        "injection": tuple(range(7)), "double-check": tuple(range(7, 14)),
    }
    assert not proxy.reference_detector_and_observable_signs()[0].any()
    coverage = task.verify_completeness()
    assert coverage.num_detectors == coverage.detector_rank == coverage.determined_rank == 14
    assert experiment.build_delivery().postselect == tuple((r, 0) for r in index.detector_records)
    # Conditioning on the first seven checks leaves exactly the reference
    # constraints on the center measurement and the six flags.
    assert index.detector_records[:7] == tuple((i,) for i in range(7))
    assert tuple(tuple(i for i in row if i >= 7) for row in index.detector_records[7:]) == (
        (7,), (8,), (9,), (7, 10), (11,), (12,), (13,),
    )


@pytest.mark.usefixtures("clifft_python")
@pytest.mark.parametrize(("gate", "other", "raw_y"), [("T_DAG", "T", 1), ("T", "T_DAG", -1)])
def test_true_t_checks_and_physical_phase_direction(gate, other, raw_y):
    ctx = ColorCodeCultivationExperiment(gate=gate).build_delivery()
    # Bare physical axes, independently of the declared edge representatives.
    axes = ["*".join(f"{axis}{q}" for q in ctx.data_qubits) for axis in "XYZ"]
    with ClifftSampler(ctx.prefix + "EXP_VAL " + " ".join(axes), seed=17) as sampler:
        batch = sampler.sample_batch(16)
    assert batch.detectors.shape == (16, 14) and not batch.detectors.any()
    assert batch.measurements.shape == (16, 14) and not batch.measurements.any()
    assert batch.observables.shape == (16, 0)
    # i X^7 Z^7 = -Y^7, so the raw Y product has the opposite logical sign.
    np.testing.assert_allclose(batch.expectations, np.tile([1, raw_y, 0], (16, 1)) / np.sqrt(2), atol=1e-9)
    good = verify_logical_intent(ctx, LogicalIntent(gate), shots=16)
    assert good.status == "consistent" and good.accepted == 16
    bad = verify_logical_intent(ctx, LogicalIntent(other), shots=16)
    assert bad.status == "mismatch" and bad.mismatches == 16


@pytest.mark.usefixtures("clifft_python")
def test_center_readout_fault_rejects_and_late_data_fault_violates_code():
    ctx = ColorCodeCultivationExperiment().build_delivery()
    center = ctx.prefix.replace("MX 2\n", "Z 2\nMX 2\n")
    with ClifftSampler(center, seed=29) as sampler:
        batch = sampler.sample_batch(4)
    expected = np.zeros((4, 14), dtype=bool)
    expected[:, [7, 10]] = True
    np.testing.assert_array_equal(batch.detectors, expected)

    def verify(prefix):
        altered = DeliveryContext(
            prefix, data_qubits=ctx.data_qubits, checks=ctx.checks,
            logical_xz=ctx.logical_xz, postselect=ctx.postselect,
        )
        return verify_logical_intent(altered, LogicalIntent("T_DAG"), shots=4)

    rejected = verify(center)
    assert rejected.status == "inconclusive" and rejected.accepted == 0
    late = verify(ctx.prefix.replace("MX 12 11 8 7 10 13", "Z 0\nMX 12 11 8 7 10 13"))
    assert late.accepted == late.mismatches == 4 and "code check" in late.detail
