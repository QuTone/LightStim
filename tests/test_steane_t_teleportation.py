"""Steane teleportation on ideal blocks, with isolated readout errors."""

from itertools import product

import numpy as np
import pytest

from lightstim.evaluation import DeliveryContext, Evaluation, LogicalIntent, verify_logical_intent
from lightstim.protocols.steane_t_teleportation import SteaneTTeleportationExperiment
from lightstim.simulation.simulator_backend import ClifftSampler

from .test_clifft_backend import clifft_python


# Independent Z checks in the selected 6.6.6 patch's readout order.
CHECKS = ((0, 1, 2, 4), (1, 2, 3, 5), (2, 4, 5, 6))


def _syndrome(bits):
    return tuple(sum(bits[i] for i in row) % 2 for row in CHECKS)


def test_tracker_and_feedback_table_cover_the_readout_space():
    exp = SteaneTTeleportationExperiment()
    proxy = exp.build_proxy()
    assert proxy.num_measurements == 7 and proxy.num_observables == 0
    assert proxy.num_detectors == proxy.count_determined_measurements() == 3
    assert Evaluation(proxy).inspect().detector_records == CHECKS
    assert str(proxy).count("S[true-T]") == 1
    context = exp.build_delivery()
    assert context.prefix.count("\nT ") == 1 and "true-T" not in context.prefix
    assert context.postselect == () and context.outputs == (("data", 0),)
    table = context.prefix.split("CONTROL_TABLE[steane](")[1].split(")")[0]
    entries = [int(x) for x in table.split(",")]
    assert entries == [0, 1, 1, 1, 1, 1, 1, 1]

    def decision(bits):
        s0, s1, s2 = _syndrome(bits)
        return (sum(bits) % 2) ^ entries[4 * s0 + 2 * s1 + s2]

    valid = [bits for bits in product((0, 1), repeat=7) if not any(_syndrome(bits))]
    assert len(valid) == 16
    seen = set()
    for bits in valid:
        # A weight-three representative predicts the same logical bit on codewords.
        branch = bits[0] ^ bits[4] ^ bits[6]
        assert decision(bits) == branch
        seen.add(bits)
        for i in range(7):
            changed = tuple(v ^ (i == j) for j, v in enumerate(bits))
            assert decision(changed) == branch
            seen.add(changed)
    assert len(seen) == 128


@pytest.mark.parametrize("feedback", ["lookup", "parity", "none"])
def test_physical_feedback_and_single_readout_flips(clifft_python, feedback):
    context = SteaneTTeleportationExperiment(feedback=feedback).build_delivery()
    readout = "M 13 14 15 16 17 18 19"
    assert readout in context.prefix
    for error in [None] + ([] if feedback == "none" else list(range(7))):
        # Flip a single classical result while leaving the physical projection intact.
        lines = [f"M(1) {13+i}" if i == error else f"M {13+i}" for i in range(7)]
        text = context.prefix.replace(readout, "\n".join(lines))
        text += "EXP_VAL X0*X4*X6 Y0*Y4*Y6\n"
        with ClifftSampler(text, seed=19) as sampler:
            batch = sampler.sample_batch(256)
        raw = batch.measurements[:, :7]
        original = raw.copy()
        if error is not None:
            original[:, error] ^= 1
        assert len(np.unique(original, axis=0)) == 16
        assert not any(any(_syndrome(row)) for row in original)
        np.testing.assert_array_equal(batch.detectors, [_syndrome(row) for row in raw])
        branch = original[:, 0] ^ original[:, 4] ^ original[:, 6]
        if feedback == "lookup":
            assert batch.measurements.shape == (256, 12)
            np.testing.assert_array_equal(batch.measurements[:, 7:10], batch.detectors)
            assert np.all(batch.measurements[:, 10] == (error is not None))
            np.testing.assert_array_equal(batch.measurements[:, 11], branch)
        elif feedback == "parity":
            np.testing.assert_array_equal(batch.measurements[:, 7], branch ^ (error is not None))
        # The correction changes the phase by pi/2 on each triggered shot.
        # On this support Y_L = i X_L Z_L = -YYY.
        corrected = 0 if feedback == "none" else batch.measurements[:, -1]
        angle = np.where(branch, -np.pi / 4, np.pi / 4) + corrected * np.pi / 2
        expected = np.column_stack((np.cos(angle), -np.sin(angle)))
        np.testing.assert_allclose(batch.expectations, expected, atol=1e-10, rtol=0)


@pytest.mark.parametrize("reference", [False, True])
def test_intent_and_reference_detect_logical_faults(clifft_python, reference):
    intent = LogicalIntent({"product": ["T", "+Z"]} if reference else "T")
    ctx = SteaneTTeleportationExperiment(reference=reference).build_delivery()
    assert len(ctx.checks) == (12 if reference else 6)
    report = verify_logical_intent(ctx, intent, shots=32)
    assert report.status == "consistent" and report.accepted == 32
    omitted = SteaneTTeleportationExperiment(feedback="none", reference=reference).build_delivery()
    report = verify_logical_intent(omitted, intent, shots=64, seed=19)
    assert report.status == "mismatch" and 0 < report.mismatches < report.accepted

    # A logical X on the input is invisible for |+> but changes a Bell pair.
    gate = "CX 0 13 "
    assert ctx.prefix.count(gate) == 1
    altered = DeliveryContext(
        ctx.prefix.replace(gate, "X 0 4 6\n" + gate),
        checks=ctx.checks, data_qubits=ctx.data_qubits, logical_xz=ctx.logical_xz,
        postselect=ctx.postselect, outputs=ctx.outputs,
    )
    report = verify_logical_intent(altered, intent, shots=32)
    assert report.accepted == 32 and report.mismatches == (32 if reference else 0)
