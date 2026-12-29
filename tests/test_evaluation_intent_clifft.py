"""Physical Clifford+T prefixes, conditional gates and signed delivery probes."""

import math

import numpy as np
import pytest
import stim

from examples.evaluation import true_t
from lightstim import Evaluation
from lightstim.evaluation import DeliveryContext, FramedPauli, LogicalIntent, verify_logical_intent
from lightstim.protocols.color_rzz_injection import ColorRZZInjectionExperiment
from lightstim.qec_code.color_code import to_clifft_text
from lightstim.simulation.simulator_backend import ClifftSampler

from .test_clifft_backend import clifft_python


pytestmark = [pytest.mark.smoke, pytest.mark.usefixtures("clifft_python")]


def _qubit(program, *, z=(), postselect=()):
    return DeliveryContext(
        program, data_qubits=(0,), checks=(), postselect=postselect,
        logical_xz=((FramedPauli("X0", ()), FramedPauli("Z0", z)),),
    )


@pytest.mark.parametrize("injection", ["unitary", "rzz"])
def test_physical_rotation_on_flagged_color_code(injection):
    proxy = ColorRZZInjectionExperiment(
        distance=3, rounds=2, injection=injection, flag=True, readout="none",
        post_select_mode="full_postselection", noise_model=None,
    ).build()
    # The published example validates the annotated schedule independently.
    _, rows = true_t.build()
    assert Evaluation(proxy).inspect().detector_records == rows
    assert proxy.num_measurements == 13 and not proxy.num_observables
    encoding = dict(
        data_qubits=tuple(range(7)),
        checks=tuple(FramedPauli(p, r) for p, r in zip(true_t.CHECKS, true_t.FRAME)),
        logical_xz=((FramedPauli(true_t.LOGICAL[0], ()), FramedPauli(true_t.LOGICAL[2], ())),),
        postselect=tuple((row, 0) for row in rows),
    )
    text = to_clifft_text(proxy, math.pi / 4)
    intent = LogicalIntent("T")
    ctx = DeliveryContext(text, **encoding)
    good = verify_logical_intent(ctx, intent, shots=32)
    assert good.status == "consistent" and good.accepted == 32
    wrong = verify_logical_intent(ctx, LogicalIntent("T_DAG"), shots=32)
    assert wrong.mismatches == 32 and "logical" in wrong.detail
    # Changing a gate on the actual physical path must be detected.
    inverse = DeliveryContext(to_clifft_text(proxy, -math.pi / 4), **encoding)
    assert verify_logical_intent(inverse, intent, shots=8).mismatches == 8
    assert verify_logical_intent(DeliveryContext(proxy, **encoding), intent).status == "inconclusive"

    if injection == "unitary":
        # Cross-check the independent fidelity calculation on the same schedule.
        for angle, fault, fidelity in [(math.pi / 4, "", 1), (-math.pi / 4, "", 0.5), (math.pi / 4, "Z 4", 0)]:
            physical = true_t.physical_program(proxy, angle, fault, "")
            with ClifftSampler(physical, seed=0) as sampler:
                score = true_t.score(sampler.sample_batch(16), rows)
            assert score["conditional_T_fidelity"] == pytest.approx(fidelity)
        for after, between, expected in [("Z 4", None, "mismatch"), (None, "Z 4", "inconclusive")]:
            altered = true_t.physical_program(proxy, math.pi / 4, after, between)
            report = verify_logical_intent(DeliveryContext(altered, **encoding), intent, shots=16)
            assert report.status == expected
            assert report.accepted == report.mismatches == (16 if after else 0)


def test_product_checks_individual_outputs_even_when_two_signs_cancel():
    intent = LogicalIntent({"product": ["+Y", "+Y", "T", "T"]})
    pairs = tuple((FramedPauli(f"X{q}", ()), FramedPauli(f"Z{q}", ())) for q in range(4))
    for fault in ("", "Z 2 3"):
        ctx = DeliveryContext(
            "RY 0 1\nRX 2 3\nT 2 3\n" + fault,
            data_qubits=tuple(range(4)), checks=(), logical_xz=pairs, postselect=(),
        )
        report = verify_logical_intent(ctx, intent, shots=4)
        assert report.accepted == 4
        assert report.mismatches == (4 if fault else 0)
        if fault:
            assert "logical output 2" in report.detail


def test_conditional_s_corrects_exactly_the_odd_branch():
    prefix = "RX 0 1\nT 1\nCX 0 1\nM 1\nEXP_VAL X0 Y0\n"
    feedback = "CS rec[-1] 0\n"
    intent = LogicalIntent("T")
    for count in (0, 1, 2):
        program = prefix + feedback * count
        # Keep the earlier probes. They record T or T_DAG before feedback.
        # Reproduce the verifier's physical stream independently of its helper.
        first_seed = int(np.random.SeedSequence(19).generate_state(1, dtype=np.uint64)[0])
        with ClifftSampler(program, seed=first_seed) as sampler:
            batch = sampler.sample_batch(128)
        odd = int(batch.measurements[:, 0].sum())
        assert 0 < odd < 128
        result = verify_logical_intent(_qubit(program), intent, shots=128, seed=19)
        assert result.accepted == 128
        assert result.mismatches == (0 if count == 1 else odd)
        for bit in (0, 1):
            ctx = _qubit(program, postselect=(((0,), bit),))
            branch = verify_logical_intent(ctx, intent, shots=128, seed=19)
            assert branch.accepted > 0
            assert branch.mismatches == (branch.accepted if bit and count != 1 else 0)


@pytest.mark.parametrize("backend", [stim.Circuit, str])
def test_same_record_corrects_z_in_both_backends(backend):
    ctx = _qubit(backend("H 1\nCX 1 0\nM 1"), z=(0,))
    assert verify_logical_intent(ctx, LogicalIntent("+Z"), shots=32).status == "consistent"
    assert verify_logical_intent(ctx, LogicalIntent("-Z"), shots=32).mismatches == 32


def test_clifft_record_count_includes_control_and_parity_results():
    # Input 01, then parity 1, then the two-bit identity table gives 01.
    program = """CONTROL_TABLE[id](0,1,2,3)
        R 0 1 2
        X 0 2
        M 1 2
        MPARITY rec[-2] rec[-1]
        MCONTROL[id](2) rec[-3] rec[-2]
    """
    ctx = _qubit(program, z=(4,), postselect=(((2, 3), 1),))
    assert verify_logical_intent(ctx, LogicalIntent("+Z"), shots=4).status == "consistent"
    with pytest.raises(ValueError, match="unavailable"):
        verify_logical_intent(_qubit(program, z=(5,)), LogicalIntent("+Z"), shots=2)


def test_invalid_clifft_programs_cannot_give_a_positive_result():
    target = LogicalIntent("+Z")
    for text in ("R 0\nM 0", "EXP_VAL Z0", "X_ERROR(0) 0", "R 0\nS[ENUM_T] 0", "R 0\nS[true-T] 0"):
        assert verify_logical_intent(_qubit(text), target, shots=2).status == "inconclusive"
    comment = _qubit("R 0\n# S[RZ_STANDIN] 0")
    assert verify_logical_intent(comment, target, shots=2).status == "consistent"
    for text in ("R 0\nZ_ERROR(0.1) 0", "R 0 1\nM(0.1) 1"):
        with pytest.raises(ValueError, match="noiseless"):
            verify_logical_intent(_qubit(text), target, shots=2)


def test_nonfinite_probe_is_a_backend_error(monkeypatch):
    original = ClifftSampler.sample_batch

    def invalid(self, shots):
        batch = original(self, shots)
        batch.expectations[0, -1] = np.nan
        return batch

    monkeypatch.setattr(ClifftSampler, "sample_batch", invalid)
    with pytest.raises(RuntimeError, match="expectation"):
        verify_logical_intent(_qubit("RX 0\nT 0"), LogicalIntent("T"), shots=2)


def test_adjacent_verification_seeds_do_not_reuse_trajectories(monkeypatch):
    from lightstim.protocols import SteaneTTeleportationExperiment

    delivery = SteaneTTeleportationExperiment().build_delivery()
    batches = []
    sample_batch = ClifftSampler.sample_batch

    def capture(sampler, shots):
        batch = sample_batch(sampler, shots)
        batches.append(batch.measurements.tobytes())
        return batch

    monkeypatch.setattr(ClifftSampler, "sample_batch", capture)

    def run(seed):
        batches.clear()
        result = verify_logical_intent(delivery, LogicalIntent("T"), shots=8192, seed=seed)
        assert result.status == "consistent" and result.accepted == 8192
        assert len(batches) == 2
        return tuple(batches)

    first = run(21)
    assert first == run(21)
    assert set(first).isdisjoint(run(22))
