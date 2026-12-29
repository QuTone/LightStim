"""Check the ideal state of an explicitly declared delivery."""

import pytest
import stim

from lightstim.evaluation import DeliveryContext, FramedPauli, LogicalIntent, verify_logical_intent
pytestmark = pytest.mark.smoke


def _qubit(program, *, x=(), z=(), postselect=()):
    return DeliveryContext(
        stim.Circuit(program), data_qubits=(0,), checks=(), postselect=postselect,
        logical_xz=((FramedPauli("X0", x), FramedPauli("Z0", z)),),
    )


def test_same_shot_frame_selection_and_feedback():
    # Measure one half of a Bell pair, leaving |m> on output 0.
    program = "H 1\nCX 1 0\nM 1"
    intent = LogicalIntent("+Z")

    def check(*args, **kwargs):
        return verify_logical_intent(_qubit(*args, **kwargs), intent, shots=64, seed=24)

    raw = check(program)
    assert raw.status == "mismatch" and 0 < raw.mismatches < raw.accepted == 64
    assert raw == check(program)
    kept = check(program, postselect=(((0,), 0),))
    assert kept.status == "consistent" and kept.accepted == 64 - raw.mismatches
    opposite = check(program, postselect=(((0,), 1),))
    assert opposite.mismatches == opposite.accepted == raw.mismatches
    assert check(program, z=(0,)).status == "consistent"
    executed = program + "\nCX rec[-1] 0"
    assert check(executed).status == "consistent"
    assert check(executed, z=(0,)).mismatches == raw.mismatches


def test_pauli_phase_and_xor_cancellation():
    # Both frame signs flip. Y = iXZ retains its positive sign.
    ctx = _qubit("RY 0\nMPAD 1", x=(0,), z=(0,))
    assert verify_logical_intent(ctx, LogicalIntent("+Y"), shots=2).status == "consistent"
    assert verify_logical_intent(ctx, LogicalIntent("-Y"), shots=2).mismatches == 2
    assert verify_logical_intent(ctx, LogicalIntent("T"), shots=2).status == "mismatch"


def test_signed_generator_in_a_signed_logical_basis():
    ctx = DeliveryContext(
        stim.Circuit("RY 0"), data_qubits=(0,), checks=(), postselect=(),
        logical_xz=((FramedPauli("-X0", ()), FramedPauli("Z0", ())),),
    )
    # A change of sign of X also changes the convention for Y.
    for word, expected in [("-Y", "consistent"), ("+Y", "mismatch")]:
        intent = LogicalIntent({"stabilizers": [word]})
        assert verify_logical_intent(ctx, intent, shots=2).status == expected


def test_no_target_unknown_frame_and_no_survivors():
    ctx = _qubit("R 0", x=None)
    assert verify_logical_intent(ctx, None).status == "skipped"
    assert verify_logical_intent(ctx, LogicalIntent("+Z"), shots=2).status == "consistent"
    for missing in (None, ctx, _qubit("R 0", postselect=None)):
        report = verify_logical_intent(missing, LogicalIntent("+X"))
        assert report.status == "inconclusive" and report.shots == 0 and report.detail
    never = _qubit("R 0\nMPAD 0", postselect=(((0,), 1),))
    report = verify_logical_intent(never, LogicalIntent("+Z"), shots=4)
    assert report.status == "inconclusive" and report.shots == 4 and report.accepted == 0


@pytest.mark.parametrize("program", ["R 0\nM 0", "M 0\nI 0", "QUBIT_COORDS(0,0) 0", "MPAD 0",
                                     "R 0\nS[RZ_STANDIN] 0"])
def test_unsupported_or_retired_output_cannot_pass_even_if_z_would_be_positive(program):
    assert verify_logical_intent(_qubit(program), LogicalIntent("+Z")).status == "inconclusive"


def test_cut_and_signed_code_check_precede_logical_scoring():
    circuit = stim.Circuit("R 0 1\nX 1\nX_ERROR(1) 0\nTICK[out]\nM 0 1")
    original = circuit.copy()
    encoding = dict(data_qubits=(0, 1), logical_xz=((FramedPauli("X0*X1", ()), FramedPauli("Z0", ())),),
                    postselect=())
    intent = LogicalIntent("+Z", delivery_tick="out")
    for check, status in [("-Z0*Z1", "consistent"), ("Z0*Z1", "mismatch")]:
        context = DeliveryContext.from_stim(circuit, delivery_tick="out",
                                            checks=(FramedPauli(check, ()),), **encoding)
        report = verify_logical_intent(context, intent, shots=3)
        assert report.status == status
        if status == "mismatch":
            assert report.first_mismatch_shot == 0 and "code check" in report.detail
            assert report.accepted == report.mismatches == 3
    with pytest.raises(ValueError, match="delivery_tick"):
        verify_logical_intent(context, LogicalIntent("+Z", delivery_tick="other"))
    assert circuit == original


def test_delivery_tick_can_be_given_by_index_and_unique_tag():
    circuit = stim.Circuit("R 0\nREPEAT 2 {\nTICK[round]\n}\nTICK[out]\nM 0")
    encoding = dict(data_qubits=(0,), checks=(), postselect=(),
                    logical_xz=((FramedPauli("X0", ()), FramedPauli("Z0", ())),))
    for cut, alias in [(2, "out"), ("out", 2), (0, 0)]:
        ctx = DeliveryContext.from_stim(circuit, delivery_tick=cut, **encoding)
        intent = LogicalIntent("+Z", delivery_tick=alias)
        assert verify_logical_intent(ctx, intent, shots=2).status == "consistent"
        for other in (1, "round"):
            with pytest.raises(ValueError, match="delivery_tick"):
                verify_logical_intent(ctx, LogicalIntent("+Z", delivery_tick=other))


def test_sparse_qubit_ids_are_checked_before_allocating_a_tableau(monkeypatch):
    monkeypatch.setattr(stim, "TableauSimulator", lambda **kw: pytest.fail("allocated tableau"))
    with pytest.raises(ValueError, match="tableau"):
        verify_logical_intent(_qubit("R 0 80000"), LogicalIntent("+Z"), shots=1)
    # The physical support is just qubit 0, but the probe spans 80001 qubits.
    padded = DeliveryContext(
        stim.Circuit("R 0"), data_qubits=(0,), checks=(), postselect=(),
        logical_xz=((FramedPauli("X0", ()), FramedPauli("Z0*I80000", ())),),
    )
    with pytest.raises(ValueError, match="tableau"):
        verify_logical_intent(padded, LogicalIntent("+Z"), shots=1)


def test_reject_invalid_record_indices_and_invalid_codes():
    for ctx in (_qubit("R 0", x=(0,)), _qubit("R 0", postselect=(((0,), 1),))):
        with pytest.raises(ValueError, match="record unavailable"):
            verify_logical_intent(ctx, LogicalIntent("+Z"))
    x, z = FramedPauli("X0", ()), FramedPauli("Z0", ())
    for data, checks, pair in (
        ((0,), (), (z, z)), ((0,), (), (x, FramedPauli("Z1", ()))),
        ((0, 1), (), (x, z)), ((0, 1), (x, z), (x, z)), ((0, 1), (z,), (x, z)),
    ):
        context = DeliveryContext(stim.Circuit("R 0 1"), data_qubits=data, checks=checks,
                                  logical_xz=(pair,), postselect=())
        with pytest.raises(ValueError):
            verify_logical_intent(context, LogicalIntent("+Z"))


@pytest.mark.parametrize("gate, target", [("S", "+Y"), ("S_DAG", "-Y")])
@pytest.mark.parametrize("tag", ["true-T", "ENUM_T", "ENUM_T_DAG", "RZ_STANDIN"])
def test_drawing_a_phase_cannot_certify_its_clifford_substitute(gate, target, tag):
    program = f"RX 0\n{gate}[{tag}] 0"
    for prefix in (stim.Circuit(program), program):
        context = DeliveryContext(
            prefix, data_qubits=(0,), checks=(), postselect=(),
            logical_xz=((FramedPauli("X0", ()), FramedPauli("Z0", ())),),
        )
        result = verify_logical_intent(context, LogicalIntent(target), shots=2)
        assert result.status == "inconclusive"


def test_placeholder_expectation_is_not_a_projective_measurement():
    ctx = _qubit("R 0\nMPP[ENUM_EXP_VAL] X0", x=(0,))
    assert verify_logical_intent(ctx, LogicalIntent("+X"), shots=2).status == "inconclusive"
    assert verify_logical_intent(_qubit("R 0\nTICK[ENUM_T]"), LogicalIntent("+Z"), shots=2).status == "consistent"


def test_repeated_qubit_in_joint_measurement_is_invalid():
    # Stim versions differ on whether they reject this when parsing.
    with pytest.raises(ValueError):
        verify_logical_intent(_qubit("R 0\nMXX 0 !0"), LogicalIntent("+Z"), shots=2)
