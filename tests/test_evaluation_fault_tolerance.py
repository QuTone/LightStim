"""Interpretation of physical witnesses, including empty and truncated searches."""

import math

import pytest
import stim

from lightstim import Evaluation
from lightstim.analysis.faults import FaultEnumerator, QuantumLimits
from lightstim.evaluation import GapRejection, verify_fault_tolerance
from lightstim.simulation.decoder_backend import DecoderConfig


pytestmark = pytest.mark.smoke


@pytest.mark.parametrize("requested, resolved", [
    ("auto", "clifford"), ("clifford", "clifford"), ("born", "born"),
])
def test_fault_backend_and_decoder_are_independent(requested, resolved):
    # Two adjacent readout flips have the syndrome of the remaining
    # single flip and the opposite L0. The ideal L0 reference is negative.
    task = Evaluation(stim.Circuit("""
        X 0
        M(.1) 0 1 2
        DETECTOR rec[-3] rec[-2]
        DETECTOR rec[-2] rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-3]
    """), required_fault_distance=3)
    quiet = task.fault_distance(max_order=3, backend=requested)
    raw = task.verify_fault_tolerance(max_order=3, backend=requested, decoder=None)
    decoded = task.verify_fault_tolerance(max_order=3, backend=requested, decoder="pymatching")
    for report in (quiet, raw, decoded):
        assert report.enumeration.backend == resolved
        assert report.checked_through == 3
    assert quiet.minimum_order == 3 and quiet.distance_verdict == "met"
    assert quiet.first_failure.faults == ((0, 0), (1, 0), (2, 0))
    assert raw.first_failure.faults == ((0, 0),)
    assert decoded.minimum_order == 2
    assert raw.enumeration.conditional_loss == pytest.approx(.1)
    assert decoded.enumeration.conditional_loss == pytest.approx(3 * .1**2 * .9 + .1**3)


def test_auto_propagates_t_and_decoder_uses_only_the_observed_bit():
    # Interface check with L0 equal to D0. The ideal T and inverse cancel.
    # An X between them gives either readout with equal probability.
    text = """
        H 0
        T 0
        X_ERROR(.02) 0
        T_DAG 0
        H 0
        M 0
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """
    experiment = FaultEnumerator(text)
    assert experiment.backend == "born"
    assert experiment.evaluate(((0, 0),)).accepted_loss == pytest.approx(.5)
    assert experiment.enumerate(max_order=1).conditional_loss == pytest.approx(.01)
    decoder = DecoderConfig("pymatching")
    with pytest.raises(ValueError, match="decoder_model"):
        FaultEnumerator(text, decoder_config=decoder)
    decoded = FaultEnumerator(
        text, decoder_config=decoder, decoder_model=stim.DetectorErrorModel("error(.01) D0 L0"),
    )
    assert decoded.backend == "born"
    assert decoded.enumerate(max_order=1).conditional_loss == pytest.approx(0)
    with pytest.raises(ValueError, match="Born"):
        FaultEnumerator(text, backend="clifford")


def test_backend_cannot_relax_the_deterministic_distance_contract():
    circuit = stim.Circuit("H 0\nM(.05) 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
    for backend in ("auto", "clifford", "born"):
        with pytest.raises(ValueError, match="deterministic"):
            Evaluation(circuit).fault_distance(max_order=1, backend=backend)
    empty = Evaluation(stim.Circuit())
    for check in (empty.fault_distance, empty.verify_fault_tolerance):
        with pytest.raises(ValueError, match="backend"):
            check(max_order=1, backend="unknown")


def test_signed_targets_and_failure_predicate():
    circuit = stim.Circuit("""
        X 0
        X_ERROR(.1) 0
        M 0
        OBSERVABLE_INCLUDE[post-select](0) rec[-1]
        OBSERVABLE_INCLUDE(2) rec[-1]
    """)
    ev = Evaluation(circuit)
    # The tag filters out the only harmful configuration for this policy.
    with pytest.warns(UserWarning, match="filters target observables"):
        policy = ev.verify_fault_tolerance(max_order=2, decoder=None)
    assert policy.verification.observable_references == {0: True, 2: True}
    assert policy.status == "passed_through_order"
    assert policy.checked_through == 1 and policy.lower_bound == 2
    assert policy.minimum_order is policy.first_failure is None
    assert policy.enumeration.acceptance_bounds == pytest.approx((.9, .9))

    # Both raw bits flip. Only the "any" predicate detects the joint error.
    raw = ev.fault_distance(max_order=1, witness_limit=0)
    assert raw.source_sha256 == policy.verification.source_sha256
    assert raw.target_observables == (0, 2) and raw.observable_failure_mode == "any"
    assert raw.enumeration.witnesses == ()
    assert raw.status == "exact" and raw.first_failure.faults == ((0, 0),)
    assert raw.distance_verdict is None
    assert raw.lower_bound == raw.minimum_order == 1
    parity = Evaluation(circuit, observable_failure_mode="parity").fault_distance(max_order=1)
    assert parity.status == "inconclusive" and "empty" in parity.detail
    assert FaultEnumerator(
        circuit, post_select_observable_indices=(), observable_failure_mode="parity",
    ).enumerate(max_order=1).loss_mass == 0
    single = Evaluation(circuit, observable_failure_mode="parity", target_observables=[2])
    assert single.fault_distance(max_order=1).minimum_order == 1


@pytest.mark.parametrize("target", [True, 0, -1, 1.5, "3"])
def test_invalid_distance_requirement(target):
    with pytest.raises(ValueError, match="required_fault_distance"):
        Evaluation(stim.Circuit(), required_fault_distance=target)


@pytest.mark.parametrize("target", ["rec[-1] rec[-1]", "rec[-2]", "rec[-2] rec[-1]"])
def test_empty_or_detector_only_target_cannot_certify_distance(target):
    circuit = stim.Circuit(f"""
        M(.05) 0 1
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) {target}
    """)
    report = Evaluation(circuit, required_fault_distance=2).fault_distance(max_order=1)
    assert report.status == report.distance_verdict == "inconclusive"
    assert report.lower_bound is None and "detector span" in report.detail


@pytest.mark.parametrize("backend", ["clifford", "born"])
@pytest.mark.parametrize("pad", [0, 1])
def test_padding_only_changes_reference_signs_in_distance_check(backend, pad):
    for detector, target in [
        ("rec[-2]", "rec[-2] rec[-1]"),
        ("rec[-2] rec[-1]", "rec[-2]"),
        ("rec[-2]", "rec[-1]"),
    ]:
        circuit = stim.Circuit(f"""
            M(.1) 0
            MPAD {pad}
            DETECTOR {detector}
            OBSERVABLE_INCLUDE(0) {target}
        """)
        task = Evaluation(circuit, required_fault_distance=3)
        report = task.fault_distance(max_order=1, backend=backend)
        assert report.status == report.distance_verdict == "inconclusive"
        assert report.lower_bound is None and "detector span" in report.detail

    independent = stim.Circuit(f"""
        M(.1) 0 1
        MPAD {pad}
        DETECTOR rec[-3] rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]
    """)
    assert Evaluation(independent).fault_distance(max_order=1, backend=backend).minimum_order == 1


def test_noisy_padding_stays_unsupported_for_distance():
    circuit = stim.Circuit("M(.1) 0\nMPAD(.1) 1\nOBSERVABLE_INCLUDE(0) rec[-1]")
    with pytest.raises(ValueError, match="MPAD"):
        Evaluation(circuit).fault_distance(max_order=1)


def test_exhausted_model_without_a_silent_flip_has_no_finite_distance():
    circuit = stim.Circuit("M(.05) 0\nM 1\nOBSERVABLE_INCLUDE(0) rec[-1]")
    report = Evaluation(circuit, required_fault_distance=3).fault_distance(max_order=1)
    assert report.status == "lower_bound" and report.minimum_order is None
    assert report.checked_through == len(report.enumeration.locations) == 1
    assert report.distance_verdict == "met"


@pytest.mark.parametrize("text, reason", [
    ("M 0\nOBSERVABLE_INCLUDE(0) rec[-1]", "locations"),
    ("M(.05) 0", "target"),
    ("M(1) 0\nOBSERVABLE_INCLUDE(0) rec[-1]", "certain"),
    ("S[RZ_STANDIN] 0\nM(.05) 0\nOBSERVABLE_INCLUDE(0) rec[-1]", "placeholder"),
    ("SQRT_ZZ[RZZ_STANDIN] 0 1\nM(.05) 0\nOBSERVABLE_INCLUDE(0) rec[-1]", "placeholder"),
])
def test_insufficient_evidence(text, reason):
    ev = Evaluation(stim.Circuit(text))
    for report in [ev.fault_distance(max_order=1), ev.verify_fault_tolerance(max_order=1, decoder=None)]:
        assert report.status == "inconclusive" and reason in report.detail
        assert report.lower_bound is report.minimum_order is report.checked_through is None
        assert report.enumeration is None


def test_policy_and_budget_limits():
    ev = Evaluation(stim.Circuit("M(.05) 0 1\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]"),
                    required_fault_distance=2)
    discard = DecoderConfig("pymatching", on_decode_failure="discard")
    for report, reason in [
        (ev.verify_fault_tolerance(max_order=1, decoder=discard), "discard"),
        (ev.verify_fault_tolerance(max_order=1, soft_postselection=GapRejection(2)), "Gap"),
        (ev.fault_distance(max_order=2, max_configurations=3), "max_configurations"),
    ]:
        assert report.status == "inconclusive" and reason in report.detail
        assert report.first_failure is report.lower_bound is None
        assert report.distance_verdict == ("inconclusive" if report.criterion == "undetected_flip" else None)
    for invalid in (True, -1, .5):
        with pytest.raises(ValueError, match="max_order"):
            ev.fault_distance(max_order=invalid)
    with pytest.raises(ValueError, match="max_configurations"):
        ev.verify_fault_tolerance(max_order=1, max_configurations=0)
    with pytest.raises(ValueError, match="witness_limit"):
        ev.fault_distance(max_order=1, witness_limit=-1)


def test_mutated_failure_policy_is_validated_before_verification_or_sampling():
    config = DecoderConfig("pymatching")
    config.on_decode_failure = "unknown"
    circuit = stim.Circuit("M(.1) 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
    task = Evaluation(circuit)
    for call in [
        lambda: Evaluation(circuit, decoder=config),
        lambda: task.verify_fault_tolerance(max_order=1, decoder=config),
        lambda: task.run(shots=1, decoder=config),
        lambda: FaultEnumerator(circuit, decoder_config=config),
    ]:
        with pytest.raises(ValueError, match="on_decode_failure"):
            call()


def test_standalone_report_identifies_recovery_and_resolved_target():
    circuit = stim.Circuit("M(.1) 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(2) rec[-1]")
    config = DecoderConfig("pymatching")
    experiment = FaultEnumerator(circuit, decoder_config=config, observable_failure_mode="parity")
    config.name = "changed"
    check = verify_fault_tolerance(experiment, max_order=1)
    assert check.status == "passed_through_order"
    assert check.target_observables == (2,) and check.observable_failure_mode == "parity"
    assert check.decoder == DecoderConfig("pymatching")
    check.decoder.params["modified"] = True
    limited = verify_fault_tolerance(experiment, max_order=1, max_configurations=1)
    assert limited.status == "inconclusive" and limited.decoder == DecoderConfig("pymatching")
    assert limited.target_observables == (2,) and limited.observable_failure_mode == "parity"
    raw = verify_fault_tolerance(FaultEnumerator(circuit), max_order=1)
    assert raw.decoder is None and raw.minimum_order == 1


def test_born_probe_loss_and_replay():
    # X before the T fixes |+>. After T it reverses the Y component.
    experiment = FaultEnumerator(
        "H 0\nX_ERROR(.02) 0\nT 0\nX_ERROR(.02) 0\nEXP_VAL X0 Y0",
        loss=lambda bits, axes: (1 - sum(axes) / math.sqrt(2)) / 2,
    )
    reported = verify_fault_tolerance(experiment, max_order=2)
    assert reported.target_observables == () and reported.observable_failure_mode is None
    assert reported.status == "counterexample" and reported.criterion == "accepted_loss"
    assert reported.minimum_order == 1 and reported.first_failure.faults == ((1, 0),)
    assert experiment.evaluate(reported.first_failure.faults) == reported.first_failure.response
    assert reported.first_failure.response.accepted_loss == pytest.approx(.5)
    assert reported.enumeration.full_loss_bounds == pytest.approx((.01, .01))
    assert reported.enumeration.loss_tolerance == QuantumLimits().roundoff_tolerance


def test_born_postselection_cannot_certify_loss_hidden_by_roundoff():
    # Nested commutators prepare a tiny but nonzero probability of measuring 1.
    # A readout fault is accepted only on that branch, and then always flips L0.
    def inverse(gates):
        return gates[::-1].swapcase()

    def commutator(a, b):
        return inverse(b) + inverse(a) + b + a

    gates = commutator("HTH", "T")
    for rotation in ("Z", "HSH", "Z", "S"):
        gates = commutator(gates, inverse(rotation) + gates + rotation)
    text = "".join(gate.upper() + ("_DAG" if gate in "ts" else "") + " 1\n" for gate in gates)
    text += "M(.1) 0\nM 1\nDETECTOR[post-select] rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-2]"
    resolved = verify_fault_tolerance(FaultEnumerator(text), max_order=1)
    assert resolved.minimum_order == 1
    assert 1e-24 < resolved.first_failure.response.acceptance < 4e-24
    coarse = FaultEnumerator(text, limits=QuantumLimits(roundoff_tolerance=2e-12))
    uncertain = verify_fault_tolerance(coarse, max_order=1)
    assert uncertain.status == "inconclusive" and uncertain.lower_bound is None
    assert "roundoff" in uncertain.detail


def test_born_ideal_loss_no_acceptance_and_branch_cap():
    text = "X_ERROR(.1) 0\nT 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    ideal_error = verify_fault_tolerance(FaultEnumerator("X 0\n" + text), max_order=0)
    assert ideal_error.minimum_order == 0 and ideal_error.first_failure.faults == ()
    filtered = FaultEnumerator("X 0\n" + text + "\nDETECTOR[post-select] rec[-1]")
    limited = FaultEnumerator("H 0\n" + text, limits=QuantumLimits(max_branches=1))
    for experiment, reason in [(filtered, "ideal"), (limited, "branches")]:
        report = verify_fault_tolerance(experiment, max_order=1)
        assert report.status == "inconclusive" and reason in report.detail
        assert report.lower_bound is None
