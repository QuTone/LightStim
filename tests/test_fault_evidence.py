"""Fault evidence is independent of physical weights and witness storage."""

import pytest

from lightstim.analysis.faults import FaultConfigurationLimitError, FaultEnumerator, QuantumLimits
from lightstim.simulation.decoder_backend import DecoderConfig


def test_counts_and_minimum_failure_survive_witness_limits():
    experiment = FaultEnumerator("""
        DEPOLARIZE1(.15) 0
        X_ERROR(.2) 0
        M 0
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    report = experiment.enumerate(witness_limit=0)
    assert report.loss_tolerance == 0
    assert report.witnesses == ()
    assert [row.accepted_configurations for row in report.per_order] == [1, 4, 3]
    assert [row.harmful_configurations for row in report.per_order] == [0, 3, 1]
    assert report.first_failure.faults == ((0, 0),)
    assert report.first_failure.response == experiment.evaluate(report.first_failure.faults)
    limited = experiment.enumerate(witness_limit=1)
    assert limited.first_failure == limited.witnesses[0] == report.first_failure
    assert [len(w.faults) for w in limited.witnesses] == [1, 2]
    assert limited.per_order == report.per_order


def test_underflow_keeps_silent_double_fault_evidence():
    # Only an even number of flips passes the detector. The double fault
    # changes L0, but its physical weight is below the smallest float.
    experiment = FaultEnumerator("""
        X_ERROR(1e-180) 0 1
        M 0 1
        DETECTOR[post-select] rec[-1] rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    assert experiment.enumerate(max_order=1).first_failure is None
    report = experiment.enumerate(witness_limit=0)
    assert report.loss_mass == 0
    assert report.witnesses == ()
    assert [row.accepted_configurations for row in report.per_order] == [1, 0, 1]
    assert [row.harmful_configurations for row in report.per_order] == [0, 0, 1]
    assert report.first_failure.faults == ((0, 0), (1, 0))
    assert experiment.evaluate(report.first_failure.faults).accepted_loss == 1


def test_born_counts_sets_and_tests_conditional_loss():
    # The detector accepts half the Born probability. Two records on the
    # unobserved third qubit survive for each supported physical fault set.
    tolerance = 1e-9
    experiment = FaultEnumerator("""
        H 0 2
        T 0
        X_ERROR(.25) 1
        M 0 1 2
        DETECTOR[post-select] rec[-3]
        OBSERVABLE_INCLUDE(0) rec[-2]
    """, limits=QuantumLimits(roundoff_tolerance=tolerance),
        loss=lambda bits, probes: tolerance * (1.5 if bits[0] else .5))
    report = experiment.enumerate(witness_limit=0)
    assert report.backend == "born"
    assert report.loss_tolerance == tolerance
    assert [row.accepted_configurations for row in report.per_order] == [1, 1]
    assert [row.harmful_configurations for row in report.per_order] == [0, 1]
    assert report.first_failure.faults == ((0, 0),)
    assert report.first_failure.response.accepted_loss == pytest.approx(.75 * tolerance)
    assert report.per_order[0].loss_mass > 0
    assert report.acceptance_bounds == pytest.approx((.5, .5))
    assert experiment.enumerate(max_order=0).acceptance_bounds == pytest.approx((.375, .625))


def test_certain_site_excludes_impossible_configurations_from_evidence():
    experiment = FaultEnumerator("X_ERROR(1) 0", loss=lambda bits, probes: 1.)
    report = experiment.enumerate(max_order=0)
    assert report.per_order[0].configurations == 1
    assert report.per_order[0].accepted_configurations == 0
    assert report.per_order[0].harmful_configurations == 0
    assert report.first_failure is None
    assert report.acceptance_bounds == (0, 1)
    assert experiment.enumerate().first_failure.faults == ((0, 0),)


def test_scoring_policy_and_configuration_budget():
    circuit = "X_ERROR(.1) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    experiment = FaultEnumerator(circuit)
    assert experiment.has_loss
    assert not experiment.may_discard
    assert not FaultEnumerator("X_ERROR(.1) 0").has_loss
    custom = FaultEnumerator("H 0\nT 0\nEXP_VAL X0", loss=lambda bits, probes: .5)
    assert custom.has_loss
    assert custom.enumerate(witness_limit=0).first_failure.faults == ()
    for policy in ("discard", "error", "ignore"):
        decoder = DecoderConfig("pymatching", on_decode_failure=policy)
        assert FaultEnumerator(circuit, decoder_config=decoder).may_discard == (policy == "discard")
    with pytest.raises(FaultConfigurationLimitError, match="max_configurations"):
        experiment.enumerate(max_configurations=1)
    with pytest.raises(ValueError, match="integer") as invalid:
        experiment.enumerate(max_configurations=0)
    assert not isinstance(invalid.value, FaultConfigurationLimitError)
