"""Bounded checks on silent flips and accepted loss under physical faults."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import stim

from lightstim.analysis.faults import (
    FaultConfigurationLimitError, FaultEnumerator, FaultReport, FaultWitness,
    QuantumEnumerationLimitError,
)
from lightstim.analysis.faults._enumeration import FaultBackend, _validate_backend, _validate_limits

from ._completeness import _Basis, _MAX_COLUMNS, _mask
from ._records import RecordIndex

if TYPE_CHECKING:
    from lightstim.simulation.decoder_backend import DecoderConfig

    from ._evaluation import VerificationReport


@dataclass(frozen=True, kw_only=True)
class FaultToleranceReport:
    """Evidence for a fixed experiment, including the no-fault configuration.

    In an accepted-loss check, minimum_order describes the chosen policy.
    In an undetected-flip check, it is the fault distance for the declared
    parity test with unit cost per independent physical location.
    """

    status: Literal["counterexample", "passed_through_order", "exact", "lower_bound", "inconclusive"]
    max_order: int
    criterion: Literal["accepted_loss", "undetected_flip"] = "accepted_loss"
    enumeration: FaultReport | None = None
    detail: str | None = None
    verification: VerificationReport | None = None
    decoder: DecoderConfig | None = None
    source_sha256: str | None = None
    target_observables: tuple[int, ...] | None = None
    observable_failure_mode: Literal["any", "parity"] | None = None
    required_fault_distance: int | None = None

    @property
    def checked_through(self) -> int | None:
        """Highest enumerated order, bounded by the number of locations."""
        return self.enumeration.per_order[-1].order if self.enumeration else None

    @property
    def first_failure(self) -> FaultWitness | None:
        return self.enumeration.first_failure if self.enumeration else None

    @property
    def minimum_order(self) -> int | None:
        """The smallest witnessed order, including zero for a faulty ideal task."""
        failure = self.first_failure
        return len(failure.faults) if failure is not None else None

    @property
    def lower_bound(self) -> int | None:
        """Lower bound on the first harmful order. None denotes no evidence."""
        if self.status in ("passed_through_order", "lower_bound"):
            return self.checked_through + 1
        return self.minimum_order

    @property
    def distance_verdict(self) -> Literal["met", "below_target", "inconclusive"] | None:
        """Compare the raw distance evidence with the task's optional minimum."""
        required = self.required_fault_distance
        if required is None or self.criterion != "undetected_flip":
            return None
        if self.minimum_order is not None:
            return "below_target" if self.minimum_order < required else "met"
        if self.lower_bound is not None and self.lower_bound >= required:
            return "met"
        # Exhausting the physical support can exclude all silent flips
        # without yielding a finite minimum.
        if self.enumeration is not None and self.checked_through == len(self.enumeration.locations):
            return "met"
        return "inconclusive"


def _distance_target_issue(index: RecordIndex, targets: tuple[int, ...], failure_mode: str) -> str | None:
    """Exclude a vacuous predicate fixed by detector silence, including XOR cancellations."""
    # Padding can change a reference sign but cannot change a flip.
    # The physical catalogue has already rejected noisy MPAD instructions.
    def flip_mask(records: tuple[int, ...]) -> int:
        return _mask(i for i in records if index.measurement_gates[i] != "MPAD")

    detectors = _Basis()
    for support in index.detector_records:
        detectors.insert(flip_mask(support))
    rows = (flip_mask(index.observable_records[i]) for i in targets)
    if failure_mode == "parity":
        parity = 0
        for row in rows:
            parity ^= row
        rows = (parity,)
    if not any(detectors.reduce(row)[0] for row in rows):
        return "The target is empty or in the detector span and cannot flip with all detectors quiet"
    return None


def verify_fault_tolerance(
    experiment: FaultEnumerator, *, max_order: int, max_configurations: int = 5_000_000,
    witness_limit: int = 8,
) -> FaultToleranceReport:
    """Check a preconfigured physical experiment for accepted loss through k faults.

    The recovery and loss rules must be fixed and deterministic. A configuration is harmful
    when its acceptance-weighted loss exceeds the backend tolerance times
    acceptance, before weighting by its physical occurrence probability.
    Enumeration caches predictions by syndrome. A wall-clock limit on the
    built-in MLE decoder makes verification inconclusive. For other decoders
    the caller must ensure predictions and success flags are repeatable.
    For Born branches this is a numerical check of a conditional expectation.
    Use the same experiment's evaluate(witness.faults) to replay a failure.
    """
    if not isinstance(experiment, FaultEnumerator):
        raise TypeError("Expected a compiled FaultEnumerator")
    _validate_limits(max_order, max_configurations, witness_limit)

    report = FaultToleranceReport(
        status="inconclusive", max_order=max_order, decoder=experiment.decoder_config,
        target_observables=experiment.target_observables,
        observable_failure_mode=experiment.observable_failure_mode,
    )

    def inconclusive(reason: str) -> FaultToleranceReport:
        return replace(report, detail=reason)

    if experiment.rotation_standin is not None:
        return inconclusive(f"Cannot verify physical faults from a {experiment.rotation_standin} placeholder")
    if not experiment.has_loss:
        return inconclusive("Specify a target observable or a branch loss")
    if not experiment.locations:
        return inconclusive("No positive-rate physical fault locations")
    if any(site.probability >= 1 for site in experiment.locations):
        return inconclusive("A certain fault excludes the all-quiet configuration")
    if experiment.may_discard:
        return inconclusive("A decoder discard can leave an accepted output unscored")
    if experiment._scorer.has_mle_deadline:
        return inconclusive(
            "A wall-clock deadline can change the MLE prediction or convergence flag for the same "
            "syndrome. Use time_limit=0 for verification. Timed enumeration gives only an estimate."
        )
    try:
        result = experiment.enumerate(
            max_order=max_order, max_configurations=max_configurations, witness_limit=witness_limit,
        )
    except (FaultConfigurationLimitError, QuantumEnumerationLimitError) as exc:
        return inconclusive(str(exc))
    unresolved = result.first_unresolved_order
    if unresolved is not None and (result.first_failure is None or unresolved <= len(result.first_failure.faults)):
        return inconclusive(f"Born roundoff can change the conditional loss verdict at order {unresolved}")
    if not result.per_order[0].accepted_configurations:
        return inconclusive("No accepted ideal branch")
    return replace(
        report,
        status="counterexample" if result.first_failure is not None else "passed_through_order",
        enumeration=result,
    )


def check_faults(
    circuit: stim.Circuit, *, index: RecordIndex, verification: VerificationReport | None,
    decoder: DecoderConfig | None, backend: FaultBackend, required_fault_distance: int | None = None,
    source_sha256: str, targets: tuple[int, ...], failure_mode: Literal["any", "parity"],
    max_order: int, max_configurations: int, witness_limit: int,
) -> FaultToleranceReport:
    """Compile either the verified policy or a raw, all-detectors-quiet test."""
    _validate_backend(backend)
    _validate_limits(max_order, max_configurations, witness_limit)
    report = FaultToleranceReport(
        status="inconclusive", max_order=max_order,
        criterion="undetected_flip" if verification is None else "accepted_loss",
        verification=verification, decoder=decoder, source_sha256=source_sha256,
        target_observables=targets, observable_failure_mode=failure_mode,
        required_fault_distance=required_fault_distance,
    )
    if not targets:
        return replace(report, detail="Specify a target observable")
    if verification is None:
        if index.num_measurements > _MAX_COLUMNS:
            return replace(report, detail=f"Distance target check exceeds the {_MAX_COLUMNS}-measurement limit")
        if backend == "born":
            # A random ideal parity has no deterministic flip distance.
            # Clifford signatures already perform this check. A policy
            # check validates the same references in Evaluation.verify().
            circuit.without_noise().detector_error_model(allow_gauge_detectors=False)
    if verification is not None and verification.soft_postselection is not None:
        return replace(report, detail="Gap rejection is unsupported for fault enumeration")
    if decoder is not None and decoder.on_decode_failure == "discard":
        return replace(report, detail="A decoder discard can leave an accepted output unscored")
    try:
        experiment = FaultEnumerator(
            circuit, backend=backend, decoder_config=decoder,
            post_select_detector_indices=(
                range(circuit.num_detectors) if verification is None else verification.postselect_detectors
            ),
            post_select_observable_indices=() if verification is None else verification.postselect_observables,
            target_observable_indices=targets, observable_failure_mode=failure_mode,
        )
    except QuantumEnumerationLimitError as exc:
        return replace(report, detail=str(exc))
    if verification is None:
        issue = _distance_target_issue(index, targets, failure_mode)
        if issue is not None:
            return replace(report, detail=issue)
    result = verify_fault_tolerance(
        experiment, max_order=max_order, max_configurations=max_configurations, witness_limit=witness_limit,
    )
    status = result.status
    if verification is None and result.enumeration is not None:
        status = "exact" if result.first_failure is not None else "lower_bound"
    return replace(report, status=status, enumeration=result.enumeration, detail=result.detail)
