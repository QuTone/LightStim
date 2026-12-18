"""Check annotation roles against a rebuilt, trusted protocol reference."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Literal

import stim

from ._alignment import alignment_error
from ._completeness import (
    _Basis, _MAX_COLUMNS, _MAX_WITNESS_TERMS, _bits, _mask, check_completeness,
)
from ._records import RecordIndex, analyze_records


@dataclass(frozen=True)
class ClassificationViolation:
    """A misclassified row and a residual in absolute measurement IDs."""

    index: int
    reason: Literal["logical_component", "empty", "detector_only", "outside_reference"]
    residual: tuple[int, ...]


@dataclass(frozen=True)
class RoleCoverage:
    """Ranks include all declared rows, even on failure.

    Observable ranks and dependencies are taken modulo the entire reference
    detector space. Reference values are given for deterministic rows only.
    """

    num_declared: int
    rank: int
    reference_rank: int
    redundant_ids: tuple[int, ...]
    violations: tuple[ClassificationViolation, ...]
    reference_values: dict[int, bool]

    @property
    def correct(self) -> bool:
        return not self.violations

    @property
    def complete(self) -> bool:
        return self.correct and self.rank == self.reference_rank


@dataclass(frozen=True)
class ClassificationReport:
    """Consistency with the supplied protocol, independent of logical target IDs.

    A missing verdict means the physical records could not be aligned or the
    reference failed validation. See detail for the first problem.
    """

    status: Literal["correct_and_complete", "correct_but_incomplete", "incorrect",
                    "incomparable", "invalid_reference"]
    detail: str | None = None
    detectors: RoleCoverage | None = None
    observables: RoleCoverage | None = None

    @property
    def correct(self) -> bool | None:
        return None if self.detectors is None else self.status != "incorrect"

    @property
    def complete(self) -> bool | None:
        return None if self.detectors is None else self.status == "correct_and_complete"


def _rebuild(experiment) -> stim.Circuit:
    from lightstim.ir.builder import CircuitBuilder
    from lightstim.ir.experiment import QECExperiment
    from lightstim.ir.tracker import SyndromeTracker
    from lightstim.protocols.memory import MemoryExperiment

    if not isinstance(experiment, (MemoryExperiment, QECExperiment)):
        raise TypeError("Supply a rebuildable MemoryExperiment or QECExperiment")
    # Detach runtime state, including any cached circuit and native tracker
    # objects. Keep the caller's experiment and its original settings intact.
    state = (experiment.builder, experiment.tracker, getattr(experiment, "logical_executor", None))
    try:
        reference = deepcopy(experiment, {id(obj): None for obj in state if obj is not None})
    except TypeError as exc:
        raise ValueError("Could not copy the experiment for a fresh build") from exc
    if reference is experiment:
        raise ValueError("The experiment must support an independent copy")
    reference.if_detector = True
    reference.noise_params = None
    if isinstance(reference, MemoryExperiment):
        reference.z_only = False
    output = reference.build()
    if not isinstance(output, stim.Circuit):
        raise ValueError("The experiment must return a Stim circuit")
    builder = reference.builder
    if (not isinstance(builder, CircuitBuilder) or not builder.if_detector
            or not isinstance(reference.tracker, SyndromeTracker)
            or builder.tracker is not reference.tracker or builder.system is not reference.system):
        raise ValueError("The experiment must build a fresh circuit with its own system and tracker")
    # A protocol can filter annotations on the returned copy. Read the
    # builder's full output, including logical history, before such filtering.
    circuit = builder.to_stim_circuit()
    if output is not circuit:
        mismatch = alignment_error(output, circuit)
        if mismatch:
            raise ValueError(f"Experiment and builder disagree. {mismatch}")
    return circuit


def _classify(rows, *, logical, detectors, joint, reference, reference_rank):
    # Start the logical rank computation with D, including directions the
    # user omitted. Independently reduced, nonzero remainders need not be
    # canonical representatives of the quotient.
    declared = detectors.copy() if logical else _Basis()
    initial_rank = len(declared)
    redundant = []
    violations = []
    values = {}
    terms = 0
    for index, support in rows:
        row = _mask(support)
        if not declared.insert(row)[0]:
            redundant.append(index)
        outside = joint.reduce(row)[0]
        if not outside:
            values[index] = bool((reference & row).bit_count() % 2)
        residual = detectors.reduce(row)[0]
        if outside:
            reason = "outside_reference"
            residual = outside
        elif logical and not residual:
            reason = "detector_only" if row else "empty"
        elif not logical and residual:
            reason = "logical_component"
        else:
            continue
        terms += residual.bit_count()
        if terms > _MAX_WITNESS_TERMS:
            raise ValueError("Classification report exceeds the limit on residual witness terms")
        violations.append(ClassificationViolation(index, reason, tuple(_bits(residual))))
    return RoleCoverage(len(rows), len(declared) - initial_rank, reference_rank,
                        tuple(redundant), tuple(violations), values)


def check_classification(circuit: stim.Circuit, index: RecordIndex, experiment) -> ClassificationReport:
    if len(index.detector_records) + len(index.observable_records) > _MAX_COLUMNS:
        raise ValueError("Classification exceeds the annotation column limit")
    try:
        ref = _rebuild(experiment)
        ref_index = analyze_records(ref)
        coverage = check_completeness(ref, ref_index)
    except ValueError as exc:
        return ClassificationReport("invalid_reference", str(exc))
    if not coverage.complete:
        return ClassificationReport("invalid_reference", f"Reference lacks {coverage.missing_rank} parities")
    if coverage.observables_in_detector_span:
        return ClassificationReport(
            "invalid_reference",
            f"Reference observables in detector span: {coverage.observables_in_detector_span}",
        )
    mismatch = alignment_error(circuit, ref)
    if mismatch:
        return ClassificationReport("incomparable", mismatch)

    detectors = _Basis()
    for support in ref_index.detector_records:
        detectors.insert(_mask(support))
    joint = detectors.copy()
    for support in ref_index.observable_records.values():
        joint.insert(_mask(support))
    sample = int.from_bytes(ref.without_noise().reference_sample(bit_packed=True), "little")
    det = _classify(
        list(enumerate(index.detector_records)), logical=False, detectors=detectors,
        joint=joint, reference=sample, reference_rank=len(detectors),
    )
    obs = _classify(
        sorted(index.observable_records.items()), logical=True, detectors=detectors,
        joint=joint, reference=sample, reference_rank=len(joint) - len(detectors),
    )
    if not (det.correct and obs.correct):
        status = "incorrect"
    elif det.complete and obs.complete:
        status = "correct_and_complete"
    else:
        status = "correct_but_incomplete"
    return ClassificationReport(status, detectors=det, observables=obs)
