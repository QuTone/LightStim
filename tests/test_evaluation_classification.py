"""Protocol-relative detector membership and logical coverage modulo detectors."""

import pytest
import stim

from lightstim import Evaluation
from lightstim.ir.qec_system import QECSystem
from lightstim.protocols.memory import MemoryExperiment
from lightstim.qec_code.repetition import RepetitionCode, RepetitionCodeExtractionBlock
from lightstim.qec_code.surface_code.rotated import (
    RotatedSurfaceCode,
    RotatedSurfaceCodeExtractionBlock,
)

from .test_evaluation_completeness import _replace_d20
from .test_evaluation_pipeline import _rotated_memory


pytestmark = pytest.mark.smoke


def _reference():
    return MemoryExperiment(
        qec_patch=RotatedSurfaceCode(distance=3),
        extraction_block_class=RotatedSurfaceCodeExtractionBlock,
        rounds=3, basis="Z",
    )


@pytest.mark.parametrize("edit, rank, redundant", [
    ("unchanged", 24, ()),
    ("xor", 24, ()),
    ("omit", 23, ()),
    ("duplicate", 23, (20,)),
    ("z_only", 16, ()),
])
def test_detector_membership_is_distinct_from_coverage(edit, rank, redundant):
    c = _rotated_memory(z_only=edit == "z_only")
    if edit in ("xor", "omit", "duplicate"):
        d19, d20 = Evaluation(c).inspect().detector_records[19:21]
        rows = {"xor": sorted(set(d19) ^ set(d20)), "omit": None, "duplicate": d19}
        c = _replace_d20(c, rows[edit])
    ev = Evaluation(c, postselect_detectors="all", target_observables=[])
    report = ev.verify_classification(_reference())
    assert report.correct and report.detectors.correct and report.observables.correct
    assert report.complete == report.detectors.complete == (rank == 24)
    assert (report.detectors.rank, report.detectors.reference_rank) == (rank, 24)
    assert report.detectors.redundant_ids == redundant
    assert report.observables.complete
    assert report.observables.rank == report.observables.reference_rank == 1


def test_mixing_in_a_logical_preserves_joint_coverage_and_detector_rank():
    # D20 XOR L0 closes on the prepared state but carries a logical component.
    ev = Evaluation(_replace_d20(_rotated_memory(), (17, 26, 27, 28)))
    assert ev.verify_completeness().complete
    report = ev.verify_classification(_reference())
    assert not report.correct and not report.complete
    assert report.detectors.rank == report.detectors.reference_rank == 24
    assert not report.detectors.correct and not report.detectors.complete
    (issue,) = report.detectors.violations
    assert (issue.index, issue.reason) == (20, "logical_component")
    assert issue.residual
    assert report.observables.complete


@pytest.mark.parametrize("reason", [None, "detector_only", "empty"])
def test_observable_classification_combines_all_fragments(reason):
    c = _rotated_memory()
    records = Evaluation(c).inspect()
    extra = () if reason == "empty" else records.detector_records[19]
    if reason is not None:
        extra += records.observable_records[0]
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(i - c.num_measurements) for i in extra], 0)
    report = Evaluation(c).verify_classification(_reference())
    assert report.detectors.complete
    assert report.correct == report.complete == (reason is None)
    assert report.observables.rank == (1 if reason is None else 0)
    if reason is not None:
        (issue,) = report.observables.violations
        assert (issue.index, issue.reason) == (0, reason)


def _two_memories():
    system = QECSystem()
    system.add_patch(RepetitionCode(distance=2), name="a")
    system.add_patch(RepetitionCode(distance=2), name="b", offset=(10, 0))
    return MemoryExperiment(
        qec_system=system, extraction_block_class=RepetitionCodeExtractionBlock, rounds=1,
    )


def _annotate(detectors, observables):
    """Keep the two-patch schedule and declare new rows by absolute record ID."""
    c = stim.Circuit()
    for op in _two_memories().build().flattened():
        if op.name not in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            c.append(op)
    assert c.num_measurements == 6
    for row in detectors:
        c.append("DETECTOR", [stim.target_rec(i - 6) for i in row])
    for key, row in observables.items():
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(i - 6) for i in row], key)
    return Evaluation(c).verify_classification(_two_memories())


@pytest.mark.parametrize("observables, rank, redundant", [
    ({3: (4,), 8: (2,)}, 2, ()),      # Exchange the two logicals and renumber.
    ({3: (2,), 8: (2, 4)}, 2, ()),    # Change logical basis.
    ({3: (2,), 8: (0, 2)}, 1, (8,)),  # Equal modulo the omitted D0.
    ({}, 0, ()),
])
def test_logical_coverage_without_user_detectors(observables, rank, redundant):
    report = _annotate([], observables)
    assert report.correct and not report.complete
    assert report.detectors.rank == 0 and report.detectors.reference_rank == 4
    assert report.observables.rank == rank and report.observables.reference_rank == 2
    assert report.observables.complete == (rank == 2)
    assert report.observables.redundant_ids == redundant


def test_all_record_subsets_against_two_repetition_code_logicals():
    # m0,m1 are syndrome bits. Each patch's data pair (2,3) or (4,5)
    # contributes a logical Z exactly when an odd number of its bits occurs.
    rows = [tuple(i for i in range(6) if mask >> i & 1) for mask in range(64)]
    logical = {
        k for k, row in enumerate(rows)
        if ((2 in row) != (3 in row)) or ((4 in row) != (5 in row))
    }
    report = _annotate(rows, dict(enumerate(rows)))
    assert {v.index for v in report.detectors.violations} == logical
    assert {v.index for v in report.observables.violations} == set(range(64)) - logical
    assert {v.index for v in report.observables.violations if v.reason == "empty"} == {0}

    valid = _annotate(
        [r for k, r in enumerate(rows) if k not in logical], {k: rows[k] for k in logical},
    )
    assert valid.correct and valid.complete
    assert valid.detectors.rank == 4 and valid.observables.rank == 2
    assert 0 in valid.detectors.redundant_ids
    assert len(valid.detectors.redundant_ids) == 12
    assert len(valid.observables.redundant_ids) == 46
