"""Compare aligned annotation spaces without designating either circuit as trusted."""

import json

import pytest
import stim

from lightstim import Evaluation
from lightstim.evaluation.__main__ import main
from lightstim.noise.config import NoiseConfig

from .test_evaluation_classification import _two_memories
from .test_evaluation_completeness import _replace_d20
from .test_evaluation_pipeline import _rotated_memory


pytestmark = pytest.mark.smoke


def _witnesses(rows):
    return [(row.kind, row.index) for row in rows]


def test_detector_basis_change_and_duplicate_preserve_spaces(tmp_path):
    original = _rotated_memory()
    d19, d20 = Evaluation(original).inspect().detector_records[19:21]
    edited = _replace_d20(original, sorted(set(d19) ^ set(d20)))
    edited.append("DETECTOR", [stim.target_rec(i - edited.num_measurements) for i in d19])
    path = tmp_path / "equivalent.stim"
    edited.to_file(path)
    report = Evaluation(original, postselect_detectors="all").compare_spaces(path)
    assert report.equivalent and report.changed_observable_ids == ()
    for space, rank in [
        (report.detectors, 24), (report.observables, 1),
        (report.joint, 25), (report.logical, 1),
    ]:
        assert space.equivalent
        assert space.left_rank == space.right_rank == space.joint_rank == rank
        assert space.left_only == space.right_only == ()


def test_equal_joint_spaces_can_hide_a_logical_in_a_detector():
    original = _rotated_memory()
    mixed = _replace_d20(original, (17, 26, 27, 28))  # D20 XOR L0
    report = Evaluation(original).compare_spaces(mixed)
    assert report.joint.equivalent and report.observables.equivalent
    assert not report.equivalent and not report.detectors.equivalent
    d = report.detectors
    assert (d.left_rank, d.right_rank, d.joint_rank) == (24, 24, 25)
    assert _witnesses(d.left_only) == _witnesses(d.right_only) == [("detector", 20)]
    assert report.logical is report.changed_observable_ids is None


def test_omission_witness_follows_the_side_with_the_extra_direction():
    full = Evaluation(_rotated_memory())
    reduced = Evaluation(_replace_d20(full.circuit, None))
    forward = full.compare_spaces(reduced)
    reverse = reduced.compare_spaces(full)
    for name, rank in [("detectors", 24), ("joint", 25)]:
        a, b = getattr(forward, name), getattr(reverse, name)
        assert (a.left_rank, a.right_rank, a.joint_rank) == (rank, rank - 1, rank)
        assert _witnesses(a.left_only) == _witnesses(b.right_only) == [("detector", 20)]
        assert a.right_only == b.left_only == ()
    assert forward.equivalent is reverse.equivalent is False
    assert forward.logical is reverse.logical is None


def _with_observables(rows):
    c = stim.Circuit()
    for op in _two_memories().build().flattened():
        if op.name != "OBSERVABLE_INCLUDE":
            c.append(op)
    for key, support in rows.items():
        targets = [stim.target_rec(i - c.num_measurements) for i in support]
        c.append("OBSERVABLE_INCLUDE", targets, key)
    return c


@pytest.mark.parametrize("right, changed", [
    ({3: (4,), 7: (2,)}, (3, 7)),          # Swap IDs.
    ({3: (2,), 7: (2, 4)}, (7,)),          # Invertible change of basis.
    ({3: (2,), 11: (4,)}, (7, 11)),        # Rename one observable.
    ({3: (2,), 7: (4,), 13: (2,)}, (13,)),  # Redundant row under a new ID.
])
def test_logical_basis_and_target_ids_are_separate(right, changed):
    left = _with_observables({3: (2,), 7: (4,)})
    report = Evaluation(left).compare_spaces(_with_observables(right))
    assert report.equivalent and report.observables.equivalent
    assert report.logical.equivalent and report.logical.joint_rank == 2
    assert report.changed_observable_ids == changed


def test_adding_a_detector_changes_only_the_raw_observable_space():
    c = _with_observables({3: (2,)})
    edited = c.copy()
    edited.append("OBSERVABLE_INCLUDE", [stim.target_rec(-6)], 3)  # Add D0 = m0.
    report = Evaluation(c).compare_spaces(edited)
    raw = report.observables
    assert not raw.equivalent and (raw.left_rank, raw.right_rank, raw.joint_rank) == (1, 1, 2)
    assert _witnesses(raw.left_only) == _witnesses(raw.right_only) == [("observable", 3)]
    assert report.equivalent and report.logical.equivalent
    assert report.logical.joint_rank == 1 and report.changed_observable_ids == ()


def test_logical_witnesses_detect_distinct_directions_of_equal_rank():
    left = _with_observables({3: (2,)})
    right = _with_observables({7: (4,)})
    report = Evaluation(left).compare_spaces(right)
    assert report.detectors.equivalent and not report.equivalent
    assert report.changed_observable_ids == (3, 7)
    for space, rank in [(report.logical, 1), (report.joint, 5)]:
        assert not space.equivalent
        assert (space.left_rank, space.right_rank, space.joint_rank) == (rank, rank, rank + 1)
        assert _witnesses(space.left_only) == [("observable", 3)]
        assert _witnesses(space.right_only) == [("observable", 7)]


def test_unaligned_physical_measurements_cannot_be_compared():
    c = _rotated_memory()
    changed = c.flattened()
    i = max(i for i, op in enumerate(changed) if op.name == "M")
    targets = changed.pop(i).targets_copy()
    targets[0] = stim.target_inv(targets[0].value)
    changed.insert(i, stim.CircuitInstruction("M", targets))
    report = Evaluation(c).compare_spaces(changed)
    assert report.equivalent is None
    assert report.detectors is report.joint is report.observables is report.logical is None
    assert report.changed_observable_ids is None


@pytest.mark.parametrize("invalid_left", [True, False])
def test_both_inputs_must_have_deterministic_annotations(invalid_left):
    c = _rotated_memory()
    bad = _replace_d20(c, (0,))  # m0 alone is random.
    left, right = (bad, c) if invalid_left else (c, bad)
    with pytest.raises(ValueError):
        Evaluation(left).compare_spaces(right)


def test_equivalence_does_not_imply_valid_roles_or_complete_coverage():
    mixed = _replace_d20(_rotated_memory(), (17, 26, 27, 28))
    assert Evaluation(mixed).compare_spaces(mixed).equivalent
    missing = Evaluation(_replace_d20(_rotated_memory(), None))
    assert not missing.verify_completeness().complete
    assert missing.compare_spaces(missing).equivalent


def test_cli_alignment_and_directional_witnesses(tmp_path, capsys):
    a, b = tmp_path / "a.stim", tmp_path / "b.stim"
    original = _rotated_memory()
    original.to_file(a)
    args = ["compare-spaces", str(a), str(b)]
    _rotated_memory(
        live_boundary=True, noise_model="circuit_level_with_idling",
        noise_params=NoiseConfig(p_idle=0.01, p_meas=0.01),
    ).to_file(b)
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["logical"]["equivalent"]
    _replace_d20(original, None).to_file(b)
    assert main(args) == 1
    diff = json.loads(capsys.readouterr().out)
    assert diff["logical"] is None and not diff["detectors"]["equivalent"]
    assert diff["detectors"]["left_only"] == [
        {"kind": "detector", "index": 20, "measurements": [17, 24, 25, 27, 28]},
    ]
    original.append("X", [1])
    original.to_file(b)
    assert main(args) == 2
    mismatch = json.loads(capsys.readouterr().out)
    assert mismatch["equivalent"] is None and "mismatch" in mismatch["detail"]
