"""Parity coverage checks for LightStim protocols and external Stim annotations."""

from dataclasses import asdict
import json

import pytest
import stim

from lightstim import Evaluation
from lightstim.evaluation import MissingParity, ParityRelation
from lightstim.evaluation.__main__ import main
from lightstim.noise.config import NoiseConfig

from .test_evaluation_pipeline import _rotated_memory
from .tracker_test_utils import _annotations, _basis, _contains, _mask


pytestmark = pytest.mark.smoke


def _replace_d20(circuit, records):
    """Change one annotation after final readout, keeping every operation."""
    result = circuit.flattened()
    i = [i for i, op in enumerate(result) if op.name == "DETECTOR"][20]
    result.pop(i)
    if records is not None:
        targets = [stim.target_rec(m - circuit.num_measurements) for m in records]
        result.insert(i, stim.CircuitInstruction("DETECTOR", targets))
    return result


@pytest.mark.parametrize("z_only,rank", [(False, 24), (True, 16)])
def test_memory_coverage_is_independent_of_scoring_and_selection(z_only, rank):
    c = _rotated_memory(
        live_boundary=True, z_only=z_only, noise_model="circuit_level_with_idling",
        noise_params=NoiseConfig(p_idle=0.01, p_meas=0.02),
    )
    before = c.copy()
    ev = Evaluation.from_stim(c, postselect_detectors="all", target_observables=[])
    r = ev.verify_completeness()
    assert r == Evaluation.from_stim(c.without_noise()).verify_completeness()
    assert c == ev.circuit == before
    assert r.num_measurements == 33
    assert r.num_detectors == r.detector_rank == rank
    assert r.num_observables == r.observable_rank == r.observable_rank_mod_detectors == 1
    assert r.covered_rank == rank + 1
    assert r.determined_rank == 25
    assert r.missing_rank == len(r.missing_parities) == 24 - rank
    assert r.complete == (not z_only)
    assert not r.intersection and not r.observables_in_detector_span

    # Reconstruct the native full span with the witnesses, regardless of
    # which representative Stim chose for each missing direction.
    _, det, obs = _annotations(c)
    _, full_det, full_obs = _annotations(_rotated_memory())
    rows = det + obs + [_mask(w.measurements) for w in r.missing_parities]
    assert len(_basis(rows)) == len(_basis(rows + full_det + full_obs)) == 25
    assert not any(w.reference for w in r.missing_parities)


@pytest.mark.parametrize("duplicate", [False, True])
def test_removed_detector_and_duplicate_have_same_gap(duplicate):
    c = _rotated_memory()
    _, original, _ = _annotations(c)
    edited = _replace_d20(c, (15, 23) if duplicate else None)
    ev = Evaluation.from_stim(edited)
    ev.verify()
    r = ev.verify_completeness()
    assert not r.complete
    assert r.num_detectors == (24 if duplicate else 23)
    assert r.detector_rank == 23 and r.covered_rank == 24
    assert r.detector_dependencies == ((ParityRelation((19, 20), ()),) if duplicate else ())
    assert r.missing_rank == 1
    (witness,) = r.missing_parities
    _, det, obs = _annotations(edited)
    row = _mask(witness.measurements)
    assert not _contains(_basis(det + obs), row)
    assert _contains(_basis(det + obs), row ^ original[20])
    assert not witness.reference


def test_complete_coverage_cannot_certify_classification():
    c = _rotated_memory()
    # D20 xor L0 still closes on a fixed logical input.
    edited = _replace_d20(c, (17, 26, 27, 28))
    _, det, obs = _annotations(c)
    _, mixed, _ = _annotations(edited)
    assert mixed[20] == det[20] ^ obs[0]
    assert len(_basis(det + mixed)) == 25
    report = Evaluation.from_stim(edited).verify_completeness()
    assert report.complete and report.detector_rank == 24
    assert report.covered_rank == report.determined_rank == 25


def test_sparse_ids_dependencies_and_mixed_intersection():
    # External annotations: D2 = D0 + D1, L9 = L2 + L5 = D0.
    # L12 cancels to zero across two OBSERVABLE_INCLUDE fragments.
    c = stim.Circuit("""
        M 0 1 2
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        DETECTOR rec[-3] rec[-2]
        DETECTOR rec[-1] rec[-1]
        OBSERVABLE_INCLUDE(12) rec[-2]
        OBSERVABLE_INCLUDE(9) rec[-3]
        OBSERVABLE_INCLUDE(2) rec[-1]
        OBSERVABLE_INCLUDE(5) rec[-3] rec[-1]
        OBSERVABLE_INCLUDE(12) rec[-2]
    """)
    r = Evaluation.from_stim(c).verify_completeness()
    assert r.complete and r.covered_rank == r.determined_rank == 3
    assert r.num_detectors == r.num_observables == 4
    assert r.detector_rank == r.observable_rank == 2
    assert r.intersection_rank == r.observable_rank_mod_detectors == 1
    assert r.detector_dependencies == (ParityRelation((0, 1, 2), ()), ParityRelation((3,), ()))
    assert r.observable_dependencies == (ParityRelation((), (2, 5, 9)), ParityRelation((), (12,)))
    assert r.intersection == (ParityRelation((0,), (2, 5)),)
    assert r.observables_in_detector_span == (9, 12)


@pytest.mark.parametrize("source,expected", [
    ("", ()),
    ("M !0", ((0, True),)),
    ("RX 0\nMX !0", ((0, True),)),
    ("MZZ !0 1", ((0, True),)),
    ("H 0\nMR 0 0", ((1, False),)),
    ("MPAD 0 1", ((0, False), (1, True))),
    ("HERALDED_ERASE(0.5) 0\nM !0", ((0, False), (1, True))),
    ("MPP(0.2) !Z0*Z1 X2*X3", ((0, True),)),
    ("MPP X2*X3 !Z0*Z1", ((1, True),)),
    # Resetting half of a Bell pair discards information, leaving m0 random.
    ("H 0\nCX 0 1\nR 0\nM 1", ()),
])
def test_singleton_parities_from_external_instructions(source, expected):
    r = Evaluation.from_stim(stim.Circuit(source)).verify_completeness()
    assert r.determined_rank == r.missing_rank == len(expected)
    assert set(r.missing_parities) == {MissingParity((m,), sign) for m, sign in expected}
    assert r.complete == (not expected)


def test_feedback_and_inversion_in_repeats():
    c = stim.Circuit("""
        REPEAT 2 {
            R 0 1
            H 0
            M !0
            CX rec[-1] 1
            M !1
        }
        DETECTOR rec[-4] rec[-3]
    """)
    r = Evaluation.from_stim(c).verify_completeness()
    assert r.determined_rank == 2 and r.detector_rank == 1
    assert r.missing_parities == (MissingParity((2, 3), True),)


@pytest.mark.parametrize("annotation", ["DETECTOR", "OBSERVABLE_INCLUDE(3)"])
def test_nondeterminism_is_not_a_coverage_result(annotation):
    c = stim.Circuit(f"H 0\nM 0\n{annotation} rec[-1]")
    with pytest.raises(ValueError, match="non-deterministic"):
        Evaluation.from_stim(c).verify_completeness()


def test_cli_reports_dependencies_and_exits_on_missing_parities(tmp_path, capsys):
    path = tmp_path / "input.stim"
    path.write_text("M 0 !1\nDETECTOR rec[-2]\nDETECTOR rec[-2]\n")
    args = ["verify-completeness", str(path)]
    assert main(args) == 1
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads(json.dumps(asdict(Evaluation.from_stim(path).verify_completeness())))
    assert report["detector_dependencies"] == [{"detectors": [0, 1], "observables": []}]
    assert report["missing_parities"] == [{"measurements": [1], "reference": True}]
    path.write_text(path.read_text() + "OBSERVABLE_INCLUDE(4) rec[-1]\n")
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["complete"]
    path.write_text("H 0\nM 0\nDETECTOR rec[-1]\n")
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2


def test_expansion_limits_are_local_to_completeness(monkeypatch):
    ev = Evaluation.from_stim(stim.Circuit("M 1000000"))
    assert ev.inspect().num_measurements == 1
    with pytest.raises(ValueError, match="column limit"):
        ev.verify_completeness()
    monkeypatch.setattr("lightstim.evaluation._completeness._MAX_WITNESS_TERMS", 2)
    ev = Evaluation.from_stim(stim.Circuit("M 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-2]"))
    assert ev.verify().num_detectors == 2
    with pytest.raises(ValueError, match="witness terms"):
        ev.verify_completeness()
