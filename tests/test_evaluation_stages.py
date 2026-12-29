"""Stage selection on a native ancilla-based memory schedule."""

import json
from dataclasses import replace

import numpy as np
import pytest

from lightstim import Evaluation
from lightstim.evaluation import ComplementaryGap, DecisionStage, GapRejection, LogicalIntent
from lightstim.noise import NoiseConfig
from lightstim.protocols.memory import MemoryExperiment
from lightstim.qec_code.surface_code.rotated import RotatedSurfaceCode, RotatedSurfaceCodeExtractionBlock


pytestmark = pytest.mark.smoke

TAGS = ("first", "second", "live-boundary")
STAGES = tuple(DecisionStage(name) for name in TAGS)


def _memory(*, groups=TAGS, p=.02, idle=0):
    exp = MemoryExperiment(
        qec_patch=RotatedSurfaceCode(distance=3),
        extraction_block_class=RotatedSurfaceCodeExtractionBlock, rounds=3, basis="Z",
        round_end_tags=TAGS, postselect_groups=groups, live_boundary=True,
        noise_model="circuit_level_with_idling", noise_params=NoiseConfig(p_meas=p, p_idle=idle),
    )
    circuit = exp.build()
    task = Evaluation(circuit)
    assert task.verify().observable_references == {0: False}
    assert task.verify_classification(exp).status == "correct_and_complete"
    assert task.verify_completeness().complete
    assert not any(v.any() for v in circuit.reference_detector_and_observable_signs())
    assert not circuit.without_noise().compile_detector_sampler().sample(32, append_observables=True).any()
    return circuit


@pytest.fixture(scope="module")
def memory():
    return _memory()


@pytest.mark.parametrize("decoder", [None, "pymatching"])
def test_named_stages_are_one_run_with_nested_denominators(memory, decoder):
    task = Evaluation(memory, stages=STAGES, evaluation_mode="live", decoder=decoder)
    flat = Evaluation(memory, evaluation_mode="live", decoder=decoder)
    settings = dict(shots=701, seed=12, batch_size=103)
    result = task.run(**settings)
    assert result.metrics == flat.run(**settings).metrics
    assert result.verification.postselect_detectors == tuple(range(20))
    assert [s.boundary.end_tick for s in result.verification.stages] == [8, 16, 24]
    assert all(s.status == "ok" for s in result.verification.stages)

    # Independent cumulative masks from the same sequence of batches.
    sampler = memory.compile_detector_sampler(seed=12)
    expected = np.zeros(3, dtype=int)
    for start in range(0, 701, 103):
        det, _ = sampler.sample(min(103, 701 - start), separate_observables=True)
        expected += [int((~det[:, :end].any(axis=1)).sum()) for end in (4, 12, 20)]
    entered = 701
    for row, passed in zip(result.stages, expected, strict=True):
        assert row.entered == entered
        assert row.passed == row.hard_passed == passed
        assert row.conditional_rate == passed / entered
        assert row.cumulative_rate == passed / 701
        assert row.rejected == entered - passed
        entered = passed
    assert result.metrics.accepted == entered
    report = json.loads(json.dumps(result.report(), allow_nan=False))
    assert report["metrics"]["scored"] == entered
    assert report["metrics"]["ler_interval_95"] == list(result.metrics.ler_interval())
    assert report["details"]["verification"]["stages"][0]["status"] == "ok"
    assert report["details"]["stages"][-1]["passed"] == entered
    assert report["provenance"]["seed"] == 12

    early = task.estimate_resources(
        until="live-boundary", result=result, active_qubits=17, stop_on_rejection="immediate",
    )
    late = task.estimate_resources(until="live_boundary", result=result)
    assert early.per_output.ticks == pytest.approx(8 * (701 + sum(expected[:2])) / entered)
    assert early.per_output.qubit_ticks == pytest.approx(17 * early.per_output.ticks)
    assert late.per_output.ticks == pytest.approx(24 * 701 / entered)
    tail = task.estimate_resources(result=result, stop_on_rejection="immediate")
    assert tail.per_output.ticks == pytest.approx(early.per_output.ticks + 1)


def test_unknown_rates_and_zero_acceptance():
    task = Evaluation(_memory(p=1), stages=STAGES, evaluation_mode="live", decoder=None)
    result = task.run(shots=12, batch_size=5)
    assert [row.conditional_rate for row in result.stages] == [0, None, None]
    assert result.metrics.ler_interval() is result.metrics.logical_error_rate is None
    cost = task.estimate_resources(result=result, stop_on_rejection="immediate")
    assert cost.per_attempt.ticks == 8 and cost.per_output is None
    json.dumps(result.report(), allow_nan=False)


def test_terminal_gap_applies_only_to_hard_survivors():
    circuit = _memory(idle=.003)
    policy = GapRejection(1e6, gap=ComplementaryGap(detector_indices=range(20)))
    task = Evaluation(circuit, stages=STAGES, evaluation_mode="live")
    for decoder in (None, "pymatching"):
        result = task.run(shots=80, batch_size=33, decoder=decoder, soft_postselection=policy)
        assert result.stages[-1].hard_passed > 0
        assert result.stages[-1].passed == result.metrics.accepted == 0
        assert task.estimate_resources(result=result).per_output is None
    with pytest.raises(ValueError, match="Gap rejection"):
        task.run(shots=2, soft_postselection=GapRejection(2))


def test_deadline_checked_even_when_final_detector_union_is_available(memory):
    stages = (DecisionStage("first", "second"), DecisionStage("second", "first"), STAGES[2])
    task = Evaluation(memory, stages=stages)
    audit = task.verify_causality()
    assert audit.direct_postselection.status == "ok"
    assert audit.stages[0].status == audit.status == "violation"
    with pytest.raises(ValueError, match="stage 'first'"):
        task.run(shots=10, evaluation_mode="live")
    with pytest.warns(UserWarning, match="stage 'first'"):
        result = task.run(shots=10, decoder=None)
    assert result.verification.causality == audit
    assert result.report()["details"]["verification"]["causality_status"] == "violation"
    with pytest.raises(ValueError, match="live result"):
        task.estimate_resources(result=result)
    with pytest.raises(ValueError, match="logical delivery"):
        Evaluation(_memory(groups=None), stages=[DecisionStage(16, [0])],
                   logical_intent=LogicalIntent("+Z", delivery_tick=15)).verify(evaluation_mode="live")


@pytest.mark.parametrize("action", ["run", "verify"])
def test_cli_reports_the_stage_violation_even_when_final_inputs_pass(memory, tmp_path, capsys, action):
    from lightstim.evaluation.__main__ import main

    path = tmp_path / "staged.stim"
    memory.to_file(path)
    args = [action, str(path), "--decision-stage", "first=second",
            "--decision-stage", "second=first", "--decision-stage", "live-boundary"]
    if action == "run":
        args += ["--shots", "8", "--decoder", "none"]
    with pytest.warns(UserWarning, match="stage 'first'"):
        assert main(args) == (1 if action == "verify" else 0)
    data = json.loads(capsys.readouterr().out)
    check = data["verification"] if action == "run" else data
    assert check["direct_postselection"]["status"] == "ok"
    assert check["causality_status"] == check["stages"][0]["status"] == "violation"


def test_stage_after_live_marker_cannot_use_even_early_records(memory):
    c = memory.copy()
    c.append("TICK", tag="too-late")
    task = Evaluation(c, stages=[DecisionStage("too-late", list(range(20)))])
    audit = task.verify_causality()
    assert audit.direct_postselection.status == "ok"
    assert audit.stages[0].after_live_boundary
    assert audit.status == "violation"
    with pytest.raises(ValueError, match="after the live boundary"):
        task.verify(evaluation_mode="live")
    with pytest.warns(UserWarning, match="after the live boundary"):
        task.verify(evaluation_mode="diagnostic")


def test_partial_visibility_and_live_fault_policy(memory):
    restricted = Evaluation(memory, stages=STAGES, available_records=range(1, 24))
    assert restricted.verify_causality().status == "violation"
    named = Evaluation(memory, stages=STAGES, evaluation_mode="live", decoder=None)
    flat = Evaluation(memory, evaluation_mode="live", decoder=None)
    a = named.verify_fault_tolerance(max_order=1)
    b = flat.verify_fault_tolerance(max_order=1)
    assert a.status == b.status
    assert a.enumeration.accepted_mass == b.enumeration.accepted_mass


def test_explicit_tick_and_group_with_declared_delivery():
    c = _memory(groups=("prep", None, None))
    task = Evaluation(c, evaluation_mode="live", stages=[DecisionStage(np.int64(7), "prep")],
                      logical_intent=LogicalIntent("+Z", delivery_tick="live-boundary"))
    result = task.run(shots=50)
    json.dumps(result.report(), allow_nan=False)
    with pytest.raises(ValueError, match="precedes logical delivery"):
        task.estimate_resources(result=result, until="first")
    assert task.estimate_resources(until="first").full_run.ticks == 8
    assert task.estimate_resources(result=result, until="delivery").full_run.ticks == 24


def test_invalid_stages_and_mismatched_costs(memory):
    for stages, reason in [
        ([DecisionStage("absent")], "exactly one"),
        ([DecisionStage("first", "absent")], "No detector group"),
        (STAGES[:1], "omit tagged"),
        (STAGES[::-1], "increasing"),
        ([STAGES[0], DecisionStage("second", "first")], "multiple stages"),
    ]:
        with pytest.raises(ValueError, match=reason):
            Evaluation(memory, stages=stages)
    with pytest.raises(ValueError, match="either stages"):
        Evaluation(memory, stages=STAGES, postselect_detectors=[])
    task = Evaluation(memory, stages=STAGES, evaluation_mode="live")
    result = task.run(shots=30)
    with pytest.raises(ValueError, match="precedes the last decision"):
        task.estimate_resources(result=result, until="first")
    with pytest.raises(ValueError, match="manual"):
        task.estimate_resources(result=result, acceptance_rate=.5)
    with pytest.raises(ValueError, match="settings do not match"):
        Evaluation(_memory(p=.001), stages=STAGES).estimate_resources(result=result)
    with pytest.raises(ValueError, match="live acceptance"):
        task.estimate_resources(result=replace(result, metrics=replace(result.metrics, accepted=0)))
    with pytest.raises(ValueError, match="Immediate"):
        task.estimate_resources(stop_on_rejection="immediate")
    with pytest.raises(ValueError, match="stop_on_rejection"):
        task.estimate_resources(result=result, stop_on_rejection="always")
