"""Public sampler and recovery entry points on one noisy memory."""

import numpy as np
import pymatching
import pytest

from lightstim import Evaluation
from lightstim.config.runner import sample_full_postselection
from lightstim.evaluation import ComplementaryGap, GapRejection
from lightstim.noise import NoiseConfig
from lightstim.simulation.decoder_backend import (
    DecodeResult, DecoderConfig, ExperimentTask, SimulationPipeline, apply_post_selection, get_decoder, registry,
)
from lightstim.simulation.simulator import ExperimentTask as LegacyTask
from lightstim.simulation.simulator import QECSimulator
from lightstim.simulation.simulator_backend import compile_sampler

from .test_evaluation_pipeline import _rotated_memory


pytestmark = pytest.mark.smoke
_BUDGET = dict(max_shots=128, max_errors=128, batch_size=128, num_workers=1, seed=817, print_progress=False)


@pytest.fixture(scope="module")
def memory():
    return _rotated_memory(
        live_boundary=True, noise_model="circuit_level_with_idling",
        noise_params=NoiseConfig(p_meas=0.125, p_idle=0.01),
    )


@pytest.mark.parametrize("corrected", [False, True])
def test_zero_is_an_observable_index_even_in_numpy_arrays(memory, corrected):
    with compile_sampler(memory, seed=817) as sample:
        det, obs = sample(128)
    matching = pymatching.Matching.from_detector_error_model(memory.detector_error_model(decompose_errors=True))
    failures = (obs ^ matching.decode_batch(det))[:, 0].astype(bool)
    keep = ~failures if corrected else ~obs[:, 0]
    assert 0 < keep.sum() < len(keep)
    key = "post_select_corrected_observable_indices" if corrected else "post_select_observable_indices"
    for indices in ([0], np.array([0])):
        result = SimulationPipeline(**_BUDGET, **{key: indices}).run(memory)
        assert result.pre_decode_shots == (128 if corrected else keep.sum())
        assert result.post_selected_shots == keep.sum()
        assert result.errors == failures[keep].sum()
    kept, _ = apply_post_selection(det, obs, np.array([0]), np.array([0]))
    np.testing.assert_array_equal(kept, det[~det[:, 0] & ~obs[:, 0]])


def test_reuse_recovery_and_live_gap_across_entry_points(memory):
    task = Evaluation(memory, evaluation_mode="live", postselect_detectors=[19])
    config = DecoderConfig("pymatching")
    gap = ComplementaryGap(decoder=config, detector_indices=task.available_detector_indices)
    assert gap == ComplementaryGap(decoder="pymatching", detector_indices=task.available_detector_indices)
    rule = GapRejection(2, gap=gap)
    result = task.run(shots=128, batch_size=128, seed=817, soft_postselection=rule)
    assert result.decoder == config
    for decoder in (None, config, [config]):
        stats = SimulationPipeline(
            decoder_config=decoder, post_select_detector_indices=[19], soft_postselection=rule, **_BUDGET,
        ).run(memory)
        assert stats.decoder == config.name
        assert stats.pre_decode_shots == result.metrics.accepted
        assert stats.post_selected_shots == result.metrics.scored
        assert stats.errors == result.metrics.errors
    assert task.run(shots=8, decoder=None).decoder is None


def test_legacy_task_can_be_passed_to_both_runners(memory):
    legacy = LegacyTask(memory, {"label": "old"})
    current = ExperimentTask(memory, {"label": "new"})
    tasks = [legacy, current]
    stats = SimulationPipeline(**_BUDGET).run_batch(tasks)
    assert stats.label.tolist() == ["old", "new"]
    assert stats.errors.nunique() == 1
    with pytest.warns(DeprecationWarning):
        simulator = QECSimulator(num_workers=1)
    assert simulator.run_batch(tasks, max_shots=8).shots.tolist() == [8, 8]


def test_legacy_cpu_runner_preserves_decoder_config(memory, monkeypatch):
    class Unresolved:
        def __init__(self, *, columns):
            self.columns = columns

        def compile(self, context):
            assert context.num_observables == self.columns
            return self

        def decode_batch(self, syndromes):
            n = len(syndromes)
            return DecodeResult(np.zeros((n, self.columns), dtype=bool), np.zeros(n, dtype=bool))

    monkeypatch.setitem(registry._decoder_registry, "test-unresolved", {"cpu": Unresolved})
    config = DecoderConfig("test-unresolved", params={"columns": 1}, on_decode_failure="discard")
    with pytest.warns(DeprecationWarning):
        simulator = QECSimulator(num_workers=1)
    row = simulator.run_batch([ExperimentTask(memory)], decoder=config, max_shots=8).iloc[0]
    assert row.pre_decode_shots == 8
    assert row.post_selected_shots == row.errors == 0


@pytest.mark.parametrize("backend", ["gpu", "fpga"])
def test_legacy_cpu_runner_rejects_conflicting_backend(memory, backend):
    with pytest.warns(DeprecationWarning):
        simulator = QECSimulator(num_workers=1)
    with pytest.raises(ValueError, match="backend"):
        simulator.run_batch([ExperimentTask(memory)], decoder=DecoderConfig("pymatching", backend=backend))


def test_run_batch_rejects_extra_task_fields_before_sampling(memory, monkeypatch):
    pipeline = SimulationPipeline(**_BUDGET)
    monkeypatch.setattr(pipeline, "run", lambda *args: pytest.fail("unexpected sampling"))
    with pytest.raises(ValueError):
        pipeline.run_batch([(memory, {}), (memory, {}, DecoderConfig("pymatching"))])


@pytest.mark.parametrize("targets", [None, [0]])
def test_corrected_selection_warns_when_filtering_the_target(memory, targets):
    with pytest.warns(UserWarning, match="target"):
        stats = SimulationPipeline(
            **_BUDGET, post_select_corrected_observable_indices=[0], target_observable_indices=targets,
        ).run(memory)
    assert 0 < stats.post_selected_shots < stats.pre_decode_shots
    assert stats.errors == 0


@pytest.mark.parametrize("invalid", [False, "", {}])
def test_invalid_decoder_cannot_silently_use_default(invalid):
    with pytest.raises(TypeError, match="decoder"):
        SimulationPipeline(decoder_config=invalid)


def test_mutated_failure_policy_is_checked_before_sampling(memory):
    config = DecoderConfig("pymatching")
    pipeline = SimulationPipeline(decoder_config=config, **_BUDGET)
    config.on_decode_failure = "unknown"
    with pytest.raises(ValueError, match="on_decode_failure"):
        pipeline.run(memory)


def test_conflicting_gpu_decoder_options_fail_before_loading_device():
    with pytest.raises(ValueError, match="ms_scaling_factor"):
        get_decoder("bposd", backend="gpu", ms_scaling_factor=0.4, scale_factor=0.7)
    get_decoder("bposd", backend="gpu", ms_scaling_factor=0.4, scale_factor=0.4)
    with pytest.warns(UserWarning, match="error_rate_vec"):
        get_decoder("nv-qldpc-decoder", backend="gpu", error_rate_vec=[0.1])


def test_legacy_resume_argument_warns_about_fresh_run():
    with pytest.warns(UserWarning, match="save_resume_filepath"):
        SimulationPipeline(save_resume_filepath="resume.csv")


@pytest.mark.parametrize("field,value", [
    ("max_shots", -1), ("max_shots", True), ("max_shots", np.nan),
    ("max_errors", -1), ("max_errors", 0.5), ("max_errors", np.inf),
    ("batch_size", 0), ("batch_size", 1.5), ("batch_size", np.bool_(True)),
    ("num_workers", 0), ("num_workers", -1), ("num_workers", False),
])
def test_invalid_budget_rejected_before_sampling(memory, field, value):
    budget = dict(max_shots=8, max_errors=8, batch_size=4, num_workers=1)
    budget[field] = value
    with pytest.raises(ValueError, match=field):
        SimulationPipeline(**budget)
    with pytest.raises(ValueError, match=field):
        sample_full_postselection(memory, **budget)
    pipeline = SimulationPipeline(**_BUDGET)
    setattr(pipeline.config, field, value)
    with pytest.raises(ValueError, match=field):
        pipeline.run(memory)


@pytest.mark.parametrize("field", ["max_shots", "max_errors"])
def test_zero_budget_is_an_explicit_stop_only_for_pipeline(memory, field):
    budget = dict(max_shots=8, max_errors=8, batch_size=4, num_workers=1)
    budget[field] = 0
    stats = SimulationPipeline(**budget, print_progress=False).run(memory)
    assert stats.shots == 0 and stats.logical_error_rate is None
    with pytest.raises(ValueError, match=field):
        sample_full_postselection(memory, **budget)


def test_numpy_integer_budget_preserves_partial_batch(memory):
    budget = dict(max_shots=np.uint64(7), max_errors=np.int64(8),
                  batch_size=np.int64(4), num_workers=np.int64(1))
    assert SimulationPipeline(**budget, print_progress=False).run(memory).shots == 7
    assert sample_full_postselection(memory, **budget)["shots"] == 7


@pytest.mark.parametrize("field", ["progress_poll_interval_sec", "progress_interval_sec"])
def test_nonfinite_intervals_rejected_before_workers_start(field):
    with pytest.raises(ValueError, match=field):
        SimulationPipeline(**{field: np.inf})
