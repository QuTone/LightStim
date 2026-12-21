"""Verify and apply a gap decision independently of final recovery."""

from typing import get_type_hints

import numpy as np
import pymatching
import pytest

from lightstim import Evaluation
from lightstim.evaluation import ComplementaryGap, GapRejection
from lightstim.noise import NoiseConfig
from lightstim.simulation.complementary_gap import GapResult
from lightstim.simulation.decoder_backend import (
    DecoderConfig, PipelineConfig, SimulationPipeline, apply_post_selection, registry,
)
from lightstim.simulation.decoder_backend.external import ExternalDecoder

from .test_evaluation_pipeline import _rotated_memory
from .test_simulation_sampling import _gauge_circuit, _observable_circuit, _pipeline

pytestmark = pytest.mark.smoke


def test_pipeline_gap_annotations_resolve_at_runtime():
    for obj in (PipelineConfig, SimulationPipeline.__init__):
        assert get_type_hints(obj)["soft_postselection"] == GapRejection | None


@pytest.mark.parametrize("workers", [1, 2])
def test_gap_respects_pipeline_gauge_option(workers):
    circuit = _gauge_circuit() + _observable_circuit()
    # Hiding both columns leaves one logical-only mechanism with gap log(3).
    rule = GapRejection(0.5, gap=ComplementaryGap(detector_indices=[]))
    stats = _pipeline(workers, allow_gauge_detectors=True, soft_postselection=rule).run(circuit)
    assert stats.shots == stats.pre_decode_shots == stats.post_selected_shots == 256


def test_inclusive_threshold_distinguishes_tie_lower_bound_and_unresolved():
    results = GapResult(
        gap=np.array([0., 0., 2., 2., 1.5]),
        valid=np.array([True, False, True, True, True]),
        exact=np.array([True, False, False, True, True]),
        preferred_sector=np.array([0, 0, 1, 0, 1], dtype=np.uint8),
    )
    for threshold, exact, expected in [
        (0, False, [1, 0, 1, 1, 1]),
        (2, False, [0, 0, 1, 1, 0]),
        (2, True, [0, 0, 0, 1, 0]),
    ]:
        keep = GapRejection(minimum_gap=threshold, require_exact=exact).keep(results)
        assert keep.dtype == np.bool_
        np.testing.assert_array_equal(keep, expected)


def test_saved_float32_gap_does_not_round_threshold_down():
    results = GapResult(
        gap=np.array([1., 2.], dtype=np.float32),
        valid=np.ones(2, dtype=bool),
        exact=np.ones(2, dtype=bool),
        preferred_sector=np.zeros(2, dtype=np.uint8),
    )
    rule = GapRejection(minimum_gap=1.00000001)
    np.testing.assert_array_equal(rule.keep(results), [False, True])


@pytest.mark.parametrize("value", [-1, True, np.nan, np.inf, pytest.param(10**999, id="overflow")])
def test_invalid_threshold(value):
    with pytest.raises((ValueError, TypeError)):
        GapRejection(minimum_gap=value)


def test_soft_filter_sees_only_hard_survivors_and_keeps_rows_aligned():
    detectors = np.array([[1, 0], [0, 1], [0, 1], [0, 0]], dtype=bool)
    observables = np.array([[0, 0], [0, 1], [1, 0], [0, 0]], dtype=bool)

    def soft_filter(rows):
        np.testing.assert_array_equal(rows, detectors[[1, 3]])
        return rows[:, 1]

    det, obs = apply_post_selection(detectors, observables, [0], [0], soft_filter=soft_filter)
    np.testing.assert_array_equal(det, detectors[[1]])
    np.testing.assert_array_equal(obs, observables[[1]])


@pytest.fixture
def memory():
    return _rotated_memory(
        live_boundary=True, noise_model="circuit_level_with_idling",
        noise_params=NoiseConfig(p_idle=0.01, p_meas=0.01),
    )


def test_verify_gap_inputs_before_sampling(memory, monkeypatch):
    def unexpected_run(*args, **kwargs):
        pytest.fail("Live verification must precede sampling")

    monkeypatch.setattr(SimulationPipeline, "run", unexpected_run)
    ev = Evaluation(memory, postselect_detectors=[19])
    assert ev.available_detector_indices == tuple(range(20))
    with pytest.raises(ValueError, match="available_measurements"):
        _ = Evaluation(_rotated_memory()).available_detector_indices
    full = GapRejection(minimum_gap=2)
    with pytest.warns(UserWarning, match="D20"):
        report = ev.verify(soft_postselection=full)
    assert report.direct_postselection.status == "ok"
    assert report.gap_inputs.status == "violation"
    assert report.gap_inputs.violations[0].index == 20
    with pytest.raises(ValueError, match="D20"):
        ev.run(shots=32, soft_postselection=full, evaluation_mode="live")
    with pytest.raises(ValueError, match="boundary|available_measurements"):
        Evaluation(_rotated_memory()).verify(soft_postselection=full, evaluation_mode="live")
    with pytest.raises(ValueError, match="L1"):
        ev.verify(soft_postselection=GapRejection(minimum_gap=2, gap=ComplementaryGap(observable=1)))


def test_mwpf_gap_with_independent_final_matching(memory):
    pytest.importorskip("mwpf.sinter_decoders")
    ev = Evaluation(memory)
    request = ComplementaryGap(
        decoder=DecoderConfig("mwpf", params={"cluster_node_limit": 50}),
        detector_indices=ev.available_detector_indices,
    )
    rule = GapRejection(2, gap=request)
    det, obs = memory.compile_detector_sampler(seed=17).sample(128, separate_observables=True)
    keep = rule.keep(request.compile(memory).compute(det))
    assert 0 < keep.sum() < len(det)
    graph = pymatching.Matching.from_detector_error_model(memory.detector_error_model(decompose_errors=True))
    result = ev.run(
        shots=len(det), seed=17, decoder="pymatching", evaluation_mode="live", soft_postselection=rule,
    )
    assert result.metrics.accepted == keep.sum()
    assert result.metrics.errors == np.sum(graph.decode_batch(det[keep])[:, 0] != obs[keep, 0])


def _reference(circuit):
    det, obs = circuit.compile_detector_sampler(seed=37).sample(1024, separate_observables=True)
    gap = ComplementaryGap(observable=0, decoder="pymatching", detector_indices=range(20))
    info = gap.compile(circuit).compute(det)
    keep = ~det[:, 19] & info.valid & (info.gap >= 2)
    assert 0 < keep.sum() < (~det[:, 19]).sum() < len(det)
    return GapRejection(minimum_gap=2, gap=gap), det, obs[:, 0], keep


@pytest.mark.parametrize("decoder", [None, "pymatching"])
def test_live_gap_then_full_recovery_or_raw_readout(memory, decoder):
    rule, det, obs, keep = _reference(memory)
    expected_errors = obs[keep]
    if decoder is not None:
        graph = pymatching.Matching.from_detector_error_model(
            memory.detector_error_model(decompose_errors=True)
        )
        expected_errors = expected_errors ^ graph.decode_batch(det[keep])[:, 0]
    result = Evaluation(memory, postselect_detectors=[19]).run(
        shots=len(det), seed=37, decoder=decoder, soft_postselection=rule, evaluation_mode="live",
    )
    assert result.verification.gap_inputs.status == "ok"
    metrics = result.metrics
    assert metrics.accepted == metrics.scored == keep.sum()
    assert metrics.errors == expected_errors.sum()
    assert metrics.acceptance_rate == keep.mean()
    assert metrics.logical_error_rate == expected_errors.mean()


def test_late_failure_flags_do_not_change_live_gap_acceptance(memory, monkeypatch):
    rule, det, obs, accepted = _reference(memory)
    scored = accepted & ~det[:, 20]
    assert 0 < scored.sum() < accepted.sum()

    class TerminalFlags(ExternalDecoder):
        output_type = "observables"

        def decode_batch(self, syndromes):
            np.testing.assert_array_equal(syndromes, det[accepted])
            return np.zeros((len(syndromes), 1), dtype=np.uint8), syndromes[:, 20] == 0

    monkeypatch.setitem(registry._decoder_registry, "test-flags", {"cpu": TerminalFlags})
    ev = Evaluation(memory, postselect_detectors=[19])

    def run(policy):
        return ev.run(
            shots=len(det), seed=37, decoder=DecoderConfig("test-flags", on_decode_failure=policy),
            soft_postselection=rule, evaluation_mode="live",
        ).metrics

    with pytest.warns(UserWarning, match="Decoder discarded"):
        live = run("discard")
    assert live.accepted == accepted.sum()
    assert live.unscored == accepted.sum() - scored.sum()
    assert live.logical_error_rate == obs[scored].mean()
    failed = run("error")
    assert failed.accepted == failed.scored == live.accepted
    assert failed.errors == live.errors + live.unscored


@pytest.mark.parametrize("workers", [1, 2])
def test_pipeline_gap_alone_in_multiple_batches(memory, workers):
    gap = ComplementaryGap(detector_indices=range(20))
    pipeline = SimulationPipeline(
        num_workers=workers, max_shots=135, batch_size=32, max_errors=135, print_progress=False,
        soft_postselection=GapRejection(minimum_gap=2, gap=gap),
    )
    stats = pipeline.run(memory)
    assert stats.shots == 135
    assert 0 < stats.pre_decode_shots == stats.post_selected_shots < stats.shots
    with pytest.raises(NotImplementedError):
        pipeline.enumerate_faults(memory)


def test_empty_accepted_ensemble_has_no_error_rate(memory):
    rule = GapRejection(minimum_gap=1e6, gap=ComplementaryGap(detector_indices=range(20)))
    metrics = Evaluation(memory).run(shots=65, batch_size=32, soft_postselection=rule).metrics
    assert metrics.shots == 65
    assert metrics.accepted == metrics.errors == 0
    assert metrics.logical_error_rate is None
