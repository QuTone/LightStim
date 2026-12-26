"""Scoring and export checks on a three-round rotated memory."""

import csv
import json
import math

import numpy as np
import pandas as pd
import pytest
import stim

from lightstim.config.runner import sample_full_postselection
from lightstim.noise import NoiseConfig
from lightstim.protocols.memory import MemoryExperiment
from lightstim.qec_code.surface_code.rotated import RotatedSurfaceCode, RotatedSurfaceCodeExtractionBlock
from lightstim.simulation.decoder_backend import DecoderConfig, ExperimentTask, SimulationPipeline, registry
from lightstim.simulation.decoder_backend._accounting import count_batch
from lightstim.simulation.decoder_backend.external import ExternalDecoder


pytestmark = pytest.mark.smoke
_BUDGET = dict(max_shots=17, max_errors=17, batch_size=4)


@pytest.fixture(scope="module")
def rejected():
    # Flipping every measurement makes the first Z check fire on each shot.
    return MemoryExperiment(
        qec_patch=RotatedSurfaceCode(distance=3),
        extraction_block_class=RotatedSurfaceCodeExtractionBlock,
        rounds=3, basis="Z", noise_model="circuit_level_with_idling",
        noise_params=NoiseConfig(p_meas=1),
    ).build()


@pytest.fixture(scope="module")
def sparse(rejected):
    # Relabel the tracker's logical parity as L3 inside a repeated annotation.
    clean = rejected.without_noise()
    assert clean[-1].name == "OBSERVABLE_INCLUDE"
    fragment = stim.Circuit()
    fragment.append("OBSERVABLE_INCLUDE", clean[-1].targets_copy(), 3)
    return clean[:-1] + fragment * 3


def pipeline(workers=1, **kwargs):
    return SimulationPipeline(
        **_BUDGET, num_workers=workers, progress_poll_interval_sec=0.01, print_progress=False, **kwargs,
    )


@pytest.mark.parametrize("workers", [1, 2])
def test_empty_denominator_differs_from_zero_errors(rejected, workers):
    sim = pipeline(workers, post_select_detector_indices=[0])
    empty = sim.run(rejected)
    assert empty.shots == 17
    assert empty.pre_decode_shots == empty.post_selected_shots == empty.errors == 0
    assert empty.post_selection_rate == 0
    assert empty.logical_error_rate is None
    clean = sim.run(rejected.without_noise())
    assert clean.post_selected_shots == 17
    assert clean.logical_error_rate == 0
    assert math.isnan(sample_full_postselection(rejected, num_workers=workers, **_BUDGET)["logical_error_rate"])


def test_no_attempts_has_no_selection_rate(rejected):
    stats = SimulationPipeline(max_shots=0, num_workers=1, print_progress=False).run(rejected)
    assert stats.shots == 0
    assert stats.post_selection_rate is stats.logical_error_rate is None


@pytest.mark.parametrize("batch_size", [0, -1])
def test_nonpositive_batch_size_rejected(rejected, batch_size):
    with pytest.raises(ValueError, match="batch_size"):
        SimulationPipeline(batch_size=batch_size, num_workers=1).run(rejected)


def test_no_observables_requires_a_separate_loss(rejected):
    circuit = rejected.without_noise()[:-1]
    assert circuit.num_observables == 0
    sim = pipeline(workers=2)
    with pytest.raises(ValueError, match="at least one target observable"):
        sim.run(circuit)
    with pytest.raises(ValueError, match="at least one target observable"):
        sample_full_postselection(circuit, **_BUDGET)
    report = sim.enumerate_faults(circuit, max_order=0, loss=lambda bits, axes: 0.25)
    assert report.conditional_loss == 0.25


@pytest.mark.parametrize("targets", [[], [-1], [3, 3], [0], [4], [True], [3.0]])
def test_invalid_target_rejected_before_sampling(sparse, targets):
    settings = dict(target_observable_indices=targets, observable_failure_mode="parity")
    with pytest.raises(ValueError, match="target_observable_indices"):
        pipeline(workers=2, **settings).run(sparse)
    with pytest.raises(ValueError, match="target_observable_indices"):
        sample_full_postselection(sparse, **_BUDGET, **settings)
    with pytest.raises(ValueError, match="target_observable_indices"):
        pipeline(**settings).enumerate_faults(sparse, max_order=0)


@pytest.mark.parametrize("key,indices", [
    ("post_select_detector_indices", [-1]),
    ("post_select_detector_indices", [24]),
    ("post_select_observable_indices", [0]),
    ("post_select_observable_indices", [-1]),
    ("post_select_corrected_observable_indices", [0]),
    ("post_select_corrected_observable_indices", [-1]),
])
def test_filters_require_declared_ids(sparse, key, indices):
    sim = pipeline(workers=2, **{key: indices})
    with pytest.raises(ValueError, match=key):
        sim.run(sparse)
    with pytest.raises(ValueError, match=key):
        sim.enumerate_faults(sparse, max_order=0)


def test_empty_filters_and_custom_loss_on_sparse_observables(sparse):
    sim = pipeline(post_select_detector_indices=[], post_select_observable_indices=[],
                   post_select_corrected_observable_indices=[])
    assert sim.run(sparse).post_selected_shots == 17
    report = sim.enumerate_faults(sparse, max_order=0, loss=lambda bits, axes: float(len(bits) == 1))
    assert report.conditional_loss == 1
    report = pipeline(target_observable_indices=[]).enumerate_faults(
        sparse, max_order=0, loss=lambda bits, axes: float(not bits),
    )
    assert report.conditional_loss == 1


@pytest.mark.parametrize("width,targets", [(0, None), (1, []), (1, [0, 0])])
def test_count_batch_requires_a_nonempty_set_of_targets(width, targets):
    with pytest.raises(ValueError, match="target_observable_indices"):
        count_batch(
            obs_filtered=np.zeros((3, width), dtype=bool),
            pred_packed=np.zeros((3, 1), dtype=np.uint8),
            post_select_corrected_observable_indices=None,
            target_observable_indices=targets,
            observable_failure_mode="parity",
        )


def test_sparse_targets_and_discarded_predictions(sparse, monkeypatch):
    class FailedDecoder(ExternalDecoder):
        output_type = "observables"

        def decode_batch(self, syndromes):
            predictions = np.zeros((len(syndromes), 4), dtype=np.uint8)
            predictions[:, 0] = 1  # Only an undeclared padding column flips.
            return predictions, np.zeros(len(syndromes), dtype=bool)

    monkeypatch.setitem(registry._decoder_registry, "failed", {"cpu": FailedDecoder})
    for targets in (None, [np.int64(3)]):
        sim = pipeline(decoder_config=DecoderConfig("failed", on_decode_failure="ignore"),
                       target_observable_indices=targets)
        assert sim.run(sparse).logical_error_rate == 0
        assert sample_full_postselection(sparse, target_observable_indices=targets, **_BUDGET)["errors"] == 0

    sim = pipeline(decoder_config=DecoderConfig("failed", on_decode_failure="discard"))
    snapshots = []
    reporter = sim._make_progress_reporter()
    monkeypatch.setattr(reporter, "emit", lambda snapshot, **kw: snapshots.append(snapshot))
    monkeypatch.setattr(sim, "_make_progress_reporter", lambda: reporter)
    stats = sim.run(sparse)
    assert stats.pre_decode_shots == 17
    assert stats.post_selected_shots == snapshots[-1].shots_kept == 0
    assert stats.logical_error_rate is snapshots[-1].ler is None


@pytest.mark.parametrize("key", [
    "shots", "errors", "logical_error_rate", "pre_decode_shots", "post_selected_shots",
    "post_selection_rate", "seconds", "decoder", "accepted", "rejected", "acceptance",
])
def test_batch_rejects_reserved_metadata_before_first_task(rejected, monkeypatch, key):
    sim = pipeline()
    monkeypatch.setattr(sim, "run", lambda *args: pytest.fail("started sampling"))
    with pytest.raises(ValueError, match=key):
        sim.run_batch([ExperimentTask(rejected), (rejected, {key: 99})])


@pytest.mark.parametrize("fmt", ["csv", "json"])
def test_batch_exports_undefined_and_measured_zero_separately(rejected, tmp_path, fmt):
    path = tmp_path / f"results.{fmt}"
    sim = pipeline(post_select_detector_indices=[0], output_dir=tmp_path, output_filename=path.name,
                   output_format=fmt)
    frame = sim.run_batch([(rejected, {"p": 1}), ExperimentTask(rejected.without_noise(), {"p": 0})])
    assert frame["p"].tolist() == [1, 0]
    assert frame["pre_decode_shots"].tolist() == frame["post_selected_shots"].tolist() == [0, 17]
    assert pd.isna(frame.loc[0, "logical_error_rate"])
    assert frame.loc[1, "logical_error_rate"] == 0
    if fmt == "json":
        rows = json.loads(path.read_text())
        assert rows[0]["logical_error_rate"] is None
    else:
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert rows[0]["logical_error_rate"] == ""
    assert float(rows[1]["logical_error_rate"]) == 0
