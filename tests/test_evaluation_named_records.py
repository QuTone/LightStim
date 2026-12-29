"""Inspect native schedules and test tag parsing on external Stim annotations.

Small direct Stim inputs isolate the interchange format, including duplicate
labels in nested repeats and malformed tags a builder would reject.
"""

from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest
import stim

from lightstim import Evaluation
from lightstim.analysis.faults import FaultEnumerator
from lightstim.evaluation._delivery_prefix import delivery_prefix
from lightstim.evaluation._records import BoundaryInfo, analyze_records
from lightstim.ir.tracker_readout import _ReadoutParities
from lightstim.simulation.decoder_backend import get_post_select_detector_indices

from .test_evaluation_pipeline import _rotated_memory


pytestmark = pytest.mark.smoke


def test_named_live_boundary_matches_delivery_prefix_and_layer_count():
    circuit = _rotated_memory(live_boundary=True)
    task = Evaluation(circuit)
    index = task.inspect()
    live = index.resolve_boundary("live-boundary")
    assert live == BoundaryInfo("live-boundary", 23, 24)
    assert live.end_tick == task.estimate_resources(until="live_boundary").full_run.ticks
    assert index.resolve_boundary(15).available_measurements == index.resolve_boundary(16).available_measurements
    for i in range(circuit.num_ticks):
        prefix, tag = delivery_prefix(circuit, i)
        assert index.resolve_boundary(i) == BoundaryInfo(tag, i, prefix.num_measurements)
    with pytest.raises(FrozenInstanceError):
        live.tick = 0


def test_discover_named_ticks_and_detector_groups_in_execution_order():
    circuit = stim.Circuit("""
        TICK[start]
        REPEAT 2 {
            M 0
            DETECTOR[post-select] rec[-1]
            TICK
            REPEAT 2 {
                M 1
                DETECTOR[post-select:check] rec[-1]
                TICK[round]
            }
        }
        M 2 3
        DETECTOR[other] rec[-2]
        DETECTOR[post-select:end] rec[-1]
        TICK[output]
    """)
    index = Evaluation(circuit).inspect()
    assert index.boundaries == (
        BoundaryInfo("start", 0, 0),
        BoundaryInfo("round", 2, 2), BoundaryInfo("round", 3, 3),
        BoundaryInfo("round", 5, 5), BoundaryInfo("round", 6, 6),
        BoundaryInfo("output", 7, 8),
    )
    assert index.resolve_boundary(1) == BoundaryInfo("", 1, 1)
    assert index.resolve_boundary("output") == index.resolve_boundary(7)
    for key in ("round", "missing", 8, -1, True, 2.0, None, "", "   "):
        with pytest.raises(ValueError):
            index.resolve_boundary(key)
        with pytest.raises(ValueError):
            delivery_prefix(circuit, key)
    assert index.detector_groups == {"check": (1, 2, 4, 5), "end": (7,)}
    with pytest.raises(TypeError):
        index.detector_groups["check"] = (0,)
    assert index.tagged_detectors == (0, 1, 2, 3, 4, 5, 7)
    assert get_post_select_detector_indices(circuit) == list(index.tagged_detectors)
    assert get_post_select_detector_indices(circuit, "post-select:check") == [1, 2, 4, 5]
    assert get_post_select_detector_indices(circuit, "other") == [6]


@pytest.mark.parametrize("tag", ["post-select:", "post-select:  "])
def test_empty_detector_groups_do_not_silently_disable_postselection(tag):
    circuit = stim.Circuit(f"M 0\nDETECTOR[{tag}] rec[-1]")
    for parse in (analyze_records, get_post_select_detector_indices):
        with pytest.raises(ValueError, match="postselect_group"):
            parse(circuit)


def test_named_detector_filters_match_across_record_analysis_and_fault_backends():
    circuit = stim.Circuit("""
        R 0 1
        X_ERROR(.25) 0
        X_ERROR(.05) 1
        M 0
        DETECTOR[post-select:check] rec[-1]
        TICK[live-boundary]
        M 1
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    task = Evaluation(circuit, evaluation_mode="live")
    assert task.verify().postselect_detectors == (0,)
    assert task.inspect().detector_groups["check"] == (0,)
    with pytest.warns(UserWarning, match="overrides"):
        assert Evaluation(circuit, postselect_detectors=[]).verify().postselect_detectors == ()
    # Readout role resolution must also recognize an earlier named check.
    tracker = SimpleNamespace(total_measurements=2, logical_history=())
    assert _ReadoutParities(tracker, circuit).contains(1 << 0, selected=True)
    for backend in ("clifford", "born"):
        report = FaultEnumerator(circuit, backend=backend).enumerate(max_order=2)
        assert report.accepted_mass == pytest.approx(.75)
        assert report.conditional_loss == pytest.approx(.05)
