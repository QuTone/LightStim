"""Executable first-use examples and compatibility of the public entry points."""

import json
from pathlib import Path
import re

import pytest
import stim

import lightstim
from lightstim import Evaluation
from lightstim.evaluation import ComplementaryGap, GapRejection, LogicalIntent
from lightstim.simulation.decoder_backend import DecoderConfig, SimulationPipeline

from .test_evaluation_pipeline import _rotated_memory


pytestmark = pytest.mark.smoke


@pytest.mark.parametrize("page", ["docs/pypi.md", "README.md", "docs/getting_started.md"])
def test_first_example_in_fresh_namespace(page):
    source = (Path(__file__).parents[1] / page).read_text(encoding="utf-8")
    block = re.search(r"^```python\n(.+?)\n```", source, re.MULTILINE | re.DOTALL)
    namespace = {}
    exec(compile(block[1], page, "exec"), namespace)
    result = namespace["result"]
    assert result.verification.observable_references == {0: False}
    assert result.verification.causality.status == "ok"
    assert result.metrics.accepted == result.metrics.scored == 256
    assert result.metrics.errors == 0


def test_one_snapshot_from_native_circuit_file_and_compatibility_constructor(tmp_path):
    from lightstim.evaluation import Evaluation as SubmoduleEvaluation
    from lightstim.noise import NoiseConfig, NoiseInjector

    assert "Evaluation" in dir(lightstim)
    assert SubmoduleEvaluation is Evaluation
    clean = _rotated_memory(live_boundary=True)
    path = tmp_path / "memory.stim"
    clean.to_file(path)
    noise = NoiseInjector.from_circuit_level_with_idling(
        NoiseConfig(p_meas=.01, p_idle=.01), list(range(clean.num_qubits)),
    )
    options = dict(noise_injector=noise, postselect_detectors=[19])
    task = Evaluation(clean, **options, evaluation_mode="live")
    gap = GapRejection(2, gap=ComplementaryGap(detector_indices=task.available_detector_indices))
    run = dict(shots=512, seed=817, soft_postselection=gap)
    expected = task.run(**run)
    assert expected.verification.causality == task.verify_causality(soft_postselection=gap)
    assert expected.decoder == DecoderConfig("pymatching")
    for source in (path, str(path), stim.Circuit(path.read_text())):
        old = Evaluation.from_stim(source, **options)
        assert old.run(**run, evaluation_mode="live", decoder=expected.decoder) == expected
        assert old.evaluation_mode == "diagnostic"
    assert Evaluation(path, **options, evaluation_mode="live").run(**run) == expected
    with pytest.raises(ValueError, match="conflicts"):
        task.run(**run, evaluation_mode="diagnostic")
    raw = task.run(**run, decoder=None)
    assert raw.decoder is None and raw.metrics.accepted == expected.metrics.accepted
    assert task.decoder == expected.decoder and task.run(**run) == expected

    # The lower-level default None means PyMatching. Match the fixed-shot budget.
    stats = SimulationPipeline(
        decoder_config=None, max_shots=512, max_errors=512, num_workers=1, seed=817,
        post_select_detector_indices=[19], soft_postselection=gap, print_progress=False,
    ).run(task.circuit)
    assert stats.post_selected_shots == expected.metrics.scored
    assert stats.errors == expected.metrics.errors
    assert stats.ler_interval() == expected.metrics.ler_interval()


def test_gap_can_violate_causality_even_when_direct_selection_passes():
    task = Evaluation(_rotated_memory(live_boundary=True), postselect_detectors=[19])
    with pytest.warns(UserWarning, match="Gap rejection"):
        report = task.verify(soft_postselection=GapRejection(2))
    assert report.direct_postselection.status == "ok"
    assert report.causality.status == "violation"
    assert report.causality.gap_inputs.violations[0].index == 20
    with pytest.warns(UserWarning, match="Gap rejection"):
        result = task.run(shots=16, soft_postselection=GapRejection(2))
    assert result.details["verification"]["causality_status"] == "violation"


@pytest.mark.parametrize("target", ["+Z", "-Z"])
def test_report_distinguishes_requested_state_from_verified_parities(target):
    intent = LogicalIntent(target, delivery_tick="live-boundary")
    result = Evaluation(_rotated_memory(live_boundary=True), logical_intent=intent).run(shots=8)
    check = json.loads(json.dumps(result.report(), allow_nan=False))["details"]["verification"]
    assert check["causality_status"] == "ok"
    assert check["declared_logical_intent"] == intent.to_dict()
    assert check["logical_intent_status"] == "not_checked"
    assert result.metrics.errors == 0
