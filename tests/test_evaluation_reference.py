"""Rebuilding and aligning trusted experiment references for role checks."""

import pytest
import stim

from lightstim import Evaluation
from lightstim.noise.config import NoiseConfig
from lightstim.protocols.cnot_trans import CNOTTransExperiment
from lightstim.protocols.memory import MemoryExperiment
from lightstim.protocols.state_injection import StateInjectionExperiment
from lightstim.qec_code.surface_code.rotated import (
    RotatedSurfaceCode,
    RotatedSurfaceCodeExtractionBlock,
)

from .test_evaluation_completeness import _replace_d20


pytestmark = pytest.mark.smoke


def _memory(cls=MemoryExperiment, **settings):
    return cls(
        qec_patch=RotatedSurfaceCode(distance=3),
        extraction_block_class=RotatedSurfaceCodeExtractionBlock,
        rounds=3, **settings,
    )


def test_rebuild_unfiltered_reference_without_modifying_the_original():
    experiment = _memory(
        z_only=True, live_boundary=True, noise_model="circuit_level_with_idling",
        noise_params=NoiseConfig(p_idle=0.01, p_meas=0.02),
    )
    source = experiment.build()
    builder, tracker = experiment.builder, experiment.tracker
    before = builder.circuit.copy()
    report = Evaluation(source).verify_classification(experiment)
    assert report.status == "correct_but_incomplete"
    assert report.detectors.rank == 16 and report.detectors.reference_rank == 24
    assert experiment.builder is builder and experiment.tracker is tracker
    assert builder.circuit == before and experiment.z_only and experiment.noise_params is not None


def test_disabled_tracking_and_previously_built_circuits():
    experiment = _memory(if_detector=False)
    ev = Evaluation(experiment.build())
    assert ev.circuit.num_detectors == 0
    report = ev.verify_classification(experiment)
    assert report.correct and not report.complete
    assert report.detectors.num_declared == report.observables.num_declared == 0
    assert report.detectors.reference_rank == 24 and report.observables.reference_rank == 1
    assert not experiment.if_detector
    with pytest.raises(TypeError, match="experiment|Experiment"):
        ev.verify_classification(ev.circuit)


def test_uses_fresh_tracker_output_even_if_returned_copy_is_edited():
    class EditedMemory(MemoryExperiment):
        def build(self):
            return _replace_d20(super().build(), (17, 26, 27, 28))

    experiment = _memory(EditedMemory)
    report = Evaluation(experiment.build()).verify_classification(experiment)
    assert report.status == "incorrect"
    assert report.detectors.violations[0].index == 20


@pytest.mark.parametrize("problem", ["missing", "copied_logical", "untracked", "changed_output", "no_output"])
def test_invalid_reference_cannot_certify_user_annotations(problem):
    class InvalidMemory(MemoryExperiment):
        def build(self):
            if problem == "untracked":
                return _memory().build()
            c = super().build()
            if problem == "no_output":
                return None
            if problem == "changed_output":
                modified = c.copy()
                modified.append("X", [2])
                return modified
            if problem == "missing":
                self.builder.circuit = _replace_d20(c, None)
            else:
                c.append("DETECTOR", c[-1].targets_copy(), tag="post-select")
            return self.builder.circuit

    report = Evaluation(_memory().build()).verify_classification(_memory(InvalidMemory))
    assert report.status == "invalid_reference" and report.detail
    assert report.correct is report.complete is None


@pytest.mark.parametrize("change", ["basis", "order", "sign"])
def test_mismatched_measurement_semantics_are_incomparable(change):
    c = _memory().build().flattened()
    k = max(i for i, op in enumerate(c) if op.name == "M")
    targets = c.pop(k).targets_copy()
    if change == "order":
        targets.reverse()
    if change == "sign":
        targets[0] = stim.target_inv(targets[0].value)
    c.insert(k, stim.CircuitInstruction("MX" if change == "basis" else "M", targets))
    report = Evaluation(c).verify_classification(_memory())
    assert report.status == "incomparable" and "24 measurements" in report.detail
    assert report.detectors is report.observables is report.correct is report.complete is None


def test_reference_values_follow_xor_and_nonzero_ideal_signs():
    class SignedReadout(MemoryExperiment):
        def build(self):
            c = super().build()
            k = max(i for i, op in enumerate(c) if op.name == "M")
            targets = c.pop(k).targets_copy()
            targets[0] = stim.target_inv(targets[0].value)
            c.insert(k, stim.CircuitInstruction("M", targets))
            return c

    experiment = _memory(SignedReadout)
    c = experiment.build()
    report = Evaluation(c).verify_classification(experiment)
    assert report.complete and report.detectors.reference_values[20]
    assert report.observables.reference_values == {0: True}
    row = Evaluation(c).inspect().detector_records[20]
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(m - c.num_measurements) for m in row], 0)
    changed = Evaluation(c).verify_classification(experiment)
    assert changed.complete and changed.observables.reference_values == {0: False}


def test_random_parities_do_not_get_a_reference_value():
    c = _replace_d20(_memory().build(), (0,))
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-c.num_measurements)], 3)
    report = Evaluation(c).verify_classification(_memory())
    for group, index in [(report.detectors, 20), (report.observables, 3)]:
        (violation,) = group.violations
        assert violation.index == index and violation.reason == "outside_reference"
        assert violation.residual == (0,)
        assert index not in group.reference_values


def test_heralded_noise_cannot_be_aligned_as_padding():
    c = _memory().build().copy()
    c.append("HERALDED_ERASE", [1], 0.01)
    report = Evaluation(c).verify_classification(_memory())
    assert report.status == "incomparable" and "heralded" in report.detail


@pytest.mark.parametrize("protocol", ["transversal_cnot", "injection"])
def test_qec_experiments_with_multiple_patches_or_postselection(protocol):
    if protocol == "transversal_cnot":
        experiment = CNOTTransExperiment(
            RotatedSurfaceCode, RotatedSurfaceCodeExtractionBlock, {"distance": 3},
        )
    else:
        experiment = StateInjectionExperiment(inject_state="Y", post_select_mode="full_postselection")
    ev = Evaluation(experiment.build())
    report = ev.verify_classification(experiment)
    assert report.status == "correct_and_complete"
    if protocol == "injection":
        assert ev.inspect().tagged_detectors
        assert report.detectors.rank == 23 and report.observables.rank == 1
    else:
        assert report.detectors.rank == 64 and report.observables.rank == 2
