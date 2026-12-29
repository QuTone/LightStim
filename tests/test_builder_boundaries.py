"""Boundary names and detector groups preserve the physical memory schedule."""

import pytest
import stim

from lightstim import Evaluation
from lightstim.ir.builder import CircuitBuilder
from lightstim.ir.qec_system import QECSystem
from lightstim.ir.tracker import SyndromeTracker
from lightstim.noise import NoiseConfig
from lightstim.protocols.memory import MemoryExperiment
from lightstim.qec_code.surface_code.rotated import RotatedSurfaceCode, RotatedSurfaceCodeExtractionBlock


pytestmark = pytest.mark.smoke


def _memory(**settings):
    exp = MemoryExperiment(
        qec_patch=RotatedSurfaceCode(distance=3),
        extraction_block_class=RotatedSurfaceCodeExtractionBlock,
        **settings,
    )
    c = exp.build()
    exp.atomic_operations.validate(c)
    return c


def _builder():
    system = QECSystem()
    system.add_patch(RotatedSurfaceCode(distance=3), name="block")
    b = CircuitBuilder(SyndromeTracker(system.num_qubits, 1), system)
    b.initialize({q: "Z" for q in system.data_indices}, system.num_qubits)
    return b, RotatedSurfaceCodeExtractionBlock(system).circuit


def test_mark_an_existing_tick_updates_trace_and_rejects_conflicts():
    b, _ = _builder()
    layer = stim.Circuit()
    layer.append("Z", [min(b.system.data_indices)])
    layer.append("TICK")
    b.apply_unitary_block(layer)
    original = b.circuit.copy()
    b.mark_boundary("prepared")
    b.mark_boundary("prepared")
    assert b.circuit.num_ticks == original.num_ticks
    assert b.circuit.without_tags() == original
    assert b.circuit[-1].tag == "prepared"
    b.atomic_operations.validate(b.circuit)
    for name in ("other", "live-boundary", " ", None, "SE_start", "noiseless"):
        with pytest.raises(ValueError):
            b.mark_boundary(name)
        assert b.circuit[-1].tag == "prepared"
    b.circuit.append("TICK")
    with pytest.raises(ValueError, match="Duplicate"):
        b.mark_boundary("prepared")
    assert not b.circuit[-1].tag


@pytest.mark.parametrize("noise_model", ["circuit_level", "circuit_level_with_idling"])
def test_round_names_preserve_syndrome_readout_noise_and_trace(noise_model):
    settings = dict(rounds=5, live_boundary=True, noise_model=noise_model,
                    noise_params=NoiseConfig(p_idle=.01, p_meas=.02))
    original = _memory(**settings)
    tagged = _memory(**settings,
                     round_end_tags=["prep", None, "check", None, "live-boundary"],
                     postselect_groups=["first", None, "middle", "last", "last"])
    assert tagged.num_ticks == original.num_ticks == 40
    assert tagged.num_measurements == original.num_measurements == 49
    assert tagged.flattened().without_tags() == original.flattened().without_tags()
    assert [op.tag for op in tagged.flattened() if op.name == "DETECTOR"] == (
        ["post-select:first"] * 4 + [""] * 8 + ["post-select:middle"] * 8
        + ["post-select:last"] * 16 + [""] * 4
    )
    ticks = [op.tag for op in tagged.flattened() if op.name == "TICK"]
    assert (ticks[7], ticks[23], ticks[39]) == ("prep", "check", "live-boundary")
    assert ticks.count("SE_start") == 5

    # Each round measures eight ancillas. Z memory fixes four initial
    # syndromes, eight differences per subsequent round and four final checks.
    task = Evaluation(tagged)
    assert task.verify().observable_references == {0: False}
    assert task.inspect().tagged_detectors == (*range(4), *range(12, 36))
    assert task.inspect().live_boundary == 40
    ideal = tagged.without_noise()
    assert not any(bits.any() for bits in ideal.reference_detector_and_observable_signs())
    assert not ideal.compile_detector_sampler().sample(32, append_observables=True).any()
    report = task.verify_completeness()
    assert report.complete and report.detector_rank == 40
    assert report.covered_rank == ideal.count_determined_measurements() == 41


def test_scalar_annotations_preserve_repeated_body():
    b, unit = _builder()
    b.apply_syndrome_extraction(unit, rounds=20, end_tag="ready", postselect_group="all-rounds")
    with pytest.raises(ValueError, match="following TICK"):
        b.to_stim_circuit()
    with pytest.raises(ValueError, match="following TICK"):
        b.build_noisy_circuit(NoiseConfig())
    b.apply_data_readout()
    c = b.to_stim_circuit()
    b.atomic_operations.validate(c)
    assert [op.repeat_count for op in c if isinstance(op, stim.CircuitRepeatBlock)] == [18]
    assert c.num_ticks == 20 * 8
    assert [op.tag for op in c if op.name == "TICK"][-1] == "ready"
    assert len(Evaluation(c).inspect().tagged_detectors) == 4 + 8 * 19


def test_following_boundary_has_to_be_at_the_requested_position():
    b, unit = _builder()
    b.apply_syndrome_extraction(unit, end_tag="ready")
    with pytest.raises(ValueError, match="following TICK"):
        b.apply_syndrome_extraction(unit)
    b.circuit.append("TICK")
    with pytest.raises(ValueError, match="Conflicting TICK"):
        b.mark_live_boundary()
    b.apply_data_readout()
    c = b.to_stim_circuit()
    assert Evaluation(c).inspect().resolve_boundary("ready").tick == 7
    b.atomic_operations.validate(c)


def test_multiple_round_tags_split_only_the_needed_repetitions():
    c = _memory(rounds=12, round_end_tags=[None] * 4 + ["early"] + [None] * 7,
                postselect_groups=["early"] * 5 + ["late"] * 7)
    assert [op.repeat_count for op in c if isinstance(op, stim.CircuitRepeatBlock)] == [3, 1, 6]
    records = Evaluation(c).inspect()
    assert records.resolve_boundary("early").available_measurements == 40
    assert records.detector_groups["early"] == tuple(range(36))
    assert records.detector_groups["late"] == tuple(range(36, 92))


def test_round_labels_without_annotation_tracking():
    tags = [None, "part", None, "finished"]
    c = _memory(rounds=4, if_detector=False, round_end_tags=tags)
    assert c.num_ticks == 32 and c.num_detectors == 0
    assert [op.tag for op in c.flattened() if op.name == "TICK"][7::8] == ["", "part", "", "finished"]


@pytest.mark.parametrize("tag", ["end", "delivery", "live_boundary", "a=b"])
def test_native_boundaries_cannot_shadow_selectors(tag):
    with pytest.raises(ValueError, match="selector"):
        _memory(rounds=2, round_end_tags=[tag, None])


@pytest.mark.parametrize("name", ["all", "tagged", "none", "1", "1,2"])
def test_native_groups_cannot_shadow_selectors(name):
    with pytest.raises(ValueError, match="Detector group"):
        _memory(rounds=2, postselect_groups=[name, None])


@pytest.mark.parametrize("settings", [
    dict(round_end_tags=["wrong-length"]),
    dict(round_end_tags=["a", "a"]),
    dict(round_end_tags=["SE_start", None]),
    dict(round_end_tags=[None, "conflict"], live_boundary=True),
    dict(round_end_tags=["live-boundary", None], live_boundary=True),
    dict(postselect_groups=["a", " "]),
    dict(postselect_groups="ab"),
    dict(postselect_groups=["a", None], if_detector=False),
])
def test_bad_memory_labels_are_not_silently_ignored(settings):
    with pytest.raises(ValueError):
        _memory(rounds=2, **settings)


@pytest.mark.parametrize("rounds", [-1, 0.5, False, True])
def test_invalid_extraction_rounds_rejected_before_changing_circuit(rounds):
    builder, chunk = _builder()
    before = builder.circuit.copy()
    with pytest.raises(ValueError, match="rounds"):
        builder.apply_syndrome_extraction(circuit_chunk=chunk, rounds=rounds)
    assert builder.circuit == before


def test_integer_zero_extraction_rounds_remain_a_noop():
    builder, chunk = _builder()
    before = builder.circuit.copy()
    builder.apply_syndrome_extraction(circuit_chunk=chunk, rounds=0)
    assert builder.circuit == before
