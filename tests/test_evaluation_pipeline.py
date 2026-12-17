"""End-to-end checks for evaluating annotated Stim circuits."""

import pytest
import stim

from lightstim import Evaluation
from lightstim.evaluation import RecordViolation
from lightstim.ir.builder import CircuitBuilder
from lightstim.noise.config import NoiseConfig
from lightstim.protocols.memory import MemoryExperiment
from lightstim.qec_code.surface_code.rotated import (
    RotatedSurfaceCode,
    RotatedSurfaceCodeExtractionBlock,
)
from lightstim.simulation.decoder_backend import DecoderConfig, SimulationPipeline

from .test_clifft_backend import clifft_python


pytestmark = pytest.mark.smoke


def test_mark_live_boundary_is_idempotent():
    builder = CircuitBuilder(tracker=None, system_config=None, if_detector=False)
    builder.circuit = stim.Circuit("M 0\nTICK")
    builder.mark_live_boundary()
    builder.mark_live_boundary()
    assert builder.circuit == stim.Circuit("M 0\nTICK[live-boundary]")


@pytest.mark.parametrize("source", ["", "M 0", "TICK[SE_start]", "TICK[noiseless]"])
def test_mark_live_boundary_preserves_missing_or_reserved_ticks(source):
    builder = CircuitBuilder(tracker=None, system_config=None, if_detector=False)
    builder.circuit = stim.Circuit(source)
    with pytest.raises(ValueError, match="TICK"):
        builder.mark_live_boundary()
    assert builder.circuit == stim.Circuit(source)


def _rotated_memory(**options):
    return MemoryExperiment(
        qec_patch=RotatedSurfaceCode(distance=3),
        extraction_block_class=RotatedSurfaceCodeExtractionBlock,
        rounds=3, basis="Z", **options,
    ).build()


@pytest.mark.parametrize("noise", [None, NoiseConfig(p_idle=0.01, p_meas=0.02)])
def test_memory_boundary_reuses_readout_tick_without_changing_noise(noise):
    options = dict(noise_params=noise, noise_model="circuit_level_with_idling")
    original = _rotated_memory(**options)
    marked = _rotated_memory(live_boundary=True, **options)
    assert marked.num_ticks == original.num_ticks
    if noise is not None:
        assert any(op.name == "DEPOLARIZE1" for op in original.flattened())
    (i,) = [i for i, op in enumerate(marked) if op.name == "TICK" and op.tag == "live-boundary"]
    assert marked[:i] + stim.Circuit("TICK") + marked[i + 1:] == original
    assert Evaluation.from_stim(original).inspect().live_boundary is None
    assert Evaluation.from_stim(marked).inspect().live_boundary == 24


def test_memory_boundary_survives_file_and_distinguishes_selective_filters(tmp_path):
    path = tmp_path / "memory.stim"
    _rotated_memory(live_boundary=True).to_file(path)
    early = Evaluation.from_stim(path, postselect_detectors=[19])
    late = Evaluation.from_stim(path, postselect_detectors=[19, 20])
    records = early.inspect()
    assert records.live_boundary == early.verify().available_measurements == 24
    assert records.detector_records[19:21] == ((15, 23), (17, 24, 25, 27, 28))
    assert early.audit_acceptance().status == "ok"
    assert late.audit_acceptance().status == "violation"
    assert late.audit_acceptance().violations == tuple(
        RecordViolation("detector", 20, m, "M") for m in (24, 25, 27, 28)
    )
    # Noiseless counts alone cannot reveal the use of final readout.
    with pytest.warns(UserWarning, match="D20 uses measurement 24"):
        result = late.run(shots=64)
    assert result.metrics.accepted == early.run(shots=64).metrics.accepted == 64


@pytest.mark.parametrize("from_file", [False, True])
def test_noisy_mpp_matches_single_worker_pipeline(tmp_path, from_file):
    # The decoder can correct the first measurement. The two MPP results
    # independently control postselection and the remaining logical error.
    circuit = stim.Circuit("""
        R 0 1 2 3 4
        X_ERROR(0.42) 4
        M 4
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-1]
        TICK
        MPP(0.25) Z0*Z1 !Z2*Z3
        DETECTOR[post-select] rec[-2]
        TICK[live-boundary]
        M 0
        OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]
    """)
    original = circuit.copy()
    path = tmp_path / "annotated.stim"
    if from_file:
        circuit.to_file(path)
    decoder = DecoderConfig("pymatching")
    expected = SimulationPipeline(
        decoder_config=decoder, num_workers=1, print_progress=False,
        max_shots=257, max_errors=258, batch_size=43, seed=193,
    ).run(circuit)

    evaluation = Evaluation.from_stim(path if from_file else circuit)
    result = evaluation.run(shots=257, decoder=decoder, batch_size=43, seed=193)
    decoder.name = "mwpf"
    assert result.decoder.name == "pymatching"
    assert result.verification.postselect_detectors == (1,)
    assert result.verification.direct_postselection.status == "ok"
    metrics = result.metrics

    assert metrics.shots == expected.shots == 257
    assert metrics.accepted == expected.post_selected_shots
    assert metrics.errors == expected.errors
    assert 0 < metrics.errors < metrics.accepted < metrics.shots
    assert metrics.acceptance_rate == pytest.approx(metrics.accepted / metrics.shots)
    assert metrics.logical_error_rate == pytest.approx(metrics.errors / metrics.accepted)
    assert (stim.Circuit.from_file(path) if from_file else circuit) == original


def test_tagged_rejection_leaves_logical_error_rate_undefined():
    circuit = stim.Circuit("""
        R 0 1
        X_ERROR(1) 0
        M 0 1
        DETECTOR[post-select] rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    metrics = Evaluation.from_stim(circuit).run(shots=17, batch_size=4).metrics
    assert metrics.shots == 17
    assert metrics.accepted == metrics.errors == metrics.acceptance_rate == 0
    assert metrics.logical_error_rate is None


@pytest.mark.parametrize("mode, targets, errors", [
    ("any", None, 121),
    ("parity", None, 0),
    ("parity", [1], 121),
])
def test_two_known_logical_flips(mode, targets, errors):
    circuit = stim.Circuit("""
        R 0 1 2
        X_ERROR(1) 1 2
        M 0 1 2
        DETECTOR rec[-3]
        OBSERVABLE_INCLUDE(0) rec[-2]
        OBSERVABLE_INCLUDE(1) rec[-1]
    """)
    evaluation = Evaluation.from_stim(
        circuit, observable_failure_mode=mode, target_observables=targets,
    )
    metrics = evaluation.run(shots=121, decoder="pymatching", batch_size=20).metrics
    assert metrics.shots == metrics.accepted == 121
    assert metrics.errors == errors


def test_full_postselection_without_decoding_counts_raw_flips():
    circuit = stim.Circuit("""
        R 0 1
        X_ERROR(0.25) 0
        X_ERROR(1) 1
        M 0 1
        DETECTOR rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    evaluation = Evaluation.from_stim(circuit, postselect_detectors="all")
    metrics = evaluation.run(shots=256, decoder=None, seed=5).metrics
    assert 0 < metrics.accepted < metrics.shots == 256
    assert metrics.errors == metrics.accepted
    assert metrics.logical_error_rate == 1


@pytest.mark.usefixtures("clifft_python")
def test_clifft_scores_flips_relative_to_the_noiseless_reference():
    circuit = stim.Circuit("""
        R 0 1
        X 1
        X_ERROR(1) 1
        M 0 1
        DETECTOR rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    metrics = Evaluation.from_stim(circuit).run(shots=16, sampler="clifft").metrics
    assert metrics.shots == metrics.accepted == metrics.errors == 16
