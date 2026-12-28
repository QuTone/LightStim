"""End-to-end checks for evaluating annotated Stim circuits."""

import numpy as np
import pytest
import stim

from lightstim import Evaluation
from lightstim.evaluation import RecordViolation
from lightstim.ir.builder import CircuitBuilder
from lightstim.noise import NoiseConfig, NoiseInjector
from lightstim.protocols.memory import MemoryExperiment
from lightstim.qec_code.surface_code.rotated import (
    RotatedSurfaceCode,
    RotatedSurfaceCodeExtractionBlock,
)
from lightstim.simulation.decoder_backend import DecoderConfig, SimulationPipeline, registry
from lightstim.simulation.decoder_backend.external import ExternalDecoder

from .test_clifft_backend import clifft_python


pytestmark = pytest.mark.smoke


def test_decoder_setup_cannot_consume_another_runs_options(monkeypatch):
    class ConstantDecoder(ExternalDecoder):
        output_type = "observables"

        def __init__(self, *, options):
            self.value = options.pop("prediction", 1)

        def decode_batch(self, syndromes):
            return np.full((len(syndromes), 1), self.value, dtype=np.uint8), None

    monkeypatch.setitem(registry._decoder_registry, "test-constant", {"cpu": ConstantDecoder})
    circuit = _rotated_memory(noise_model="circuit_level", noise_params=NoiseConfig(p_meas=.01))
    config = DecoderConfig("test-constant", params={"options": {"prediction": 0}})
    task = Evaluation(circuit, decoder=config, postselect_detectors="all")
    check = task.verify_fault_tolerance(max_order=2)
    assert check.status == "passed_through_order"
    sampled = task.run(shots=1024, seed=42)
    raw = task.run(shots=1024, seed=42, decoder=None)
    assert sampled.metrics == raw.metrics and sampled.metrics.accepted > 0
    assert sampled.decoder == check.decoder == task.decoder == config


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


@pytest.mark.parametrize("from_file", [False, True])
def test_injected_memory_matches_builder_and_seeded_live_selection(tmp_path, from_file):
    clean = _rotated_memory(live_boundary=True)
    path = tmp_path / "clean.stim"
    clean.to_file(path)
    noise = NoiseConfig(p_meas=0.030000001, p_idle=0.01)
    expected = _rotated_memory(
        live_boundary=True, noise_params=noise, noise_model="circuit_level_with_idling",
    )
    injector = NoiseInjector.from_circuit_level_with_idling(noise, list(range(clean.num_qubits)))
    ev = Evaluation.from_stim(
        path if from_file else clean, noise_injector=injector, postselect_detectors=[19],
        logical_intent={"target": "+Z", "delivery_tick": "live-boundary"},
    )
    noise.p_meas = 0  # Later injector changes cannot affect the snapshot.
    assert ev.circuit == expected
    assert ev.circuit.without_noise() == clean == stim.Circuit.from_file(path)
    assert ev.inspect() == Evaluation(clean).inspect()
    assert ev.verify_completeness().covered_rank == clean.count_determined_measurements() == 25
    assert not any(signs.any() for signs in clean.reference_detector_and_observable_signs())
    assert ev.logical_intent.delivery_tick == "live-boundary"
    det, obs = expected.compile_detector_sampler(seed=37).sample(1024, separate_observables=True)
    keep = ~det[:, 19]
    result = ev.run(shots=len(det), decoder=None, seed=37, evaluation_mode="live")
    assert result.verification.source_sha256 == Evaluation(expected).verify().source_sha256
    assert result.verification.live_boundary == 24
    assert result.metrics.accepted == keep.sum()
    assert 0 < result.metrics.errors == obs[keep, 0].sum() < keep.sum() < len(det)


def test_injection_allows_moment_expansion_and_preserves_tags():
    # The moment spans a REPEAT boundary, so idle injection must expand it.
    circuit = stim.Circuit("""
        R 0 1
        REPEAT 2 {
            H 0
            TICK
            H 0
        }
        TICK[live-boundary]
        M[noiseless] 0 1
        DETECTOR[post-select] rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    injector = NoiseInjector.from_circuit_level_with_idling(NoiseConfig(p_idle=0.1, p_meas=1), [0, 1])
    ev = Evaluation(circuit, noise_injector=injector)
    assert ev.circuit.without_noise() == circuit.flattened()
    assert ev.inspect().tagged_detectors == (0,)
    assert ev.inspect().live_boundary == 0
    assert all(op.name != "X_ERROR" for op in ev.circuit)


@pytest.mark.parametrize("idle", [0, 0.1])
def test_injection_preserves_compact_repeat_tags(idle, monkeypatch):
    source = stim.Circuit("REPEAT[round] 3 {\nH 0\nTICK\n}")
    injector = NoiseInjector.from_circuit_level_with_idling(NoiseConfig(p_idle=idle, p_1q=0.01), [0, 1])
    monkeypatch.setattr(stim.Circuit, "flattened", lambda self: pytest.fail("expanded circuit"))
    assert Evaluation(source, noise_injector=injector).circuit.without_noise() == source


def test_tagged_idle_noise_uses_the_active_set_at_each_iteration():
    clean = stim.Circuit("""
        REPEAT[round] 4 {
            TICK[SE_start]
            M 0
            R 0
        }
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    injector = NoiseInjector.from_code_capacity(NoiseConfig(p_idle=0.3), [0])
    ev = Evaluation(clean, noise_injector=injector)
    first, rest = ev.circuit[:2]
    assert first.tag == rest.tag == "round"
    assert first.repeat_count == 1 and rest.repeat_count == 3
    assert "DEPOLARIZE1" not in str(first.body_copy())
    assert rest.body_copy()[1] == stim.CircuitInstruction("DEPOLARIZE1", [0], [0.3])
    assert ev.circuit.flattened() == injector.inject_noise(clean.flattened())
    assert ev.inspect() == Evaluation(clean).inspect()


@pytest.mark.parametrize("basis", ["", "X", "Y"])
def test_repeated_measure_reset_targets_receive_separate_noise(basis):
    clean = stim.Circuit(f"R{basis} 0\nMR{basis}[read] 0 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
    injector = NoiseInjector.from_circuit_level(NoiseConfig(p_meas=1), [0])
    ev = Evaluation(clean, noise_injector=injector)
    assert ev.circuit.without_noise() == clean
    assert ev.run(shots=16, decoder=None).metrics.errors == 16


@pytest.mark.parametrize("source", ["X_ERROR(0.01) 0", "REPEAT 2 {\nM(0.1) 0\n}", "M(0) 0"])
def test_injection_rejects_existing_noise(source):
    with pytest.raises(ValueError, match="clean circuit"):
        Evaluation(stim.Circuit(source), noise_injector=NoiseInjector(NoiseConfig()))


def test_injection_checks_repeat_budget_before_expansion(monkeypatch):
    circuit = stim.Circuit("H 0") * 2_000_000
    injector = NoiseInjector.from_circuit_level_with_idling(NoiseConfig(p_idle=0.1), [0, 1])
    monkeypatch.setattr(injector, "inject_noise", lambda _: pytest.fail("unbounded injection"))
    with pytest.raises(ValueError, match="max_work"):
        Evaluation(circuit, noise_injector=injector)
    metadata = stim.Circuit()
    metadata.append("QUBIT_COORDS", [0], [0.0] * 512)
    with pytest.raises(ValueError, match="max_work"):
        Evaluation(metadata * 10_000, noise_injector=injector)


@pytest.mark.parametrize("extra", ["X 0", "M 1", "DETECTOR rec[-1]", "TICK[live-boundary]"])
def test_injection_rejects_custom_changes_without_mutating_source(extra):
    class InvalidInjector(NoiseInjector):
        def inject_noise(self, circuit):
            circuit += stim.Circuit(extra)
            return circuit

    source = stim.Circuit("M 0")
    with pytest.raises(ValueError, match="preserve ideal operations"):
        Evaluation(source, noise_injector=InvalidInjector(NoiseConfig()))
    assert source == stim.Circuit("M 0")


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


def test_live_memory_allows_terminal_scoring_but_rejects_late_filters_before_sampling(monkeypatch):
    circuit = _rotated_memory(live_boundary=True)
    early = Evaluation(circuit, postselect_detectors=[19])
    assert early.inspect().observable_records[0] == (24, 25, 26)
    assert early.verify_completeness().covered_rank == circuit.count_determined_measurements() == 25
    assert not any(signs.any() for signs in circuit.reference_detector_and_observable_signs())
    result = early.run(shots=64, evaluation_mode="live")
    assert result.verification.evaluation_mode == "live"
    assert result.metrics.scored == result.metrics.accepted == 64
    assert result.metrics.errors == 0

    def unexpected_run(*args, **kwargs):
        pytest.fail("Live verification must precede sampling")

    monkeypatch.setattr(SimulationPipeline, "run", unexpected_run)
    late = Evaluation(circuit, postselect_detectors=[19, 20])
    with pytest.raises(ValueError, match="D20 uses measurement 24 from M"):
        late.run(shots=64, evaluation_mode="live")
    assert late.audit_acceptance().status == "violation"


@pytest.mark.parametrize("mode_on_task", [True, False])
def test_terminal_decoder_flags_can_change_scoring_but_not_live_acceptance(monkeypatch, mode_on_task):
    class TerminalFlagDecoder(ExternalDecoder):
        output_type = "observables"

        def decode_batch(self, syndromes):
            # D20 is only available after readout. Flag failure when it fires.
            return np.zeros((len(syndromes), 1), dtype=np.uint8), syndromes[:, 20] == 0

    monkeypatch.setitem(registry._decoder_registry, "test-terminal", {"cpu": TerminalFlagDecoder})
    circuit = _rotated_memory(
        live_boundary=True, noise_model="circuit_level_with_idling",
        noise_params=NoiseConfig(p_idle=0.01, p_meas=0.01),
    )
    ev = Evaluation(circuit, postselect_detectors=[19])
    det, obs = circuit.compile_detector_sampler(seed=37).sample(1024, separate_observables=True)
    accepted = ~det[:, 19]
    scored = accepted & ~det[:, 20]
    assert 0 < scored.sum() < accepted.sum() < len(det)

    def run(policy, mode="live"):
        decoder = DecoderConfig("test-terminal", on_decode_failure=policy)
        if mode_on_task:
            task = Evaluation(circuit, postselect_detectors=[19], evaluation_mode=mode)
            return task.run(shots=len(det), seed=37, decoder=decoder).metrics
        return ev.run(shots=len(det), seed=37, decoder=decoder, evaluation_mode=mode).metrics

    with pytest.warns(UserWarning, match="Decoder discarded"):
        live = run("discard")
    assert live.accepted == accepted.sum()
    assert live.acceptance_rate == accepted.mean()
    assert live.scored == scored.sum()
    assert live.unscored == accepted.sum() - scored.sum()
    assert live.errors == obs[scored, 0].sum()
    assert live.logical_error_rate == obs[scored, 0].mean()
    ignored = run("ignore")
    assert ignored.accepted == ignored.scored == live.accepted
    assert ignored.errors == obs[accepted, 0].sum()
    failed = run("error")
    assert failed.accepted == failed.scored == live.accepted
    assert failed.errors == live.errors + live.unscored
    diagnostic = run("discard", "diagnostic")
    assert diagnostic.accepted == diagnostic.scored == live.scored
    assert diagnostic.logical_error_rate == live.logical_error_rate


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
