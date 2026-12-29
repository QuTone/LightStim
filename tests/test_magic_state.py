"""Logical state infidelity under an explicit terminal recovery."""

import json

import pytest

from lightstim.noise.config import NoiseConfig
from lightstim.protocols.color_code_cultivation import ColorCodeCultivationExperiment
from lightstim.evaluation import EvaluationMetrics, MagicStateMetrics, MagicStateResult, evaluate_magic_state
from lightstim.evaluation._magic_state import _program
from lightstim.protocols.pqrm_transversal_t import PQRMTransversalTExperiment
from lightstim.protocols.steane_t_teleportation import SteaneTTeleportationExperiment
from lightstim.simulation.simulator_backend import ClifftSampler

from .test_clifft_backend import clifft_python


CASES = [
    (ColorCodeCultivationExperiment(), "T_DAG"),
    (ColorCodeCultivationExperiment(gate="T"), "T"),
    (PQRMTransversalTExperiment(), "T"),
    (PQRMTransversalTExperiment(gate="T_DAG"), "T_DAG"),
    (SteaneTTeleportationExperiment(), "T"),
]


def test_magic_result_shares_counts_but_keeps_the_two_conditions_separate():
    # Positional construction and the flat attributes predate the shared report.
    result = MagicStateResult("T", 100, 80, 50, 4, 1, 7, 16)
    m = result.metrics
    assert isinstance(m, MagicStateMetrics) and isinstance(m, EvaluationMetrics)
    assert m.shots == 100 and m.accepted == m.scored == 80 and m.unscored == 0
    assert m.errors == result.logical_errors == 4
    assert m.acceptance_rate == result.acceptance == 0.8
    assert m.logical_infidelity == m.logical_error_rate == result.logical_error_rate == 4 / 80
    assert m.in_code_infidelity == result.in_code_error_rate == 1 / 50
    assert m.infidelity_interval(2) == m.ler_interval(2) == result.ler_interval(2)
    assert m.in_code_interval(2) == result.in_code_interval(2)
    assert m.infidelity_interval() != m.in_code_interval()
    assert result.verification is None
    report = result.report()
    assert report["details"] == result.details
    assert report["details"]["verification"] is None
    assert report["details"]["target"] == "T"
    assert report["provenance"] == result.provenance
    assert report["metrics"]["logical_infidelity"] == m.logical_infidelity
    assert report["metrics"]["in_code_infidelity"] == m.in_code_infidelity
    assert report["metrics"]["infidelity_interval_95"] == m.infidelity_interval()
    assert report["metrics"]["in_code_interval_95"] == m.in_code_interval()
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("accepted", [0, 5])
def test_no_terminal_survivors(accepted):
    result = MagicStateResult("T", 5, accepted, 0, 0, 0, 0, 8)
    m = result.metrics
    assert m.in_code_infidelity is m.in_code_interval() is None
    assert m.logical_infidelity == (0.0 if accepted else None)
    assert (m.infidelity_interval() is None) == (accepted == 0)
    assert result.report()["metrics"]["in_code_infidelity"] is None


def test_steane_without_feedback_measures_state_infidelity(clifft_python):
    # Half the shots deliver T†|+>, whose squared overlap with T|+> is 1/2.
    # Counting wrong feedback branches instead would give 1/2, not 1/4.
    result = evaluate_magic_state(
        SteaneTTeleportationExperiment(feedback="none"),
        target="T", noise=NoiseConfig(), shots=4096, seed=42,
    )
    m = result.metrics
    assert m.shots == m.accepted == m.in_code
    assert m.logical_infidelity == m.in_code_infidelity == pytest.approx(0.25, abs=0.04)
    assert result.provenance["feedback"] == "none"


def test_requested_target_does_not_relabel_the_prepared_state(clifft_python):
    experiment = PQRMTransversalTExperiment(gate="T_DAG")
    args = dict(noise=NoiseConfig(), shots=4096, seed=42)
    matched = evaluate_magic_state(experiment, target="T_DAG", **args)
    opposite = evaluate_magic_state(experiment, target="T", **args)
    assert matched.metrics.logical_infidelity == 0
    assert opposite.metrics.logical_infidelity == pytest.approx(0.5, abs=0.04)
    assert opposite.details["target"] == "T"
    assert opposite.provenance["gate"] == matched.provenance["gate"] == "T_DAG"
    assert opposite.provenance["source_sha256"] != matched.provenance["source_sha256"]


@pytest.mark.parametrize("experiment,target", CASES)
def test_noise_only_affects_live_gates(experiment, target):
    model = NoiseConfig(p_1q=0.003, p_2q=0.002, p_meas=0.004, p_reset=0.005)
    isolated = isinstance(experiment, PQRMTransversalTExperiment)
    if isolated:
        model = NoiseConfig(p_1q=0.003)
    text, _, _, _ = _program(experiment, target, model)
    probe = f"TICK\nRX {experiment.build_proxy().num_qubits}\n"
    before, after = text.split(probe, 1)
    assert "true-T" not in text and "MPP" not in text
    assert "_ERROR" not in after and "DEPOLARIZE" not in after
    if isolated:
        assert "DEPOLARIZE2" not in before and "_ERROR" not in before
        assert before.count("DEPOLARIZE1") == 1
    else:
        assert "DEPOLARIZE2(0.002)" in before
        assert "_ERROR(0.004)" in before and "_ERROR(0.005)" in before
    lines = before.splitlines()
    phases = [i for i, op in enumerate(lines) if op.startswith(("T ", "T_DAG "))]
    assert phases
    for i in phases:
        assert lines[i + 1] == "DEPOLARIZE1(0.003) " + lines[i].split(" ", 1)[1]
    if isinstance(experiment, SteaneTTeleportationExperiment):
        assert lines[-1] == "DEPOLARIZE1(0.003) 0 1 2 3 4 5 6"


@pytest.mark.parametrize("experiment,target", CASES)
def test_noiseless_and_noisy_counts(experiment, target, clifft_python):
    ideal = evaluate_magic_state(
        experiment, target=target, noise=NoiseConfig(), shots=63, batch_size=32, seed=321,
    )
    assert ideal.in_code == ideal.accepted == ideal.shots == 63
    assert ideal.in_code_errors == ideal.logical_errors == 0
    assert ideal.logical_error_rate == ideal.in_code_error_rate == 0
    assert ideal.ler_interval()[0] == 0 < ideal.ler_interval()[1]
    assert ideal.in_code_interval() == ideal.ler_interval()
    noise = NoiseConfig(p_1q=0.005, p_2q=0.005, p_meas=0.005, p_reset=0.005)
    if isinstance(experiment, PQRMTransversalTExperiment):
        noise = NoiseConfig(p_1q=0.02)
    result = evaluate_magic_state(experiment, target=target, shots=8192, seed=21, noise=noise)
    assert 0 < result.in_code < result.accepted
    assert 0 <= result.in_code_errors < result.logical_errors < result.accepted
    assert result.in_code_error_rate == result.in_code_errors / result.in_code
    assert result.logical_error_rate == result.logical_errors / result.accepted
    assert (result.acceptance < 1) == isinstance(experiment, ColorCodeCultivationExperiment)
    m = result.metrics
    assert m.logical_infidelity == result.logical_error_rate
    assert m.in_code_infidelity == result.in_code_error_rate
    report = json.loads(json.dumps(result.report(), allow_nan=False))
    assert report["details"]["target"] == target
    run = report["provenance"]
    assert run["sampler"] == "clifft" and run["clifft_version"]
    assert run["protocol"] == type(experiment).__name__
    assert run["seed"] == result.seed and run["batch_size"] == result.batch_size
    assert len(run["source_sha256"]) == 64
    assert run["source_sha256"] != ideal.provenance["source_sha256"]
    assert run["noise"]["p_1q"] == noise.p_1q
    noise.p_1q = 1
    result.provenance["noise"]["p_1q"] = 0
    assert result.provenance == run


def test_rejection_or_empty_terminal_subset(clifft_python):
    exp = ColorCodeCultivationExperiment()
    rejected = evaluate_magic_state(exp, target="T_DAG", noise=NoiseConfig(p_meas=1), shots=8)
    assert rejected.accepted == rejected.in_code == 0
    assert rejected.logical_error_rate is rejected.in_code_error_rate is rejected.ler_interval() is None

    # One IX after the unfolding CX 2 -> 1 propagates into a pair of data
    # errors. All live checks pass. A minimum-weight correction can fail.
    program, boundary, _, _ = _program(exp, "T_DAG", NoiseConfig())
    before, after = program.split("MX 2\n", 1)
    altered = after.replace("CX 2 1 11 5\n", "CX 2 1 11 5\nX 1\n", 1)
    assert altered != after
    with ClifftSampler(before + "MX 2\n" + altered, seed=52) as sampler:
        batch = sampler.sample_batch(2048)
    assert not batch.detectors[:, :boundary].any()
    assert batch.detectors[:, boundary:].any(axis=1).all()
    assert abs(batch.observables.mean() - 0.5) < 0.05


@pytest.mark.parametrize("feedback", ["parity", "lookup"])
def test_readout_only_matches_exact_steane_prediction(feedback, clifft_python):
    # A wrong correction makes the target projection fail with probability 1/2.
    p = 0.01
    if feedback == "lookup":
        # Misclassified error patterns at each Hamming weight in the [7,4,3] code.
        counts = (0, 0, 21, 7, 28, 0, 7, 1)
        wrong = sum(c * p**w * (1 - p)**(7-w) for w, c in enumerate(counts))
    else:
        wrong = (1 - (1 - 2*p)**7) / 2
    r = evaluate_magic_state(
        SteaneTTeleportationExperiment(feedback=feedback),
        target="T", noise=NoiseConfig(p_meas=p), shots=131072, seed=20261229,
    )
    assert r.accepted == r.in_code == r.shots and r.in_code_errors == r.logical_errors
    expected = wrong / 2
    assert abs(r.metrics.logical_infidelity - expected) < 6 * (expected / r.shots)**0.5


def test_single_block_and_model_limits():
    exp = ColorCodeCultivationExperiment()
    with pytest.raises(ValueError, match="two-output"):
        _program(SteaneTTeleportationExperiment(reference=True), "T", NoiseConfig())
    with pytest.raises(ValueError, match="only p_1q"):
        _program(PQRMTransversalTExperiment(), "T", NoiseConfig(p_2q=0.01))
    for config in (NoiseConfig(p_idle=-0.01), NoiseConfig(p_meas=-0.1), NoiseConfig(p_reset=float("nan"))):
        with pytest.raises(ValueError):
            _program(exp, "T", config)
    for bad in (True, -1, 0):
        with pytest.raises(ValueError):
            evaluate_magic_state(exp, target="T", noise=NoiseConfig(), shots=bad)


@pytest.mark.parametrize("seed", [True, -1, 2**64, 1.5])
def test_invalid_run_seed(seed):
    with pytest.raises(ValueError, match="seed"):
        evaluate_magic_state(
            PQRMTransversalTExperiment(), target="T", noise=NoiseConfig(), shots=1, seed=seed,
        )


def test_adjacent_run_seeds_do_not_replay_clifft_batches(clifft_python, monkeypatch):
    batches = []
    sample_batch = ClifftSampler.sample_batch

    def capture(sampler, shots):
        batch = sample_batch(sampler, shots)
        batches.append(batch.measurements.tobytes())
        return batch

    monkeypatch.setattr(ClifftSampler, "sample_batch", capture)

    def run(seed):
        batches.clear()
        result = evaluate_magic_state(
            PQRMTransversalTExperiment(), target="T", noise=NoiseConfig(p_1q=0.03),
            shots=1536, batch_size=512, seed=seed,
        )
        assert result.seed == seed and len(batches) == 3
        return tuple(batches)

    first = run(21)
    assert first == run(21)
    # Clifft increments its seed for each batch. Using the run seed directly
    # would replay batches 2 and 3 of the first run as batches 1 and 2 here.
    assert set(first).isdisjoint(run(22))


def test_cultivation_idle_noise_and_full_postselection(clifft_python):
    exp = ColorCodeCultivationExperiment()
    p = 0.001
    noise = NoiseConfig(p_1q=p, p_2q=p, p_reset=p, p_meas=p, p_idle=p)
    result = evaluate_magic_state(exp, target="T_DAG", noise=noise, shots=65536, seed=21)
    # The d=3 unitary benchmark retains about 68.68% with all 20 checks.
    # The six terminal checks cannot enter the live acceptance decision.
    assert result.acceptance == pytest.approx(0.730, abs=0.012)
    assert result.in_code / result.shots == pytest.approx(0.6868, abs=0.012)
    assert result.in_code_errors < result.logical_errors
    assert result.in_code_interval()[1] < result.ler_interval()[0]
