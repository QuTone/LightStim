"""Experimental evaluation of a noisy, single-output T or T† preparation."""

import hashlib
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np
import stim

from lightstim.noise.config import NOISE_RATES, NoiseConfig
from lightstim.simulation.decoder_backend.config import _wilson_interval
from lightstim.simulation.simulator_backend import ClifftSampler
from lightstim.simulation.simulator_backend.registry import _run_seed

from ._delivery import DeliveryContext
from ._evaluation import EvaluationMetrics
from ._magic_readout import magic_readout


class _MagicExperiment(Protocol):
    def build_delivery(self) -> DeliveryContext: ...

    def build_proxy(self) -> stim.Circuit: ...


@dataclass(frozen=True, kw_only=True)
class MagicStateMetrics(EvaluationMetrics):
    """Target projection failures for a fixed input and pure logical target.

    Every live acceptance has a binary outcome after ideal recovery. Here
    logical_error_rate is an alias for the logical state infidelity estimate.
    The in_code subset also requires silent terminal checks.
    """

    unscored: int = field(default=0, init=False)
    in_code: int
    in_code_errors: int

    @property
    def logical_infidelity(self) -> float | None:
        """Estimate 1 - <psi|rho_L|psi> after recovery on all live acceptances."""
        return self.logical_error_rate

    def infidelity_interval(self, z: float = 1.96) -> tuple[float, float] | None:
        """Wilson interval for logical infidelity given live acceptance."""
        return self.ler_interval(z)

    @property
    def in_code_infidelity(self) -> float | None:
        """Infidelity given live acceptance and silent terminal checks."""
        return self.in_code_errors / self.in_code if self.in_code else None

    def in_code_interval(self, z: float = 1.96) -> tuple[float, float] | None:
        """Wilson interval for the subset with silent terminal checks."""
        return _wilson_interval(self.in_code_errors, self.in_code, z)

    def _summary(self) -> dict:
        data = super()._summary()
        data.update(logical_infidelity=self.logical_infidelity, infidelity_interval_95=data["ler_interval_95"],
                    in_code_infidelity=self.in_code_infidelity, in_code_interval_95=self.in_code_interval())
        return data


@dataclass(frozen=True)
class _MagicStateRun:
    """Snapshot of inputs to the sampled diagnostic, including its terminal readout."""

    protocol: str
    gate: str | None
    feedback: str | None
    noise: tuple[tuple[str, float], ...]
    source_sha256: str
    clifft_version: str


@dataclass(frozen=True)
class MagicStateResult:
    """One noisy state diagnostic. Use metrics for infidelities and report() for a summary.

    The original flat counts and rates remain available. logical_errors
    counts failed projections after recovery on all accepted shots.
    in_code_errors counts failures in the subset with silent terminal checks.
    """

    target: str
    shots: int
    accepted: int
    in_code: int
    logical_errors: int
    in_code_errors: int
    seed: int
    batch_size: int
    _run: _MagicStateRun | None = field(default=None, kw_only=True, repr=False, compare=False)

    @property
    def metrics(self) -> MagicStateMetrics:
        return MagicStateMetrics(
            shots=self.shots, accepted=self.accepted, errors=self.logical_errors,
            in_code=self.in_code, in_code_errors=self.in_code_errors,
        )

    @property
    def verification(self) -> None:
        """The noisy diagnostic does not run verify_logical_intent."""
        return None

    @property
    def details(self) -> dict:
        return {
            "target": self.target, "verification": self.verification,
            "primary_metric": "logical_infidelity",
            "recovery": "ideal_css_minimum_weight",
            "in_code_condition": "live_acceptance_and_silent_terminal_checks",
        }

    @property
    def provenance(self) -> dict:
        """Describe the sampled physical program, its noise and the Clifft worker."""
        data = {"seed": self.seed, "batch_size": self.batch_size}
        if self._run is not None:
            run = self._run
            data.update(sampler="clifft", clifft_version=run.clifft_version,
                        source_sha256=run.source_sha256, protocol=run.protocol,
                        gate=run.gate, feedback=run.feedback, noise=dict(run.noise))
        return data

    def report(self) -> dict:
        """Summarize both conditions without sampling again."""
        return {"metrics": self.metrics._summary(), "details": self.details, "provenance": self.provenance}

    @property
    def acceptance(self) -> float:
        return self.metrics.acceptance_rate

    @property
    def logical_error_rate(self) -> float | None:
        """Compatibility alias for metrics.logical_infidelity."""
        return self.metrics.logical_infidelity

    def ler_interval(self, z: float = 1.96) -> tuple[float, float] | None:
        """Return the Wilson interval for errors after recovery, given live acceptance."""
        return self.metrics.infidelity_interval(z)

    @property
    def in_code_error_rate(self) -> float | None:
        return self.metrics.in_code_infidelity

    def in_code_interval(self, z: float = 1.96) -> tuple[float, float] | None:
        """Return the Wilson interval conditional on both live and terminal checks."""
        return self.metrics.in_code_interval(z)


def _program(experiment, target, noise):
    # Protocol builders import evaluation types. Load them only for this task.
    from lightstim.protocols._magic_delivery import build_noisy_delivery

    prefix, ctx, ancilla, boundary, postselect = build_noisy_delivery(experiment, noise)
    suffix = magic_readout(ctx, target=target, ancilla=ancilla, recover=True)
    return prefix + suffix, boundary, len(ctx.checks), postselect


def evaluate_magic_state(
    experiment: _MagicExperiment, *, target: Literal["T", "T_DAG"], noise: NoiseConfig,
    shots: int, seed: int = 0, batch_size: int = 8192,
) -> MagicStateResult:
    """Estimate logical state infidelity after an ideal terminal recovery.

    This experimental entry point accepts only ColorCodeCultivationExperiment,
    PQRMTransversalTExperiment and SteaneTTeleportationExperiment with one
    output. Check the ideal delivery separately with verify_logical_intent.
    For PQRM supply only p_1q. Its encoder is ideal, and the only noisy
    operations are the 15 physical phases. Use build_readout for direct MX/MY.
    For Steane and cultivation the entire live circuit is noisy.
    Gate depolarization and preparation/readout flips affect the physical
    schedule. Classical feedback is perfect. A Steane correction slot has
    single-qubit depolarization on both branches. For cultivation set p_idle
    to the circuit error probability to include idle sites at every tick.

    After live acceptance, measure all stabilizers perfectly, correct X and Z
    independently by minimum weight, undo the specified logical phase and
    read logical X. Outcome -1 projects onto the state orthogonal to the
    target. Its probability is 1 - <psi|rho_L|psi> for this input and recovery.
    Read result.metrics.logical_infidelity for all live acceptances or
    in_code_infidelity for the subset with silent terminal checks. Neither
    estimates an arbitrary-input logical gate error.

    The result records the supplied run seed. As in the simulation pipeline,
    it is mixed before Clifft allocates consecutive seeds to successive batches.
    """
    for value in (shots, batch_size):
        if type(value) is not int or value < 1:
            raise ValueError("shots and batch_size must be positive integers")
    sampler_seed = _run_seed(seed, mix=True)
    text, boundary, n_checks, postselect = _program(experiment, target, noise)
    accepted = in_code = errors = in_code_errors = 0
    with ClifftSampler(text, seed=sampler_seed, threads=1) as sampler:
        run = _MagicStateRun(
            protocol=type(experiment).__name__, gate=getattr(experiment, "gate", None),
            feedback=getattr(experiment, "feedback", None),
            noise=tuple((key, float(getattr(noise, key))) for key in NOISE_RATES),
            source_sha256=hashlib.sha256(text.encode()).hexdigest(), clifft_version=sampler.clifft_version,
        )
        for start in range(0, shots, batch_size):
            n = min(batch_size, shots - start)
            batch = sampler.sample_batch(n)
            if (batch.detectors.shape != (n, boundary + n_checks)
                    or batch.observables.shape != (n, 1)):
                raise RuntimeError("Unexpected diagnostic layout")
            live = np.ones(n, dtype=bool)
            if postselect:
                live &= ~batch.detectors[:, :boundary].any(axis=1)
            clean = live & ~batch.detectors[:, boundary:].any(axis=1)
            wrong = batch.observables[:, 0]
            accepted += int(live.sum())
            in_code += int(clean.sum())
            errors += int(np.count_nonzero(wrong & live))
            in_code_errors += int(np.count_nonzero(wrong & clean))
    return MagicStateResult(
        target, shots, accepted, in_code, errors, in_code_errors, seed, batch_size, _run=run,
    )
