"""Run the three single-output physical T examples with an ideal final recovery."""

from dataclasses import dataclass
from numbers import Real
from typing import Literal

import numpy as np

from lightstim.evaluation import Evaluation
from lightstim.ir._physical_unitary import clifft_lines, phase_positions
from lightstim.noise.config import NoiseConfig
from lightstim.noise.injector import NoiseInjector
from lightstim.simulation.decoder_backend.config import _wilson_interval
from lightstim.simulation.simulator_backend import ClifftSampler

from ._magic_readout import magic_readout
from .color_code_cultivation import ColorCodeCultivationExperiment
from .pqrm_transversal_t import PQRMTransversalTExperiment
from .steane_t_teleportation import SteaneTTeleportationExperiment


@dataclass(frozen=True)
class MagicStateResult:
    """Counts from one fixed-input experiment, including two different denominators.

    accepted counts only the live rule. in_code counts accepted shots with
    all terminal checks zero. For those shots the recovery is the identity.
    logical_errors counts wrong target outcomes after recovery on *all*
    accepted shots. An empty denominator has no conditional error rate.
    """

    target: str
    shots: int
    accepted: int
    in_code: int
    logical_errors: int
    in_code_errors: int
    seed: int
    batch_size: int

    @property
    def acceptance(self) -> float:
        return self.accepted / self.shots

    @property
    def logical_error_rate(self) -> float | None:
        return self.logical_errors / self.accepted if self.accepted else None

    def ler_interval(self, z: float = 1.96) -> tuple[float, float] | None:
        """Return the Wilson interval for errors after recovery, given live acceptance."""
        return _wilson_interval(self.logical_errors, self.accepted, z)

    @property
    def in_code_error_rate(self) -> float | None:
        return self.in_code_errors / self.in_code if self.in_code else None

    def in_code_interval(self, z: float = 1.96) -> tuple[float, float] | None:
        """Return the Wilson interval conditional on both live and terminal checks."""
        return _wilson_interval(self.in_code_errors, self.in_code, z)


_Experiment = ColorCodeCultivationExperiment | PQRMTransversalTExperiment | SteaneTTeleportationExperiment


def _program(experiment, target, noise):
    if not isinstance(experiment, _Experiment):
        raise TypeError("Expected a cultivation, transversal T or Steane T experiment")
    if isinstance(experiment, SteaneTTeleportationExperiment) and experiment.reference:
        raise ValueError("The Bell reference is a two-output verification diagnostic")
    if not isinstance(noise, NoiseConfig):
        raise TypeError("Supply a circuit-level NoiseConfig")
    if noise.custom_params or (noise.p_idle and not isinstance(experiment, ColorCodeCultivationExperiment)):
        raise ValueError("Only cultivation supports idle noise here. Custom channels are unsupported.")
    for p in (noise.p_1q, noise.p_2q, noise.p_reset, noise.p_meas, noise.p_idle):
        if not isinstance(p, Real) or isinstance(p, bool) or not 0 <= p <= 1:
            raise ValueError("Expected finite circuit-level probabilities in [0, 1]")

    ctx = experiment.build_delivery()
    proxy = experiment.build_proxy()
    phases = phase_positions(proxy, 0)
    ideal = "\n".join(clifft_lines(proxy, phases)) + "\n"
    if not ctx.prefix.startswith(ideal) or proxy.num_observables:
        raise ValueError("Tracked schedule does not match the physical delivery")
    feedback = ctx.prefix[len(ideal):]
    if isinstance(experiment, PQRMTransversalTExperiment):
        if noise.p_meas or noise.p_reset or noise.p_2q:
            raise ValueError("The isolated PQRM experiment accepts only p_1q on the phase layer")
        noisy = proxy.copy()
        experiment._phase_noise(noisy, ctx.data_qubits, noise.p_1q)
    else:
        injector = NoiseInjector.from_circuit_level_with_idling(noise, list(range(proxy.num_qubits)))
        noisy = injector.inject_noise(proxy)
    # S and T take the same single-qubit noise channel at these locations.
    # Only noise instructions may move their indices in this copy.
    moved = phase_positions(noisy, 0)
    if list(phases.values()) != list(moved.values()):
        raise ValueError("Noise injection changed the physical phase layers")
    prefix = "\n".join(clifft_lines(noisy, moved)) + "\n" + feedback
    if feedback and noise.p_1q:
        # All seven sites occupy a correction slot even on the idle branch.
        prefix += f"DEPOLARIZE1({float(noise.p_1q)!r}) " + " ".join(map(str, ctx.data_qubits)) + "\n"

    # Only cultivation rejects shots. Steane uses its checks for feedback.
    # The PQRM phase layer delivers the output without intermediate checks.
    postselect = isinstance(experiment, ColorCodeCultivationExperiment)
    rows = Evaluation(proxy).inspect().detector_records
    expected = tuple((row, 0) for row in rows) if postselect else ()
    if ctx.postselect != expected:
        raise ValueError("Unexpected live acceptance rule")
    suffix = magic_readout(ctx, target=target, ancilla=proxy.num_qubits, recover=True)
    return prefix + suffix, proxy.num_detectors, len(ctx.checks), postselect


def evaluate_magic_state(
    experiment: _Experiment, *, target: Literal["T", "T_DAG"], noise: NoiseConfig,
    shots: int, seed: int = 0, batch_size: int = 8192,
) -> MagicStateResult:
    """Estimate a binary logical target error after an ideal terminal recovery.

    Use a single-block live output from one of the three physical T examples.
    For PQRM supply only p_1q. Its encoder is ideal, and the only noisy
    operations are the 15 physical phases. Use build_readout for direct MX/MY.
    For Steane and cultivation the entire live circuit is noisy.
    Gate depolarization and preparation/readout flips affect the physical
    schedule. Classical feedback is perfect. A Steane correction slot has
    single-qubit depolarization on both branches. For cultivation set p_idle
    to the circuit error probability to include idle sites at every tick.

    After live acceptance, measure all stabilizers perfectly, correct X and Z
    independently by minimum weight, undo the specified logical phase and
    read logical X. Outcome -1 counts as an error. This diagnostic does not
    change the delivered program or feed future records to live decisions.
    It measures the specified state preparation on this input, with this
    recovery. It does not estimate an arbitrary-input logical gate error.
    """
    for value in (shots, batch_size):
        if type(value) is not int or value < 1:
            raise ValueError("shots and batch_size must be positive integers")
    text, boundary, n_checks, postselect = _program(experiment, target, noise)
    accepted = in_code = errors = in_code_errors = 0
    with ClifftSampler(text, seed=seed, threads=1) as sampler:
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
    return MagicStateResult(target, shots, accepted, in_code, errors, in_code_errors, seed, batch_size)
