"""Physical noise and live selection for the three single-block T protocols."""

from numbers import Real

from lightstim.evaluation import Evaluation
from lightstim.ir._physical_unitary import clifft_lines, phase_positions
from lightstim.noise.config import NoiseConfig
from lightstim.noise.injector import NoiseInjector

from .color_code_cultivation import ColorCodeCultivationExperiment
from .pqrm_transversal_t import PQRMTransversalTExperiment
from .steane_t_teleportation import SteaneTTeleportationExperiment


_Experiment = ColorCodeCultivationExperiment | PQRMTransversalTExperiment | SteaneTTeleportationExperiment


def build_noisy_delivery(experiment: _Experiment, noise: NoiseConfig):
    """Build up to delivery only. The choice of diagnostic target cannot change this program."""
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
    return prefix, ctx, proxy.num_qubits, proxy.num_detectors, postselect
