"""Run with the Clifft interpreter, independently of LightStim imports."""

import json
from pathlib import Path
import sys


def _inspect(clifft, text, program):
    """Read the physical schedule using the same parser that compiled it."""
    circuit = clifft.parse(text, max_ops=2_000_000)
    if circuit.num_measurements != program.num_measurements:
        raise ValueError("Clifft measurement layout changed during compilation")
    active, retired = set(), set()
    noise = any(program.noise_site_probabilities)
    probes = 0
    for op in circuit.nodes:
        gate = op.gate.name
        if gate == "EXP_VAL":
            probes += 1
            continue
        if gate in ("MPAD", "MPARITY", "MCONTROL", "CONTROL_TABLE", "DETECTOR", "OBSERVABLE_INCLUDE"):
            continue
        if (gate.endswith("_ERROR") or gate.startswith(("DEPOLARIZE", "PAULI_CHANNEL_"))
                or gate == "READOUT_NOISE"):
            continue
        if gate.startswith(("HERALD_", "LOSS", "LEAKAGE", "LEVEL_TRANSITION")):
            noise = True
        for target in op.targets:
            if target.is_rec:
                continue
            q = target.value
            if gate in ("M", "MX", "MY"):
                retired.add(q)
            elif gate in ("R", "RX", "RY", "MR", "MRX", "MRY"):
                retired.discard(q)
            active.add(q)
    if probes != program.num_exp_vals:
        raise ValueError("Clifft expectation layout changed during compilation")
    return {"active_qubits": sorted(active - retired), "has_noise": noise}


def main(config_path: Path) -> None:
    try:
        import clifft
    except ImportError as error:
        raise RuntimeError(
            "Clifft could not be imported. Install the LightStim clifft extra in your Python 3.12+ "
            "environment. To use a separate environment, set CLIFFT_PYTHON to its Python executable."
        ) from error
    import numpy as np

    config = json.loads(config_path.read_text(encoding="utf-8"))
    try:
        program = clifft.compile(
            config["circuit_text"], normalize_syndromes=False, runtime_frame=config["runtime_frame"],
        )
    except TypeError as error:
        if "runtime_frame" not in str(error):
            raise
        raise RuntimeError(
            f"Clifft {clifft.__version__} does not support runtime_frame. "
            "Install the LightStim clifft extra in the worker environment."
        ) from error
    width = program.peak_active_width
    if width > config["max_peak_rank"]:
        raise ValueError(
            f"Circuit peak active width {width} exceeds max_peak_rank={config['max_peak_rank']}"
        )
    info = _inspect(clifft, config["circuit_text"], program) if config["inspect_circuit"] else {}
    print(json.dumps({"clifft_version": clifft.__version__, **info, "widths": {
        "detectors": program.num_detectors,
        "observables": program.num_observables,
        "measurements": program.num_measurements,
        "expectations": program.num_exp_vals,
    }}))

    output_path = config_path.with_name("batch.npz")
    for line in sys.stdin:
        request = json.loads(line)
        result = clifft.sample(
            program, request["shots"], seed=request["seed"], threads=config["threads"],
            keep_records=True, bit_packed=False,
        )
        np.savez(
            output_path,
            detectors=result.detectors,
            observables=result.observables,
            measurements=result.measurements,
            expectations=result.exp_vals,
        )
        print('{"ok": true}')


if __name__ == "__main__":
    try:
        main(Path(sys.argv[1]))
    except Exception as error:
        print(json.dumps({"error": str(error)}))
        raise SystemExit(1)
