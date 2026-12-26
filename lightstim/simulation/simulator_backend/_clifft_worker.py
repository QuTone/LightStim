"""Run with the Clifft interpreter, independently of LightStim imports."""

import json
from pathlib import Path
import sys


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
    print(json.dumps({"clifft_version": clifft.__version__, "widths": {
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
