"""Execute both decoder walkthroughs without requiring a Jupyter installation."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("name", ["how-to-combine-decoders", "how-to-add-new-decoders"])
def test_decoder_tutorial_runs_in_order(name, tmp_path):
    root = Path(__file__).resolve().parents[1]
    path = root / "tutorials" / f"{name}.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert cells

    # A fresh interpreter isolates notebook-local registrations. The cells check
    # results against a replay on this machine, independent of saved outputs.
    source = "\n\n".join("".join(cell["source"]) for cell in cells)
    subprocess.run(
        [sys.executable, "-"],
        input=source.encode("utf-8"),
        cwd=root,
        env={**os.environ, "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(tmp_path)},
        check=True,
        timeout=75,
    )
