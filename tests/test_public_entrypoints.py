"""Public evaluation and simulation imports work in either order on a core install."""

import subprocess
import sys
from textwrap import dedent

import pytest


pytestmark = pytest.mark.smoke


@pytest.mark.parametrize("first", [
    "lightstim.evaluation",
    "lightstim.simulation",
    "lightstim.protocols.magic_state",
    "lightstim.simulation.decoder_backend",
])
def test_public_and_legacy_imports_share_one_implementation(first):
    # Test in a fresh interpreter so earlier tests cannot hide circular imports.
    script = dedent("""
        import sys
        from importlib import import_module

        for name in ("clifft", "sinter", "ldpc", "mwpf", "relay_bp", "tesseract_decoder", "cudaq_qec"):
            sys.modules[name] = None
        first = sys.argv[1]
        entry = import_module(first)
        if first.startswith("lightstim.simulation"):
            assert callable(entry.SimulationPipeline)
        else:
            assert callable(entry.evaluate_magic_state)

        from lightstim.evaluation import Evaluation, MagicStateResult, evaluate_magic_state
        from lightstim.simulation import DecoderConfig, SimulationPipeline
        if first != "lightstim.protocols.magic_state":
            assert "lightstim.protocols" not in sys.modules

        import lightstim
        import lightstim.protocols.magic_state as legacy
        from lightstim.simulation import decoder_backend

        assert Evaluation is lightstim.Evaluation
        assert MagicStateResult is legacy.MagicStateResult
        assert evaluate_magic_state is legacy.evaluate_magic_state
        assert DecoderConfig is decoder_backend.DecoderConfig
        assert SimulationPipeline is decoder_backend.SimulationPipeline
    """)
    subprocess.run([sys.executable, "-c", script, first], check=True, timeout=60)
