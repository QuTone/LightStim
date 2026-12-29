"""Check the public protocol index against the implementations and old imports."""

from importlib import import_module
from pkgutil import walk_packages
import subprocess
import sys
from textwrap import dedent

import pytest

import lightstim.protocols as protocols


pytestmark = pytest.mark.smoke


def test_every_public_experiment_is_available_at_package_level():
    # Look at definitions, so a new experiment cannot slip past this test by
    # being absent from both the package index and a hand-written list.
    for info in walk_packages(protocols.__path__, protocols.__name__ + "."):
        if any(part.startswith("_") for part in info.name.split(".")):
            continue
        module = import_module(info.name)
        for name, obj in vars(module).items():
            if (name.endswith("Experiment") and not name.startswith("_")
                    and isinstance(obj, type) and obj.__module__ == info.name):
                assert getattr(protocols, name) is obj


@pytest.mark.parametrize("module, names", [
    ("memory", "MemoryExperiment"),
    ("pqrm_memory", "PQRMMemoryExperiment"),
    ("cnot_ls", "CNOTLSExperiment"),
    ("cnot_trans", "CNOTTransExperiment"),
    ("cross_ls", "CrossLSExperiment"),
    ("two_patch_ls", "TwoPatchLSExperiment"),
    ("color_clifford", "ColorCodeCliffordExperiment ColorCodeSteaneExperiment"),
    ("ghz", "GHZExperiment"),
    ("three_patch", "ThreePatchExperiment"),
    ("state_injection", "StateInjectionExperiment"),
    ("color_magic_teleportation", "ColorMagicTeleportationExperiment"),
    ("color_rzz_injection", "ColorRZZInjectionExperiment"),
    ("rotated_surface_enlarge", "RotatedSurfaceEnlargeExperiment"),
    ("rotated_surface_shrink", "RotatedSurfaceShrinkExperiment"),
    ("unrotated_surface_enlarge", "UnrotatedSurfaceEnlargeExperiment"),
    ("unrotated_surface_shrink", "UnrotatedSurfaceShrinkExperiment"),
    ("bell_teleportation", "BellTeleportTG BellTeleportZZLS BellTeleportXXLS"),
    ("gate_teleport", "SGateTeleportExperiment"),
    ("toric_in_block_cz", "ToricInBlockCZExperiment"),
    ("rotated_surface_ppm", "RotatedSurfacePPMExperiment RotatedSurfacePPMStep PPMOutcome UnsupportedPPMExperimentError"),
    ("rotated_surface_defect", "RotatedSurfaceDefectMemoryExperiment DataQubitDefect"),
    ("color_code_cultivation", "ColorCodeCultivationExperiment"),
    ("pqrm_transversal_t", "PQRMTransversalTExperiment"),
    ("steane_t_teleportation", "SteaneTTeleportationExperiment"),
])
def test_protocol_module_imports_remain_identical(module, names):
    original = import_module(f"lightstim.protocols.{module}")
    for name in names.split():
        assert getattr(protocols, name) is getattr(original, name)


@pytest.mark.parametrize("kind", ["ls", "tg"])
def test_distillation_helpers_keep_their_aliases(kind):
    module = import_module(f"lightstim.protocols.{kind}_distillation")
    assert getattr(protocols, f"build_{kind}_distillation_circuit") is module.build_distillation_circuit
    assert getattr(protocols, f"inject_{kind}_noise") is module.inject_noise
    assert getattr(protocols, f"estimate_{kind}_p_in") is module.estimate_p_in
    assert getattr(protocols, f"run_{kind}_simulation") is module.run_simulation
    assert getattr(protocols, f"{kind.upper()}_MAGIC_NAMES") is getattr(module, f"{kind.upper()}_MAGIC_NAMES")
    if kind == "tg":
        assert protocols.analyze_tg_observables is module.analyze_observables


def test_protocols_import_before_evaluation_without_optional_backends():
    script = dedent("""
        import sys
        for name in ("clifft", "sinter", "ldpc", "mwpf", "cudaq_qec"):
            sys.modules[name] = None
        from lightstim.protocols import (
            MemoryExperiment, SteaneTTeleportationExperiment,
            PQRMTransversalTExperiment, ColorCodeCultivationExperiment,
        )
        from lightstim import Evaluation
    """)
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)
