"""Experiment classes and protocol helpers. See README.md for the task index."""

from .memory import MemoryExperiment
from .pqrm_memory import PQRMMemoryExperiment
from .cnot_ls import CNOTLSExperiment
from .cnot_trans import CNOTTransExperiment
from .cross_ls import CrossLSExperiment
from .two_patch_ls import TwoPatchLSExperiment
from .color_clifford import ColorCodeCliffordExperiment, ColorCodeSteaneExperiment
from .ghz import GHZExperiment
from .three_patch import ThreePatchExperiment
from .state_injection import StateInjectionExperiment
from .color_magic_teleportation import ColorMagicTeleportationExperiment
from .color_rzz_injection import ColorRZZInjectionExperiment
from .rotated_surface_enlarge import RotatedSurfaceEnlargeExperiment
from .rotated_surface_shrink import RotatedSurfaceShrinkExperiment
from .unrotated_surface_enlarge import UnrotatedSurfaceEnlargeExperiment
from .unrotated_surface_shrink import UnrotatedSurfaceShrinkExperiment
from .bell_teleportation import BellTeleportTG, BellTeleportZZLS, BellTeleportXXLS
from .gate_teleport import SGateTeleportExperiment
from .toric_in_block_cz import ToricInBlockCZExperiment
from .ls_distillation import (
    build_distillation_circuit as build_ls_distillation_circuit,
    inject_noise as inject_ls_noise,
    estimate_p_in as estimate_ls_p_in,
    run_simulation as run_ls_simulation,
    LS_MAGIC_NAMES,
)
from .rotated_surface_ppm import (
    PPMOutcome,
    RotatedSurfacePPMExperiment,
    RotatedSurfacePPMStep,
    UnsupportedPPMExperimentError,
)
from .rotated_surface_defect import (
    DataQubitDefect,
    RotatedSurfaceDefectMemoryExperiment,
)
from .tg_distillation import (
    build_distillation_circuit as build_tg_distillation_circuit,
    inject_noise as inject_tg_noise,
    estimate_p_in as estimate_tg_p_in,
    run_simulation as run_tg_simulation,
    analyze_observables as analyze_tg_observables,
    TG_MAGIC_NAMES,
)

# Experimental protocols with a physical T or T_DAG delivery.
from .color_code_cultivation import ColorCodeCultivationExperiment
from .pqrm_transversal_t import PQRMTransversalTExperiment
from .steane_t_teleportation import SteaneTTeleportationExperiment
