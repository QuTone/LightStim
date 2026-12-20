# protocols/color_rzz_injection.py

"""
Flagged R_Z(theta) injection on the superdense color code, for any odd distance.

1. rzz_injection: initialize, Bell pairs, one tagged R_ZZ stand-in, flag check, growth rounds
2. logical Y readout (noiseless transversal S_DAG, then a transversal X readout); readout="none"
   leaves the grown patch unmeasured, for state-level checks with an exact R_ZZ

The circuit is Clifford; the R_ZZ is the ``SQRT_ZZ`` stand-in (the logical Y state, a
deterministic readout). ``lightstim.qec_code.color_code.to_clifft_text`` swaps in the exact
gate for state-level checks at any angle.

Post-selection modes: full_postselection (every growth and flag detector), flag_only,
full_qec (none).
"""

from typing import Literal, Optional

import stim

from lightstim.ir.experiment import QECExperiment
from lightstim.ir.qec_system import QECSystem
from lightstim.noise.config import NoiseConfig
from lightstim.qec_code.color_code import (
    ColorCode,
    ColorCodeBellMultiplexingBlock,
    ColorCodeLogicalOpSet,
    ColorCodeWithFlag,
)


def injection_post_select_coords(system, patch, mode):
    """Detector coordinates to post-select for a post-selection mode (None: every syndrome and flag)."""
    if mode == "full_postselection":
        return None
    if mode == "full_qec":
        return set()
    flag = patch.syndrome_indices - patch.syndrome_indices_x - patch.syndrome_indices_z
    return {tuple(system.qubit_coords[i]) + (0.0,) for i in flag}


class ColorRZZInjectionExperiment(QECExperiment):
    """Flagged R_Z(theta) injection on a distance-d color code (post-selected or decoded)."""

    def __init__(
        self,
        distance: int = 3,
        rounds: int = 2,
        flag: bool = True,
        injection: Literal["rzz", "unitary"] = "rzz",
        post_select_mode: Literal["full_postselection", "flag_only", "full_qec"] = "full_postselection",
        noiseless_init: bool = False,
        readout: Literal["Y", "none"] = "Y",
        noise_params: Optional[NoiseConfig] = None,
        noise_model: Optional[str] = "circuit_level",
        if_detector: bool = True,
    ):
        if type(distance) is not int or distance < 3 or distance % 2 == 0:
            raise ValueError("distance must be an odd integer at least 3")
        if type(rounds) is not int or rounds < 1:
            raise ValueError("rounds must be a positive integer")
        super().__init__(
            extraction_block_class=ColorCodeBellMultiplexingBlock,
            rounds=rounds,
            noise_params=noise_params,
            noise_model=noise_model,
            if_detector=if_detector,
        )
        if post_select_mode not in ("full_postselection", "flag_only", "full_qec"):
            raise ValueError(f"Unknown post_select_mode {post_select_mode!r}.")
        if post_select_mode == "flag_only" and not flag:
            raise ValueError("post_select_mode='flag_only' needs flag=True.")
        if readout not in ("Y", "none"):
            raise ValueError(f"Unknown readout {readout!r}.")
        if injection not in ("rzz", "unitary"):
            raise ValueError(f"Unknown injection {injection!r}; expected 'rzz' or 'unitary'.")
        self.distance = distance
        self.flag = flag
        self.injection = injection
        self.post_select_mode = post_select_mode
        self.noiseless_init = noiseless_init
        self.readout = readout
        self.plan = None

    def _post_select_coords(self, patch):
        return injection_post_select_coords(self.system, patch, self.post_select_mode)

    def build(self) -> stim.Circuit:
        patch_class = ColorCodeWithFlag if self.flag else ColorCode
        self.system = QECSystem()
        patch = self.system.add_patch(patch_class(distance=self.distance, layout="superdense"), name="patch")

        self._setup_experiment()
        op_set = ColorCodeLogicalOpSet()
        self.logical_executor.register_op_set(patch_class, op_set)
        self.builder.write_coordinates()

        self.plan = self.logical_executor.apply_logical_operation(
            op_name="rzz_injection",
            patches=[patch],
            rounds=self.rounds,
            flag=self.flag,
            method=self.injection,
            post_select_coords=self._post_select_coords(patch),
            noiseless_init=self.noiseless_init,
        )
        if self.readout == "Y":
            self.logical_executor.apply_logical_operation(op_name="logical_y_readout", patches=[patch])
        return self._inject_noise(self.builder.circuit)
