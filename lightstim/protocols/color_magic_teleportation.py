# protocols/color_magic_teleportation.py

"""
S-gate teleportation between two color-code patches by lattice surgery, for any odd distance.

A flagged injection prepares the magic patch in R_Z(theta)|+> (stand-in: |+i>, the logical S|+>);
the compute patch starts in |+>. The Z_A Z_B measurement (parity p) and an X readout of the magic
patch (parity q) leave the compute patch in S Z^(p xor q) |+>. Because the injected rotation is S,
the only correction is the Pauli Z^(p xor q): it is a Pauli-frame update, so the logical observable
carries p xor q and no Clifford feed-forward is needed.

1. injection of the magic patch (``injection`` = "rzz" or "unitary"), two growth rounds
2. compute patch initialized in |+>, ``rounds_init`` (>= 1) of extraction
3. merge: Z_A Z_B gauged over a ladder of 2d - 1 qubits, ``rounds`` (default d) rounds
4. split: X readout of the ladder qubits, ``rounds_split`` of extraction
5. X readout of the magic patch, then the compute patch is read out (logical Y; readout="none" skips)

Every stage is superdense: the injection growth is Bell-multiplexed, and the settle, merge and split
rounds use ``ColorCodeSurgeryBlock`` (Bell-multiplexed faces, the coupler's checks on single ancillas
in later layers), whose circuit distance is d in both bases (d = 3, 5). Post-selection
(``post_select_mode``, as in ``ColorRZZInjectionExperiment``) applies to the injection stage only.
"""

from typing import Literal, Optional

import stim

from lightstim.ir.experiment import QECExperiment
from lightstim.ir.qec_system import QECSystem
from lightstim.noise.config import NoiseConfig
from lightstim.protocols.color_rzz_injection import injection_post_select_coords
from lightstim.qec_code.color_code import (
    ColorCode,
    ColorCodeLogicalOpSet,
    ColorCodeSurgeryBlock,
    ColorCodeWithFlag,
    ColorCodeZZSurgeryCoupler,
    MirroredColorCode,
)


INJECTION_ROUNDS = 2  # growth rounds that project the injected seed onto the full patch


class ColorMagicTeleportationExperiment(QECExperiment):
    """S-gate teleportation by color-code lattice surgery with a selectable injection protocol."""

    def __init__(
        self,
        distance: int = 3,
        injection: Literal["rzz", "unitary"] = "rzz",
        rounds: Optional[int] = None,
        rounds_init: int = 2,
        rounds_split: int = 2,
        flag: bool = True,
        post_select_mode: Literal["full_postselection", "flag_only", "full_qec"] = "full_postselection",
        noiseless_init: bool = False,
        readout: Literal["Y", "none"] = "Y",
        noise_params: Optional[NoiseConfig] = None,
        noise_model: Optional[str] = "circuit_level",
        if_detector: bool = True,
    ):
        if type(distance) is not int or distance < 3 or distance % 2 == 0:
            raise ValueError("distance must be an odd integer at least 3")
        rounds = distance if rounds is None else rounds
        if type(rounds) is not int or rounds < 1:
            raise ValueError("rounds must be a positive integer")
        if type(rounds_init) is not int or rounds_init < 1:
            raise ValueError("rounds_init must be a positive integer")
        if type(rounds_split) is not int or rounds_split < 0:
            raise ValueError("rounds_split must be a nonnegative integer")
        super().__init__(
            extraction_block_class=ColorCodeSurgeryBlock,
            rounds=rounds,
            noise_params=noise_params,
            noise_model=noise_model,
            if_detector=if_detector,
        )
        if injection not in ("rzz", "unitary"):
            raise ValueError(f"Unknown injection {injection!r}; expected 'rzz' or 'unitary'.")
        if post_select_mode not in ("full_postselection", "flag_only", "full_qec"):
            raise ValueError(f"Unknown post_select_mode {post_select_mode!r}.")
        if post_select_mode == "flag_only" and not flag:
            raise ValueError("post_select_mode='flag_only' needs flag=True.")
        if readout not in ("Y", "none"):
            raise ValueError(f"Unknown readout {readout!r}.")
        self.distance = distance
        self.injection = injection
        self.rounds_init = rounds_init
        self.rounds_split = rounds_split
        self.flag = flag
        self.post_select_mode = post_select_mode
        self.noiseless_init = noiseless_init
        self.readout = readout
        self.plan = None
        self.magic_patch = None
        self.compute_patch = None

    def _extraction(self):
        return ColorCodeSurgeryBlock(self.system).circuit

    def build(self) -> stim.Circuit:
        magic_class = ColorCodeWithFlag if self.flag else ColorCode
        self.system = QECSystem()
        magic = self.system.add_patch(
            magic_class(distance=self.distance, layout="superdense"), name="magic", offset=(0, 3))
        compute = self.system.add_patch(
            MirroredColorCode(distance=self.distance, layout="superdense"), name="compute")
        self.system.register_coupler(
            ColorCodeZZSurgeryCoupler(), patch_names=["compute", "magic"], name="zz")
        self.magic_patch, self.compute_patch = magic, compute

        self._setup_experiment()
        op_set = ColorCodeLogicalOpSet()
        self.logical_executor.register_op_set(magic_class, op_set)
        self.logical_executor.register_op_set(MirroredColorCode, op_set)
        self.builder.write_coordinates()
        builder = self.builder

        tagged_before = set(builder.tracker.post_select_detector_coords)
        self.plan = self.logical_executor.apply_logical_operation(
            op_name="rzz_injection",
            patches=[magic],
            rounds=INJECTION_ROUNDS,
            flag=self.flag,
            method=self.injection,
            post_select_coords=injection_post_select_coords(self.system, magic, self.post_select_mode),
            noiseless_init=self.noiseless_init,
        )
        builder.tracker.post_select_detector_coords.intersection_update(tagged_before)

        builder.initialize({q: "X" for q in sorted(compute.data_indices)}, n=self.system.num_qubits)
        builder.apply_syndrome_extraction(self._extraction(), rounds=self.rounds_init)

        builder.activate_coupler("zz")
        ladder = sorted(self.system.local_to_global_map["zz"][q] for q in self.system.coupler_patches["zz"].data_indices)
        builder.initialize({q: "X" for q in ladder}, n=self.system.num_qubits)
        builder.apply_syndrome_extraction(self._extraction(), rounds=self.rounds)
        builder.apply_mid_data_readout({q: "X" for q in ladder})
        builder.deactivate_coupler("zz")
        builder.apply_syndrome_extraction(self._extraction(), rounds=self.rounds_split)

        builder.apply_data_readout({q: "X" for q in sorted(magic.data_indices)})
        if self.readout == "Y":
            self.logical_executor.apply_logical_operation(op_name="logical_y_readout", patches=[compute])
        return self._inject_noise(builder.circuit)
