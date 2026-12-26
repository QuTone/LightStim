"""Three surface-code patches for GHZ preparation and Bell teleportation."""

from typing import Literal

import stim

from lightstim.ir.builder import DataReadoutStage
from lightstim.ir.experiment import QECExperiment
from lightstim.ir.qec_system import QECSystem
from lightstim.noise.config import NoiseConfig
from lightstim.protocols.bell_teleportation import BellTeleportTG, BellTeleportXXLS, BellTeleportZZLS
from lightstim.protocols.ghz import GHZExperiment
from lightstim.qec_code.surface_code.rotated import (
    RotatedSurfaceCode,
    RotatedSurfaceCodeExtractionBlock,
    RotatedSurfaceCodeLogicalOpSet,
    RotatedTwoPatchCoupler,
)
from lightstim.qec_code.surface_code.unrotated import (
    UnrotatedSurfaceCode,
    UnrotatedSurfaceCodeExtractionBlock,
    UnrotatedTwoPatchCoupler,
)


class ThreePatchExperiment(QECExperiment):
    """Prepare GHZ or teleport a logical eigenstate from patch 1 to patch 3.

    The GHZ readout tests XXX or two independent ZZ parities. Teleportation
    prepares and verifies the positive eigenstate of the selected basis.
    For lattice surgery the tracker includes the random merge and split
    outcomes in the logical parities.

    Use ``tg`` for transversal CNOTs, ``ls_zz`` for vertical ZZ projections,
    or ``ls_xx`` for horizontal XX projections (teleportation only).
    Each extraction interval lasts ``rounds`` cycles, except in transversal
    teleportation where each CNOT is followed by one cycle.
    """

    def __init__(
        self,
        distance: int,
        *,
        protocol: Literal["ghz", "bell_teleportation"],
        scheme: Literal["tg", "ls_zz", "ls_xx"] = "tg",
        rotated: bool = True,
        basis: Literal["X", "Z"] = "Z",
        rounds: int = 2,
        noise_params: NoiseConfig | None = None,
        noise_model: str = "circuit_level",
    ):
        if type(distance) is not int or distance < 3 or distance % 2 == 0:
            raise ValueError("distance must be odd and at least 3")
        if type(rounds) is not int or rounds < 1:
            raise ValueError("rounds must be a positive integer")
        if protocol not in ("ghz", "bell_teleportation"):
            raise ValueError("protocol must be ghz or bell_teleportation")
        if scheme not in ("tg", "ls_zz", "ls_xx") or (protocol == "ghz" and scheme == "ls_xx"):
            raise ValueError(f"Unsupported scheme {scheme!r} for {protocol}")
        if basis not in ("X", "Z"):
            raise ValueError("basis must be X or Z")
        if not isinstance(rotated, bool):
            raise ValueError("rotated must be a boolean")
        self.distance = distance
        self.protocol = protocol
        self.scheme = scheme
        self.rotated = rotated
        self.basis = basis
        super().__init__(
            extraction_block_class=(
                RotatedSurfaceCodeExtractionBlock if rotated else UnrotatedSurfaceCodeExtractionBlock
            ),
            rounds=rounds,
            noise_params=noise_params,
            noise_model=noise_model,
        )

    def _unrotated_experiment(self):
        noise = dict(noise_params=self.noise_params, noise_model=self.noise_model, if_detector=self.if_detector)
        if self.protocol == "ghz":
            step = 2 * self.distance
            return GHZExperiment(
                distance=self.distance, offset_patch2=(step, 0), offset_patch3=(0, step),
                measure_basis_patch1=self.basis, measure_basis_patch2=self.basis,
                measure_basis_patch3=self.basis, rounds_before=self.rounds,
                rounds_after=self.rounds, **noise,
            )
        options = dict(distance=self.distance, rounds_pre=self.rounds, teleport_state=self.basis)
        if self.scheme == "tg":
            return BellTeleportTG(**options, **noise)
        experiment = BellTeleportZZLS if self.scheme == "ls_zz" else BellTeleportXXLS
        return experiment(rounds_ls=self.rounds, **options, **noise)

    def build(self) -> stim.Circuit:
        """Build the circuit and expose its physical layout as ``system``."""
        ghz = self.protocol == "ghz"
        if not self.rotated and not (ghz and self.scheme == "ls_zz"):
            experiment = self._unrotated_experiment()
            circuit = experiment.build()
            self.system = experiment.system
            self.builder = experiment.builder
            self.tracker = experiment.tracker
            self.logical_executor = experiment.logical_executor
            return circuit

        code = RotatedSurfaceCode if self.rotated else UnrotatedSurfaceCode
        block = self.extraction_block_class
        coupler = RotatedTwoPatchCoupler if self.rotated else UnrotatedTwoPatchCoupler
        step = 2 * self.distance + (2 if self.rotated else 0)
        if self.scheme == "ls_zz":
            offsets = [(0, 0), (0, step), (0, 2 * step)]
        elif ghz:
            offsets = [(0, 0), (step, 0), (0, step)]
        else:
            offsets = [(0, 0), (step, 0), (2 * step, 0)]

        self.system = system = QECSystem()
        patches = [
            system.add_patch(code(distance=self.distance), name=f"patch{i}", offset=xy)
            for i, xy in enumerate(offsets, 1)
        ]
        if self.scheme != "tg":
            for a, b in ((2, 3), (1, 2)):
                system.register_coupler(
                    coupler(), patch_names=[f"patch{a}", f"patch{b}"],
                    name=f"coupler_{a}{b}", interaction_type=self.scheme[-2:].upper(),
                )
        self._setup_experiment()
        builder = self.builder
        builder.write_coordinates()

        def bases(axes):
            if self.rotated:
                return {
                    q: axis for patch, axis in zip(patches, axes, strict=True)
                    for q in patch.data_indices
                }
            # Unrotated surgery uses system-wide record order across all patches.
            patch_axes = dict(zip(("patch1", "patch2", "patch3"), axes, strict=True))
            return {
                q: patch_axes[owner] for q in system.data_indices
                if (owner := system.index_to_owner_map[q]) in patch_axes
            }

        def extract(count):
            builder.apply_syndrome_extraction(block(system).circuit, rounds=count)

        if self.scheme == "tg":
            builder.initialize(bases("XZZ" if ghz else self.basis + "XZ"), system.num_qubits)
            extract(self.rounds)
            executor = self.logical_executor
            executor.register_op_set(code, RotatedSurfaceCodeLogicalOpSet(extraction_block_class=block))
            p1, p2, p3 = patches
            pairs = ([p1, p2], [p1, p3]) if ghz else ([p2, p3], [p1, p2])
            for pair in pairs:
                executor.apply_logical_operation("transversal_cnot", pair)
                extract(self.rounds if ghz else 1)
            builder.apply_data_readout(bases(self.basis * 3 if ghz else "XZ" + self.basis))
        else:
            axis = "X" if self.scheme == "ls_zz" else "Z"
            builder.initialize(bases("XXX" if ghz else self.basis + axis * 2), system.num_qubits)
            extract(self.rounds)

            def merge(name):
                builder.activate_coupler(name)
                local = system.coupler_patches[name].data_indices
                bridge = {system.local_to_global_map[name][q]: axis for q in local}
                builder.initialize(bridge, system.num_qubits)
                extract(self.rounds)
                return bridge

            # Read the first bridge before the next merge to avoid idle errors.
            first = merge("coupler_23")
            builder.deactivate_coupler("coupler_23")
            builder.apply_data_readout(first)
            second = merge("coupler_12")
            final = bases(self.basis * 3 if ghz else axis * 2 + self.basis)
            # The final split and logical readout share a measurement layer.
            builder.apply_staged_data_readout({**final, **second}, stages=(
                DataReadoutStage(tuple(second), ("coupler_12",)),
                DataReadoutStage(tuple(final)),
            ))

        if self.noise_params is not None:
            return builder.build_noisy_circuit(self.noise_params, self.noise_model)
        return builder.to_stim_circuit()
