"""Encoded memory for punctured quantum Reed–Muller codes."""

from typing import Literal, Optional

import stim

from lightstim.ir.experiment import QECExperiment
from lightstim.ir.qec_system import QECSystem
from lightstim.noise.config import NoiseConfig
from lightstim.qec_code.PQRM import (
    PQRMExtractionBlock,
    PQRMLogicalOpSet,
    PQRMPatch,
    PQRM_SUPPORTED_PARAMS,
)


class PQRMMemoryExperiment(QECExperiment):
    """Store a logical Pauli eigenstate in a punctured PQRM(1, m-2, m) patch.

    The hypercube encoder prepares the +1 eigenstate of the selected basis.
    Each round measures the Z stabilizers. The final data readout measures
    the logical Pauli in the preparation basis. All shots are retained.
    """

    def __init__(
        self,
        m: int,
        *,
        rounds: int = 2,
        basis: Literal["X", "Y", "Z"] = "Z",
        patch_name: str = "memory",
        noise_params: Optional[NoiseConfig] = None,
        noise_model: str = "circuit_level",
    ):
        if type(m) is not int or (1, m - 2, m) not in PQRM_SUPPORTED_PARAMS:
            raise ValueError("m must be 4, 5, or 6")
        if type(rounds) is not int or rounds < 1:
            raise ValueError("rounds must be a positive integer")
        if basis not in ("X", "Y", "Z"):
            raise ValueError("basis must be 'X', 'Y', or 'Z'")
        if not isinstance(patch_name, str) or not patch_name:
            raise ValueError("patch_name must be a nonempty string")
        super().__init__(PQRMExtractionBlock, rounds, noise_params, noise_model)
        self.m = m
        self.basis = basis
        self.patch_name = patch_name

    def build(self) -> stim.Circuit:
        self.system = QECSystem()
        # Hypercube edges are defined by the original binary vertex labels.
        # The encoder uses patch_name to map them to the system's qubit indices.
        patch = PQRMPatch(rx=1, rz=self.m - 2, m=self.m, punctured=True)
        self.system.add_patch(patch, name=self.patch_name)
        self._setup_experiment()
        self.logical_executor.register_op_set(PQRMPatch, PQRMLogicalOpSet())
        self.builder.write_coordinates()
        self.logical_executor.apply_logical_operation(
            "hypercube_encode", [patch], target_state=self.basis, patch_name=self.patch_name,
        )
        # Express the encoder's output generators in the patch's stabilizer basis
        # before comparing the first syndrome to the prepared state.
        self.builder.stabilizer_canonicalization()
        self.builder.apply_syndrome_extraction(
            self.extraction_block_class(self.system).circuit, rounds=self.rounds,
        )
        self.builder.apply_data_readout({q: self.basis for q in sorted(self.system.data_indices)})
        if self.noise_params is not None:
            return self.builder.build_noisy_circuit(self.noise_params, self.noise_model)
        return self.builder.to_stim_circuit()
