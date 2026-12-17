"""Common preparation and readout for unrotated surface-code resizing."""

from __future__ import annotations

from typing import Literal

import stim

from lightstim.ir.experiment import QECExperiment
from lightstim.ir.qec_system import QECSystem
from lightstim.noise.config import NoiseConfig
from lightstim.qec_code.surface_code.unrotated import (
    UnrotatedSurfaceCode,
    UnrotatedSurfaceCodeExtractionBlock,
    UnrotatedSurfaceCodeLogicalOpSet,
)


class _UnrotatedSurfaceResizeExperiment(QECExperiment):
    def __init__(
        self,
        distance: int,
        target_distance: int,
        basis: str,
        rounds: int,
        source_rounds: int,
        direction: str,
        noise_params: NoiseConfig | None,
        noise_model: str,
    ):
        for name, value in (("distance", distance), ("target_distance", target_distance)):
            if type(value) is not int or value < 3 or value % 2 == 0:
                raise ValueError(f"{name} must be an odd integer at least 3")
        if type(source_rounds) is not int or source_rounds < 1:
            raise ValueError("source_rounds must be a positive integer")
        basis = str(basis).upper()
        if basis not in {"X", "Z"}:
            raise ValueError("basis must be 'X' or 'Z'")
        super().__init__(
            extraction_block_class=UnrotatedSurfaceCodeExtractionBlock,
            rounds=rounds,
            noise_params=noise_params,
            noise_model=noise_model,
        )
        self.distance = distance
        self.target_distance = target_distance
        self.basis = basis
        self.source_rounds = source_rounds
        self.direction = direction
        self.source_patch = None
        self.output_patch = None

    def _build_resize(self, operation: Literal["enlarge", "shrink"]) -> stim.Circuit:
        self.system = QECSystem()
        self.source_patch = self.system.add_patch(
            UnrotatedSurfaceCode(distance=self.distance), name="patch",
        )
        self._setup_experiment()
        self.logical_executor.register_op_set(
            UnrotatedSurfaceCode,
            UnrotatedSurfaceCodeLogicalOpSet(self.extraction_block_class),
        )
        self.builder.write_coordinates()
        self.builder.initialize(
            {q: self.basis for q in sorted(self.source_patch.data_indices)},
            n=self.system.num_qubits,
        )
        # Match the native four-layer schedule used inside both resize operations.
        source_se = self.extraction_block_class(self.system, scheduling="4tick")
        self.builder.apply_syndrome_extraction(source_se.circuit, rounds=self.source_rounds)
        self.output_patch = self.logical_executor.apply_logical_operation(
            operation, [self.source_patch],
            target_distance=self.target_distance,
            direction=self.direction,
            rounds=self.rounds,
        )
        self.builder.apply_data_readout(
            {q: self.basis for q in sorted(self.output_patch.data_indices)},
        )
        return self._inject_noise(self.builder.to_stim_circuit())
