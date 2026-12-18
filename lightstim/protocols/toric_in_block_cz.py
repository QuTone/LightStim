"""Test a single logical CZ between the two logical qubits of one torus."""

import stim

from lightstim.ir.experiment import QECExperiment
from lightstim.ir.qec_system import QECSystem
from lightstim.noise.config import NoiseConfig
from lightstim.qec_code.surface_code.toric import (
    ToricCode,
    ToricCodeExtractionBlock,
    ToricCodeLogicalOpSet,
)


class ToricInBlockCZExperiment(QECExperiment):
    """Prepare logical ++, apply CZ and read one graph-state stabilizer.

    The two destructive readouts use separate circuits. Basis "XZ" checks
    X0 Z1 and "ZX" checks Z0 X1. Each circuit has one observable, including
    syndrome-dependent signs tracked during preparation and extraction.
    The rounds parameter counts syndrome cycles on *each* side of the gate.
    """

    def __init__(
        self,
        distance: int = 3,
        basis: str = "XZ",
        rounds: int = 2,
        scheduling: str = "6tick",
        noise_params: NoiseConfig | None = None,
        noise_model: str = "circuit_level",
    ):
        if type(distance) is not int or distance < 3:
            raise ValueError("distance must be an integer at least 3")
        if type(rounds) is not int or rounds < 1:
            raise ValueError("rounds must be a positive integer")
        basis = str(basis).upper()
        if basis not in ("XZ", "ZX"):
            raise ValueError("basis must be 'XZ' or 'ZX'")
        if scheduling not in ToricCodeExtractionBlock.SCHEDULES:
            raise ValueError("scheduling must be '6tick' or '4tick'")
        super().__init__(ToricCodeExtractionBlock, rounds, noise_params, noise_model)
        self.distance = distance
        self.basis = basis
        self.scheduling = scheduling
        self.patch = None

    def build(self) -> stim.Circuit:
        """Return a fresh circuit with optional noise throughout the experiment."""
        self.system = QECSystem()
        self.patch = self.system.add_patch(ToricCode(distance=self.distance), name="torus")
        self._setup_experiment()
        self.logical_executor.register_op_set(ToricCode, ToricCodeLogicalOpSet())
        self.builder.write_coordinates()
        data = sorted(self.patch.data_indices)
        self.builder.initialize({q: "X" for q in data}, self.system.num_qubits)
        se = self.extraction_block_class(self.system, scheduling=self.scheduling)
        self.builder.apply_syndrome_extraction(se.circuit, rounds=self.rounds)
        self.logical_executor.apply_logical_operation("in_block_cz", [self.patch])
        self.builder.apply_syndrome_extraction(se.circuit, rounds=self.rounds)
        # The odd-odd data sublattice carries logical 0, the even-even one 1.
        readout = {
            q: self.basis[0] if self.patch.qubit_coords[q][0] % 2 else self.basis[1]
            for q in data
        }
        self.builder.apply_data_readout(readout)
        return self._inject_noise(self.builder.to_stim_circuit())
