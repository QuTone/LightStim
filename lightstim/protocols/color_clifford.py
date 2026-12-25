"""Logical Clifford probes and Steane correction on triangular 6.6.6 color codes."""

import stim

from lightstim.ir.experiment import QECExperiment
from lightstim.ir.qec_system import QECSystem
from lightstim.noise.config import NoiseConfig
from lightstim.protocols.cnot_trans import _TransversalExperiment
from lightstim.qec_code.color_code import (
    ColorCode,
    ColorCodeBellFlaggingBlock,
    ColorCodeBellMultiplexingBlock,
    ColorCodeLogicalOpSet,
    ColorCodeSpaceMultiplexingBlock,
    ColorCodeSurgeryBlock,
    ColorCodeTimeMultiplexingBlock,
)


_SCHEDULES = {
    "bell_multiplexing": ("superdense", ColorCodeBellMultiplexingBlock),
    "bell_flagging": ("superdense", ColorCodeBellFlaggingBlock),
    "space_multiplexing": ("superdense", ColorCodeSpaceMultiplexingBlock),
    "time_multiplexing": ("triangular", ColorCodeTimeMultiplexingBlock),
}
COLOR_CLIFFORD_SCHEDULES = tuple(_SCHEDULES)
COLOR_GATE_BASES = {"H": ("Z", "X"), "S": ("X", "Y"), "S_DAG": ("X", "Y")}
_OPERATIONS = {
    "H": "transversal_hadamard",
    "S": "transversal_s",
    "S_DAG": "transversal_s_dag",
    "CNOT": "transversal_cnot",
}


def _validate_size(distance, rounds):
    if type(distance) is not int or distance < 3 or distance % 2 == 0:
        raise ValueError("distance must be an odd integer of at least 3")
    if type(rounds) is not int or rounds < 1:
        raise ValueError("rounds must be a positive integer")


class ColorCodeCliffordExperiment(_TransversalExperiment):
    """Probe a transversal gate between two intervals of syndrome extraction.

    Each interval lasts ``rounds`` full rounds on one or two complete patches.
    H maps +Z to +X. S and S_DAG map +X to +Y and -Y respectively.
    For CNOT, choose X or Z independently for each preparation and readout.
    The default CNOT probe measures the XX correlation of a logical Bell pair.
    Some choices give no deterministic logical observable. Inspect
    ``circuit.num_observables`` before using a circuit for error-rate estimates.
    """

    def __init__(
        self,
        distance: int,
        gate: str,
        *,
        rounds: int = 1,
        schedule: str = "bell_multiplexing",
        control_init: str = "X",
        target_init: str = "Z",
        control_meas: str = "X",
        target_meas: str = "X",
        noise_params: NoiseConfig | None = None,
        noise_model: str = "circuit_level",
    ):
        _validate_size(distance, rounds)
        if gate not in _OPERATIONS:
            raise ValueError("gate must be H, S, S_DAG or CNOT")
        if schedule not in _SCHEDULES:
            raise ValueError(f"Expected a full-patch schedule from {COLOR_CLIFFORD_SCHEDULES}")
        self.distance = distance
        self.gate = gate
        self.schedule = schedule
        self.layout, block = _SCHEDULES[schedule]
        if gate == "CNOT":
            self.inputs = (control_init, target_init)
            self.outputs = (control_meas, target_meas)
            if any(axis not in ("X", "Z") for axis in self.inputs + self.outputs):
                raise ValueError("CNOT preparation and readout must use X or Z")
        else:
            initial, final = COLOR_GATE_BASES[gate]
            self.inputs, self.outputs = (initial,), (final,)
        super().__init__(block, rounds, noise_params, noise_model)

    def build(self) -> stim.Circuit:
        self.system = QECSystem()
        names = ("control", "target") if self.gate == "CNOT" else ("patch",)
        patches = [
            self.system.add_patch(
                ColorCode(distance=self.distance, layout=self.layout),
                name=name, offset=((2 * self.distance + 2) * i, 0),
            )
            for i, name in enumerate(names)
        ]
        self._setup_experiment()
        self.logical_executor.register_op_set(ColorCode, ColorCodeLogicalOpSet())

        def bases(axes):
            return {q: axis for patch, axis in zip(patches, axes, strict=True)
                    for q in patch.data_indices}

        self.builder.write_coordinates()
        self.builder.initialize(bases(self.inputs), self.system.num_qubits)
        self._apply_gate(_OPERATIONS[self.gate], patches, self.rounds, self.rounds)
        self.builder.apply_data_readout(bases(self.outputs))
        return self._inject_noise(self.builder.circuit)


class ColorCodeSteaneExperiment(QECExperiment):
    """Prepare three blocks and run one Steane syndrome cycle.

    ``rounds`` counts Bell-multiplexed preparation rounds on all three blocks.
    The two encoded ancillas are measured once without postselection. The
    data block is measured in its input basis to verify logical preservation.
    """

    def __init__(
        self,
        distance: int,
        *,
        rounds: int = 1,
        basis: str = "Z",
        noise_params: NoiseConfig | None = None,
        noise_model: str = "circuit_level",
    ):
        _validate_size(distance, rounds)
        if basis not in ("X", "Y", "Z"):
            raise ValueError("basis must be X, Y or Z")
        self.distance = distance
        self.basis = basis
        super().__init__(ColorCodeSurgeryBlock, rounds, noise_params, noise_model)

    def build(self) -> stim.Circuit:
        self.system = QECSystem()
        zero, data, plus = [
            self.system.add_patch(
                ColorCode(distance=self.distance, layout="superdense"),
                name=name, offset=(2 * self.distance * i, 0),
            )
            for i, name in enumerate(("zero", "data", "plus"))
        ]
        self._setup_experiment()
        self.logical_executor.register_op_set(ColorCode, ColorCodeLogicalOpSet())
        self.builder.write_coordinates()

        def basis_map(patch, axis):
            return dict.fromkeys(sorted(patch.data_indices), axis)

        # Project onto +X before applying the signed logical S for a +Y input.
        initial = "X" if self.basis == "Y" else self.basis
        self.builder.initialize(
            basis_map(zero, "Z") | basis_map(data, initial) | basis_map(plus, "X"),
            self.system.num_qubits,
        )
        self.builder.apply_syndrome_extraction(
            self.extraction_block_class(self.system).circuit, rounds=self.rounds,
        )
        if self.basis == "Y":
            self.logical_executor.apply_logical_operation("transversal_s", [data])

        # X propagates from control to target and Z in the reverse direction.
        # The ancilla face parities reveal the data syndromes without measuring
        # the logical state of the data block.
        self.logical_executor.apply_logical_operation("transversal_cnot", [zero, data])
        self.builder.apply_data_readout(basis_map(zero, "X"))
        self.logical_executor.apply_logical_operation("transversal_cnot", [data, plus])
        self.builder.apply_data_readout(basis_map(plus, "Z"))
        self.builder.apply_data_readout(basis_map(data, self.basis))
        return self._inject_noise(self.builder.circuit)
