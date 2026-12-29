"""Deliver an encoded magic state with a transversal physical phase layer."""

from numbers import Real
from typing import Literal

import stim

from lightstim.evaluation import DeliveryContext, FramedPauli
from lightstim.ir.builder import CircuitBuilder
from lightstim.ir.qec_system import QECSystem
from lightstim.ir.tracker import SyndromeTracker
from lightstim.qec_code.PQRM import PQRMLogicalOpSet, PQRMPatch


def _pauli(row):
    return FramedPauli("*".join(f"{axis}{q}" for q, axis in row["pauli"].items()), ())


class PQRMTransversalTExperiment:
    """Apply logical T or T† to encoded |+⟩ in PQRM(1, 2, 4).

    The hypercube encoder prepares |+⟩. The physical layer has the opposite
    direction to the logical gate. The words supporting logical zero have
    weights 0 or 8, while their complements supporting logical one have
    weights 15 or 7. Thus physical T† gives logical one a phase of exp(iπ/4).

    The preparation is ideal. No memory extraction rounds intervene between
    the phase and delivery or destructive readout. Only the transversal
    phase receives noise in this isolated gate experiment.
    """

    def __init__(self, *, gate: Literal["T", "T_DAG"] = "T"):
        if gate not in ("T", "T_DAG"):
            raise ValueError("gate must be 'T' or 'T_DAG'")
        self.gate = gate

    def _schedule(self):
        system = QECSystem()
        # The encoder uses the original hypercube labels 1..15. Map them
        # to circuit indices exactly once via the registered patch name.
        patch = PQRMPatch(rx=1, rz=2, m=4, punctured=True)
        system.add_patch(patch, name="data")
        builder = CircuitBuilder(SyndromeTracker(system.num_qubits, system.num_logicals), system)
        builder.write_coordinates()
        PQRMLogicalOpSet().hypercube_encode(builder, patch, target_state="X", patch_name="data")
        builder.stabilizer_canonicalization()
        physical = "T_DAG" if self.gate == "T" else "T"
        builder.apply_unitary_block(f"{physical} {' '.join(map(str, sorted(system.data_indices)))}")
        return system, builder

    @staticmethod
    def _phase_noise(circuit, data, p):
        if not isinstance(p, Real) or isinstance(p, bool) or not 0 <= p <= 1:
            raise ValueError("Expected a gate error probability in [0, 1]")
        if p:
            circuit.append("DEPOLARIZE1", data, float(p))

    def build_readout(self, basis: Literal["X", "Y"], *, p: float = 0.0) -> str:
        """Return Clifft text for a direct, ideal transversal readout.

        Each physical phase receives independent depolarization with total
        probability p. Four parity checks diagnose the measured axis. OBS 0
        is the raw parity of all 15 readouts. Negate the Y product for logical
        Y. EXP_VAL gives that same unsigned physical product before readout
        on each simulated trajectory, allowing a check of rare parity flips
        without counting intrinsic measurement randomness as a gate fault.
        """
        if basis not in ("X", "Y"):
            raise ValueError("Expected readout basis X or Y")
        system, builder = self._schedule()
        data = sorted(system.data_indices)
        self._phase_noise(builder.circuit, data, p)
        prefix = builder.to_clifft_text() + "\n"
        builder.apply_data_readout({q: basis for q in data})
        # The S proxy can have a fixed logical Y eigenvalue. Keep the
        # tracker checks, but select a common physical parity for both axes.
        program = builder.to_clifft_text()
        if not program.startswith(prefix):
            raise ValueError("Readout changed the phase prefix")
        readout = [line for line in program[len(prefix):].splitlines()
                   if not line.startswith("OBSERVABLE_INCLUDE")]
        product = "*".join(f"{basis}{q}" for q in data)
        parity = " ".join(f"rec[-{i}]" for i in range(1, 16))
        return prefix + "\n".join([f"EXP_VAL {product}", *readout, f"OBSERVABLE_INCLUDE(0) {parity}"]) + "\n"

    def build_delivery(self) -> DeliveryContext:
        """Return a noiseless Clifft program and its signed output encoding."""
        system, builder = self._schedule()
        logical = {row["type"]: _pauli(row) for row in system.logical_ops}
        return DeliveryContext(
            builder.to_clifft_text().rstrip() + "\n", data_qubits=tuple(sorted(system.data_indices)),
            checks=tuple(_pauli(row) for row in system.active_stabilizers),
            logical_xz=((logical["X"], logical["Z"]),), postselect=(),
        )

    def build_proxy(self) -> stim.Circuit:
        """Draw the schedule with tagged S or S-dagger in place of each T or T-dagger.

        Use build_delivery() for physical state verification.
        """
        _, builder = self._schedule()
        return builder.to_stim_circuit()
