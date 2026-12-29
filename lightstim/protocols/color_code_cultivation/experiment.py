"""Cultivate one live magic state on a triangular distance-three color code.

Protocol by C. Gidney, N. Shutty and C. Jones, arXiv:2409.17595, Figs. 6-7.
The two stages are unitary injection with a modified superdense cycle,
then a d=3 double-check. The 39 occupied layers follow the original
construction with S and S† promoted to T and T†. Timing follows the
benchmark below, which omits empty layers in the unoptimized construction.
The gate schedule adapts the true-T benchmark from H. Li et al.,
"SOFT: Simulating quantum fault tolerance" (2025), under Apache-2.0
(see LICENSE), as distributed by Clifft:

https://github.com/haoliri0/SOFT/blob/main/magic_state_cultivation/circuits/circuit_d3_p0.001.stim
https://github.com/unitaryfoundation/clifft/blob/ff495bd3e676074475c3e67349fa0d0104705b64/docs/guide/circuits/circuit_d3_t_gate_p0.001.stim

Changes in LightStim include mapping the schedule onto ColorCode, generating
detector parities with the tracker, removing noise and the final analysis
rotation, MPPs and observable, and offering the complex-conjugate schedule.
"""

from dataclasses import dataclass
from typing import Literal

import stim

from lightstim.evaluation import DeliveryContext, Evaluation, FramedPauli
from lightstim.ir.builder import CircuitBuilder
from lightstim.ir.qec_system import QECSystem
from lightstim.ir.tracker import SyndromeTracker
from lightstim.qec_code.color_code import ColorCode


class _CultivationOps:
    """Injection and folding act inside the code formation circuit."""

    def __init__(self, builder: CircuitBuilder, *, conjugate: bool):
        self.builder = builder
        self.conjugate = conjugate
        # The benchmark numbers sites in lexicographic (x, y) order.
        coords = builder.system.qubit_coords
        self.q = tuple(sorted(coords, key=coords.__getitem__))

    def _prepare(self, xs, zs=()):
        bases = {self.q[i]: "X" for i in xs}
        bases.update({self.q[i]: "Z" for i in zs})
        self.builder.initialize(bases, len(self.q))

    def _phase(self, gate, sites):
        if self.conjugate:
            gate = {"T": "T_DAG", "T_DAG": "T"}[gate]
        self.builder.apply_unitary_block(f"{gate} " + " ".join(str(self.q[i]) for i in sites))

    def _cx(self, *layers):
        for layer in layers:
            block = stim.Circuit()
            block.append("CX", [self.q[i] for i in layer])
            self.builder.apply_unitary_block(block)

    def _measure(self, group, xs, zs=()):
        block = stim.Circuit("TICK")
        if zs:
            block.append("M", [self.q[i] for i in zs])
        block.append("MX", [self.q[i] for i in xs])
        self.builder.apply_syndrome_extraction(block, postselect_group=group)

    def inject(self):
        """Prepare the unitary injection and extract seven acceptance checks."""
        self._prepare((7, 10, 12, 3, 2, 4, 14, 0, 5, 13), (11, 8, 6))
        self._cx(
            (7, 11, 10, 6, 12, 8), (7, 8, 10, 11), (7, 6, 12, 11),
            (2, 6, 4, 8, 14, 11), (6, 2, 8, 4, 11, 14),
            (3, 4, 13, 14), (3, 2, 14, 13), (4, 3), (2, 3),
        )
        self._phase("T_DAG", (3,))
        self._cx((2, 3), (4, 3), (0, 2, 5, 4), (2, 0, 4, 5))

        self.builder.circuit.append("TICK")
        self._prepare((2, 11, 4), (6, 14, 8, 9))
        self._cx(
            (2, 6, 4, 8, 5, 9, 11, 14), (2, 0, 6, 10, 8, 12, 9, 5, 11, 7),
            (2, 3, 6, 7, 8, 9, 11, 12), (4, 3, 8, 7, 11, 10, 14, 13),
            (3, 4, 7, 8, 10, 11, 13, 14), (0, 2, 7, 11, 10, 6, 12, 8),
            (3, 2, 7, 6, 9, 8, 12, 11), (2, 6, 4, 8, 11, 14),
        )
        self._measure("injection", (2, 11, 4), (6, 14, 8, 5))

    def double_check(self):
        """Fold onto the center, measure and reprepare it, then unfold."""
        flags = (14, 11, 6, 2, 8, 1)
        data = (0, 3, 7, 9, 10, 12, 13)
        fold = (
            (1, 0, 2, 3, 6, 7, 8, 9, 11, 10, 14, 13),
            (3, 1, 7, 8, 11, 14), (7, 3, 11, 12), (7, 11),
        )
        self.builder.circuit.append("TICK")
        self.builder.mark_boundary("injection")
        self._prepare(flags)
        self._phase("T_DAG", data)
        self._cx(*fold)
        self._measure("double-check", (7,))
        self.builder.circuit.append("TICK")
        self._prepare((7,))
        self._cx(*reversed(fold))
        self._phase("T", data)
        self._measure("double-check", flags)
        self.builder.circuit.append("TICK")
        self.builder.mark_live_boundary()


def _pauli(row):
    return FramedPauli("*".join(f"{axis}{q}" for q, axis in row["pauli"].items()), ())


@dataclass(frozen=True, kw_only=True)
class ColorCodeCultivationExperiment:
    """Noiseless d=3 injection and cultivation, stopping before escape.

    Postselect all checks in both stages. The default gate="T_DAG" follows
    the benchmark through its last flag and delivers T†|+⟩ in the patch's
    positive X and Z convention. Set gate="T" to prepare T|+⟩. This swaps
    every T and T† in both stages, complex conjugating the state because
    all other gates, preparations and measurements are real. Both variants
    use the same logical axes and require no correction at delivery.

    The gate names describe a fixed output state. This experiment makes
    no claim about applying a logical gate to arbitrary inputs or noisy yield.
    """

    gate: Literal["T_DAG", "T"] = "T_DAG"

    def __post_init__(self):
        if self.gate not in ("T_DAG", "T"):
            raise ValueError("gate must be 'T_DAG' or 'T'")

    def _schedule(self):
        patch = ColorCode(distance=3, layout="superdense")
        for x, y in ((0, 1), (1, 3)):
            patch.add_qubit(x, y, "syndrome")
        system = QECSystem()
        system.add_patch(patch, name="data")
        # During injection and folding even the central data qubit is
        # measured and reset. Track the entire fixed preparation until the
        # six patch stabilizers become the delivered code's checks.
        output_checks = system.active_stabilizer_indices.copy()
        system.active_stabilizer_indices.clear()
        builder = CircuitBuilder(SyndromeTracker(system.num_qubits, expected_num_logicals=0), system)
        builder.write_coordinates()
        ops = _CultivationOps(builder, conjugate=self.gate == "T")
        ops.inject()
        ops.double_check()
        system.active_stabilizer_indices.update(output_checks)
        return system, builder

    def build_delivery(self) -> DeliveryContext:
        """Return the physical Clifft program and all accepted record parities."""
        system, builder = self._schedule()
        # The tracker may add earlier injection checks to a later parity.
        # With full postselection those rows have already been fixed to zero.
        records = Evaluation(builder.to_stim_circuit()).inspect().detector_records
        logical = {row["type"]: row for row in system.logical_ops}
        return DeliveryContext(
            builder.to_clifft_text().rstrip() + "\n",
            data_qubits=tuple(sorted(system.data_indices)),
            checks=tuple(_pauli(row) for row in system.active_stabilizers),
            logical_xz=((_pauli(logical["X"]), _pauli(logical["Z"])),),
            postselect=tuple((row, 0) for row in records),
        )

    def build_proxy(self) -> stim.Circuit:
        """Draw the schedule using tagged S and S† in place of T and T†.

        Use build_delivery() for physical state verification.
        """
        _, builder = self._schedule()
        return builder.to_stim_circuit()
