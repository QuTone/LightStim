"""Steane T teleportation with a physical magic seed and in-circuit feedback.

See the Clifft T gate teleportation guide for the readout model and conventions.
https://unitaryfoundation.github.io/clifft/stable/guide/t-gate-teleportation/
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import stim

from lightstim.evaluation import DeliveryContext, Evaluation, FramedPauli
from lightstim.ir.builder import CircuitBuilder
from lightstim.ir.qec_system import QECSystem
from lightstim.ir.tracker import SyndromeTracker
from lightstim.qec_code.color_code import ColorCode, ColorCodeLogicalOpSet
from lightstim.simulation.decoder_backend import DecoderContext, compile_feedback_table, get_decoder


@lru_cache(maxsize=1)
def _readout_table(checks):
    """Compile a model of seven independent 1% readout errors, with no gate faults."""
    model = stim.DetectorErrorModel()
    for q in range(7):
        # Target L0 is a flip of the all-seven parity, not the teleportation bit.
        targets = [stim.target_relative_detector_id(i) for i, row in enumerate(checks) if q in row]
        model.append("error", 0.01, targets + [stim.target_logical_observable_id(0)])
    return compile_feedback_table(
        get_decoder("mle-ilp"), DecoderContext(dem=model), target_observables=(0,),
    )


def _records(indices, count):
    return " ".join(f"rec[{i - count}]" for i in indices)


def _pauli(row):
    return FramedPauli("*".join(f"{axis}{q}" for q, axis in row["pauli"].items()), ())


@dataclass(frozen=True, kw_only=True)
class SteaneTTeleportationExperiment:
    """Deliver T|+> using two ideal distance-three 6.6.6 color-code blocks.

    The magic seed receives one physical T before unitary encoding. The
    encoder is not fault tolerant. The first seven records are Z readouts
    of the magic block. 'lookup' appends three syndrome bits, the predicted
    flip and the corrected decision. It uses a fixed 1% readout prior in
    the decoder only. 'parity' appends just the raw parity. 'none' omits
    feedback as a negative control. Both logical outcomes are retained.

    With reference=True, entangle the input with a third block before
    teleportation. After feedback, a diagnostic logical CX uncomputes the
    Bell preparation, so the expected joint output is |T> times |0>.
    """

    feedback: Literal["lookup", "parity", "none"] = "lookup"
    reference: bool = False

    def __post_init__(self):
        if self.feedback not in ("lookup", "parity", "none"):
            raise ValueError("feedback must be 'lookup', 'parity' or 'none'")
        if not isinstance(self.reference, bool):
            raise TypeError("reference must be a bool")

    def _schedule(self):
        system = QECSystem()
        names = ("data", "magic", "reference") if self.reference else ("data", "magic")
        patches = {
            name: system.add_patch(
                ColorCode(distance=3, lattice_family="666", layout="superdense"),
                name=name, offset=(7 * i, 0),
            )
            for i, name in enumerate(names)
        }
        data, magic = patches["data"], patches["magic"]
        builder = CircuitBuilder(SyndromeTracker(system.num_qubits, system.num_logicals), system)
        builder.write_coordinates()
        ops = ColorCodeLogicalOpSet()
        ops.encode(builder, data, method="cnot", logical_basis="X")
        if self.reference:
            ops.encode(builder, patches["reference"], method="cnot", logical_basis="Z")
        seed = ops.encoder_input(magic, method="cnot")
        builder.initialize({seed: "X"}, n=system.num_qubits)
        builder.apply_unitary_block(f"T {seed}")
        ops.encode(builder, magic, method="cnot")
        builder.stabilizer_canonicalization()
        diagnostic = None
        if self.reference:
            start = len(builder.circuit)
            ops.transversal_cnot(builder, data, patches["reference"])
            # The Bell preparation CX is its own inverse.
            diagnostic = builder.circuit[start:]
        ops.transversal_cnot(builder, data, magic)
        builder.apply_data_readout({q: "Z" for q in sorted(magic.data_indices)})
        return builder, patches, diagnostic

    def build_proxy(self) -> stim.Circuit:
        """Draw the schedule through magic readout. S[true-T] marks the physical T.

        Use build_delivery() for the true T gate and conditional correction.
        """
        return self._schedule()[0].to_stim_circuit()

    def build_delivery(self) -> DeliveryContext:
        """Build noiseless Clifft text for verification, including any diagnostic."""
        builder, patches, diagnostic = self._schedule()
        proxy = builder.to_stim_circuit()
        if proxy.num_measurements != 7:
            raise ValueError("Expected seven magic-block measurements")
        program = [builder.to_clifft_text().rstrip()]
        if self.feedback != "none":
            if self.feedback == "lookup":
                checks = Evaluation(proxy).inspect().detector_records
                if len(checks) != 3 or proxy.reference_detector_and_observable_signs()[0].any():
                    raise ValueError("Expected three zero-reference Steane readout checks")
                for i, row in enumerate(checks):
                    program.append(f"MPARITY {_records(row, 7 + i)}")
                table = _readout_table(checks)
                program.append(table.to_clifft("steane", rec_offsets=(-3, -2, -1)).rstrip())
                # Seven measurements, three syndrome bits and one predicted flip.
                program.append(f"MPARITY {_records(range(7), 11)} rec[-1]")
            else:
                program.append(f"MPARITY {_records(range(7), 7)}")
            # Seven physical S-daggers implement logical S on the Steane code.
            for q in sorted(patches["data"].data_indices):
                program.append(f"CS_DAG rec[-1] {q}")
        if diagnostic is not None:
            program.extend(("# Diagnostic only: undo Bell preparation", str(diagnostic)))

        outputs = ("data", "reference") if self.reference else ("data",)
        blocks = [patches[name] for name in outputs]
        pairs = []
        for patch in blocks:
            logicals = {row["type"]: _pauli(row) for row in patch.logical_ops}
            pairs.append((logicals["X"], logicals["Z"]))
        return DeliveryContext(
            "\n".join(program) + "\n",
            data_qubits=tuple(q for patch in blocks for q in sorted(patch.data_indices)),
            checks=tuple(_pauli(row) for patch in blocks for row in patch.stabilizers),
            logical_xz=tuple(pairs),
            outputs=tuple((name, 0) for name in outputs),
            postselect=(),
        )
