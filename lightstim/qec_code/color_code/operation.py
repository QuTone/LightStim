"""Unitary encoding and transversal Clifford gates for ColorCode.

Adapted from Maggie Bao's PR #98. Phase gates extend the original d=3-only
uniform implementation to the registered color-code checks at larger distances.
The S/S_DAG pattern satisfies the signed-support conditions of Kubica and
Beverland, arXiv:1410.0069, Sec. II.3 / Eqs. (8)-(12), solved algebraically
instead of depending on a particular geometric embedding or vertex numbering.
"""

import numpy as np
import stim

from lightstim.ir.operation import CSSLogicalOpSet
from lightstim.qec_code._operation_utils import require_global_patch
from lightstim.utils.linear_algebra import row_echelon
from .code_patch import ColorCode
from ._encoders import encoder_for
from .rzz_injection import ColorCodeRZZInjectionPlan
from .SE_block import ColorCodeBellMultiplexingBlock


class ColorCodeLogicalOpSet(CSSLogicalOpSet):
    """Color-code X, Z, H, S, S_DAG, plus inherited inter-patch CNOT.

    Methods act on global patch views returned by system.add_patch(). They
    preserve the registered logical convention, including the sign of logical
    Y. They operate at a full code boundary; inserting them inside a middle-out
    extraction cycle requires a separately validated spacetime construction.
    """

    def __init__(self):
        super().__init__()
        self.name = "ColorCode"

    @staticmethod
    def encoder_input(patch: ColorCode, *, method: str | None = None) -> int:
        """Return the input qubit for the selected method in this patch view."""
        encoder, wires = encoder_for(patch, method)
        return wires[encoder.input_wire]

    def encode(
        self, builder, patch, *, logical_basis: str | None = None,
        method: str | None = None, noiseless: bool = False,
    ) -> int:
        """Encode one qubit into a triangular color code and return its input ID.

        Select method="cnot" for distances 3, 5 and 7, or method="cz" for
        CC7 and CC17. The default uses CZ when available and CNOT otherwise.
        With logical_basis=None, prepare encoder_input(patch, method=method)
        first. The input may be entangled with a reference and its position
        can depend on the method. With X, Y or Z, this method prepares
        the respective +1 eigenstate instead. All other data must be inactive.
        Use the global patch from system.add_patch(). Canonicalize the tracker
        before subsequent syndrome extraction, once all patches are prepared.

        The circuits use no measurements or syndrome qubits. They allow
        nonlocal gates and are not fault-tolerant preparations. See _encoders
        for the source circuits and supported layouts.
        """
        name = require_global_patch(builder, patch)
        encoder, wires = encoder_for(patch, method)
        # Stabilizer IDs and data sets can coincide across systems, even
        # for different distance-three codes. Check the ordered wires too.
        registered, _ = builder.system.patches[name]
        expected, local = encoder_for(registered, method)
        mapping = builder.system.local_to_global_map[name]
        if (getattr(patch, "_registered_patch_name", None) != name
                or encoder != expected or wires != tuple(mapping[i] for i in local)):
            raise ValueError("Encoder does not match the builder's registered patch.")
        wire = wires[encoder.input_wire]
        if logical_basis not in (None, "X", "Y", "Z"):
            raise ValueError("logical_basis must be X, Y, Z or None.")
        active = builder.system.active_qubit_indices & patch.data_indices
        if logical_basis is None:
            if active != {wire}:
                raise ValueError(f"Only the encoder input q{wire} must be active.")
        elif active:
            raise ValueError("Encoding a Pauli eigenstate requires inactive data qubits.")

        # A caller-supplied input must survive the preparation of the other wires.
        initial = {
            q: "X" if i in encoder.plus else "Z"
            for i, q in enumerate(wires) if q != wire
        }
        if logical_basis is not None:
            initial[wire] = logical_basis
        builder.initialize(initial, n=builder.system.num_qubits, noiseless=noiseless)
        for layer in encoder.layers:
            block = stim.Circuit()
            for gate, targets in layer:
                block.append(gate, [wires[i] for i in targets])
            builder.apply_unitary_block(block, noiseless=noiseless)
        return wire

    def _supports(self, builder, patch):
        require_global_patch(builder, patch)
        if not isinstance(patch, ColorCode) or patch.num_logicals != 1:
            raise ValueError("ColorCodeLogicalOpSet requires a one-logical-qubit ColorCode patch.")
        by_basis = {}
        for basis in ("X", "Z"):
            supports = []
            for check in patch.stabilizers:
                if check.get("type") != basis:
                    continue
                support = frozenset(check["pauli"])
                if (not support or not support <= patch.data_indices
                        or set(check["pauli"].values()) != {basis} or len(support) % 2):
                    raise ValueError("Expected even-weight, pure X/Z color-code checks.")
                supports.append(support)
            by_basis[basis] = set(supports)
        if not by_basis["X"] or by_basis["X"] != by_basis["Z"]:
            raise ValueError("Color-code transversal gates require matching X/Z check supports.")
        xl = self._logical_support(patch, "X")
        zl = self._logical_support(patch, "Z")
        if xl != zl or len(xl) % 2 != 1:
            raise ValueError("Color-code transversal gates require matching odd-weight X/Z logicals.")
        return sorted(by_basis["X"], key=lambda s: tuple(sorted(s))), xl

    @staticmethod
    def _logical_support(patch, basis):
        ops = [op for op in patch.logical_ops if op.get("type") == basis]
        if len(ops) != 1:
            raise ValueError(f"Expected exactly one color-code {basis} logical.")
        op = ops[0]
        support = set(op["pauli"])
        if (not support or support != set(op["data_indices"])
                or not support <= patch.data_indices
                or set(op["pauli"].values()) != {basis}):
            raise ValueError(f"Expected a pure {basis} logical on color-code data qubits.")
        return sorted(support)

    def transversal_x(self, builder, patch, noiseless: bool = False):
        """Logical X via physical X on every color-code data qubit."""
        self._apply_pauli(builder, patch, "X", noiseless)

    def transversal_z(self, builder, patch, noiseless: bool = False):
        """Logical Z via physical Z on every color-code data qubit."""
        self._apply_pauli(builder, patch, "Z", noiseless)

    def _apply_pauli(self, builder, patch, basis, noiseless):
        # Even checks commute with the uniform Pauli; the odd opposite-basis
        # logical anticommutes. Thus it has the intended one-logical action.
        self._supports(builder, patch)
        circuit = stim.Circuit()
        circuit.append(basis, sorted(patch.data_indices))
        builder.apply_unitary_block(unitary_block=circuit, noiseless=noiseless)

    def transversal_hadamard(self, builder, patch, noiseless: bool = False):
        """Logical H via physical H on every data qubit."""
        self._supports(builder, patch)
        circuit = stim.Circuit()
        circuit.append("H", sorted(patch.data_indices))
        builder.apply_unitary_block(unitary_block=circuit, noiseless=noiseless)

    def _s_pattern(self, builder, patch):
        checks, logical = self._supports(builder, patch)
        data = sorted(patch.data_indices)
        # Preserve the original uniform implementation when all checks are
        # doubly even (e.g. d=3). Odd logical weight fixes S versus S_DAG.
        if all(len(s) % 4 == 0 for s in checks):
            gate = "S" if len(logical) % 4 == 1 else "S_DAG"
            return {gate: data}

        # r_q=1 chooses S_DAG, r_q=0 chooses S. For each check c,
        # sum_q(1-2*r_q) over c must be 0 mod 4; on logical X it must be
        # 1 mod 4, so X_L -> i X_L Z_L = Y_L, not -Y_L.
        column = {q: i for i, q in enumerate(data)}
        supports = [*checks, logical]
        augmented = np.zeros((len(supports), len(data) + 1), dtype=np.uint8)
        for row, support in enumerate(supports):
            augmented[row, [column[q] for q in support]] = 1
            augmented[row, -1] = (len(support) // 2) % 2
        reduced, _, _, pivots = row_echelon(augmented, reduced=True)
        if len(data) in pivots:
            raise ValueError("Color-code checks/logicals admit no consistent transversal S pattern.")
        dagger = np.zeros(len(data), dtype=np.uint8)
        # Deterministic solution: all free variables zero.
        for row, pivot in enumerate(pivots):
            dagger[pivot] = reduced[row, -1]
        return {
            "S": [q for i, q in enumerate(data) if not dagger[i]],
            "S_DAG": [q for i, q in enumerate(data) if dagger[i]],
        }

    def transversal_s(self, builder, patch, noiseless: bool = False):
        """Logical S, using a validated physical S/S_DAG pattern."""
        self._apply_s(builder, patch, inverse=False, noiseless=noiseless)

    def transversal_s_dag(self, builder, patch, noiseless: bool = False):
        """Logical S_DAG: invert every gate in the logical-S pattern."""
        self._apply_s(builder, patch, inverse=True, noiseless=noiseless)

    def _apply_s(self, builder, patch, *, inverse, noiseless):
        circuit = stim.Circuit()
        for gate, data in self._s_pattern(builder, patch).items():
            if data:
                if inverse:
                    gate = "S_DAG" if gate == "S" else "S"
                circuit.append(gate, data)
        builder.apply_unitary_block(unitary_block=circuit, noiseless=noiseless)

    def rzz_injection(self, builder, patch, rounds: int = 2, flag: bool = True,
                      post_select_coords=None, noiseless_init: bool = False,
                      method: str = "rzz"):
        """Inject R_Z(theta)|+> (stand-in: the logical Y state) by a corner-face seed, an optional flag check and growth.

        ``method`` selects the seed: ``"rzz"`` (Bell pairs and one R_ZZ) or ``"unitary"`` (a single-qubit
        R_Z(theta)|+> on the far corner qubit and a CX encoder); both prepare the same state.

        Initializes the patch, applies the seed, checks the flag and runs ``rounds`` Bell-multiplexed
        extraction rounds. ``post_select_coords`` are detector coordinates to post-select; None tags
        every syndrome and flag coordinate, an empty set none. These extra tags apply only
        to the flag and growth rounds of this operation.
        """
        patch_name = require_global_patch(builder, patch)
        plan = ColorCodeRZZInjectionPlan.from_patch(patch, flag=flag, method=method)
        system = builder.system
        if post_select_coords is None:
            syndromes = set(patch.syndrome_indices_x) | set(patch.syndrome_indices_z)
            syndromes.update(a for a, _ in plan.flags)
            post_select_coords = {tuple(system.qubit_coords[i]) + (0.0,) for i in syndromes}
        extraction = ColorCodeBellMultiplexingBlock(system, patch_name=patch_name)
        builder.initialize(init_dict=plan.init_bases, n=system.num_qubits, noiseless=noiseless_init)
        builder.apply_unitary_block(plan.seed_circuit())
        previous = builder.tracker.post_select_detector_coords
        builder.tracker.post_select_detector_coords = previous.union(post_select_coords)
        try:
            if plan.flags:
                builder.apply_syndrome_extraction(plan.flag_circuit(), rounds=1)
            builder.apply_syndrome_extraction(extraction.circuit, rounds=rounds)
        finally:
            builder.tracker.post_select_detector_coords = previous
        return plan

    def logical_y_readout(self, builder, patch):
        """Noiseless transversal S_DAG then X readout of every data qubit: a deterministic readout of the logical Y."""
        self.transversal_s_dag(builder, patch, noiseless=True)
        builder.apply_data_readout({q: "X" for q in sorted(patch.data_indices)})


__all__ = ["ColorCodeLogicalOpSet"]
