"""Arbitrary-angle R_Z(theta) injection on the superdense color code (Face-STAR, flagged).

Two Bell pairs on the corner face are rotated by one R_ZZ(theta) and the patch is grown by
syndrome extraction. The circuit is Clifford: R_ZZ is the ``SQRT_ZZ`` stand-in (theta = pi/2,
the logical Y state) tagged ``RZZ_STANDIN``. :func:`to_clifft_text` swaps in the exact gate.

Seed (the same corner for every distance, in coordinates relative to the corner data qubit r):
    r = (0, 0)   p = (1, 1)   c = (2, 1)   q = (3, 0)
    |+>_c |+>_q |0>_p |0>_r, CX(c, p), CX(q, r), R_ZZ(theta) on (c, q).
The logical X is X_c X_p times X on the bottom edge (minus r, q), and the logical Z is Z_c Z_q
times Z on the left edge (minus r, p); both have weight d. The bottom-edge qubits start in |+>,
the left-edge qubits in |0>, every other data qubit in |+> if it is nearer the bottom edge than
the left edge and in |0> otherwise. The first growth round projects onto the code; its random
stabilizer outcomes are Pauli frames that the tracker follows.

The flags are one extra ancilla per |+> qubit of the logical X (the bottom edge minus r and q),
each below its qubit. Before the growth rounds every flag checks X on its qubit once, so a Z
fault from reset is detected; for d = 3 the single flag guards the only first-order undetectable
logical fault of the reset stage.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import stim

from lightstim.ir._physical_unitary import is_placeholder
from lightstim.qec_code.color_code.code_patch import ColorCode

RZZ_STANDIN_TAG = "RZZ_STANDIN"
RZ_STANDIN_TAG = "RZ_STANDIN"
INJECTION_METHODS = ("rzz", "unitary")


class ColorCodeWithFlag(ColorCode):
    """Superdense color code plus one flag ancilla below each |+> qubit of the logical X.

    The flags have role ``syndrome`` only (not X or Z), so no extraction block measures them.
    """

    def _process_params(self):
        super()._process_params()
        if self.layout != "superdense" or self.mirrored:
            raise ValueError("ColorCodeWithFlag requires layout='superdense' and mirrored=False.")

    def build(self):
        super().build()
        corner = min(self.data_indices, key=lambda i: tuple(self.qubit_coords[i]))
        x0, y0 = self.qubit_coords[corner]
        for i in sorted(self.data_indices):
            x, y = self.qubit_coords[i]
            if y == y0 and x - x0 not in (0, 3):  # the bottom edge minus the corner and the seed qubit q
                self.add_qubit(x, y0 - 1, role="syndrome")


@dataclass(frozen=True)
class ColorCodeRZZInjectionPlan:
    """Global qubit roles and initial bases of the injection on a registered color-code patch."""

    corner: int
    partner: int
    centre: int
    far: int
    x_support: Tuple[int, ...]
    z_support: Tuple[int, ...]
    init_bases: Dict[int, str]
    flags: Tuple[Tuple[int, int], ...] = ()  # (flag ancilla, |+> data qubit it checks), along the logical X
    method: str = "rzz"

    @classmethod
    def from_patch(cls, patch, flag: bool = True, method: str = "rzz") -> "ColorCodeRZZInjectionPlan":
        if method not in INJECTION_METHODS:
            raise ValueError(f"Unknown injection method {method!r}; expected one of {INJECTION_METHODS}.")
        if not isinstance(patch, ColorCode) or patch.layout != "superdense" or patch.mirrored:
            raise ValueError("RZZ injection requires a superdense ColorCode patch with mirrored=False.")
        coords = patch.qubit_coords
        data = sorted(patch.data_indices)
        corner = min(data, key=lambda i: tuple(coords[i]))
        ox, oy = coords[corner]
        rel = {i: (round(coords[i][0] - ox, 6), round(coords[i][1] - oy, 6)) for i in data}
        at = {v: i for i, v in rel.items()}
        try:
            partner, centre, far = at[(1, 1)], at[(2, 1)], at[(3, 0)]
        except KeyError as error:
            raise ValueError(f"Corner face not found at {error}.") from None

        bottom = {i for i in data if rel[i][1] == 0}
        left = {i for i in data if 2 * rel[i][1] - 3 * rel[i][0] in (0, -1)}
        x_bulk = sorted(bottom - {corner, far})
        z_bulk = sorted(left - {corner, partner})
        x_support = tuple(sorted([centre, partner, *x_bulk]))
        z_support = tuple(sorted([centre, far, *z_bulk]))
        cls._check_logicals(patch, set(x_support), set(z_support))

        bases = {centre: "X", far: "X", partner: "Z", corner: "Z"}
        bases.update({i: "X" for i in x_bulk})
        bases.update({i: "Z" for i in z_bulk})
        for i in data:
            if i not in bases:
                x, y = rel[i]
                bases[i] = "X" if y < (3 * x - 2 * y) / 3 else "Z"

        flags = ()
        if flag:
            extra = patch.syndrome_indices - patch.syndrome_indices_x - patch.syndrome_indices_z
            pairs = sorted((a, at.get((round(coords[a][0] - ox, 6), round(coords[a][1] - oy + 1, 6)))) for a in extra)
            if len(pairs) != len(x_bulk) or {t for _, t in pairs} != set(x_bulk):
                raise ValueError("flag=True requires a ColorCodeWithFlag patch.")
            flags = tuple(sorted(pairs, key=lambda pair: rel[pair[1]][0]))
        return cls(corner, partner, centre, far, x_support, z_support, bases, flags, method)

    @staticmethod
    def _check_logicals(patch, x_support, z_support):
        for stabilizer in patch.stabilizers:
            support = set(stabilizer["pauli"])
            if len(support & x_support) % 2 or len(support & z_support) % 2:
                raise ValueError("Derived logical representative anticommutes with a check.")
        if len(x_support & z_support) % 2 == 0:
            raise ValueError("Derived logical X and Z representatives commute.")

    def seed_circuit(self) -> stim.Circuit:
        """The seed on the corner face, for the plan's injection method.

        ``rzz``: Bell pairs (centre, partner), (far, corner), then the tagged R_ZZ stand-in on
        (centre, far).

        ``unitary``: the single-qubit state R_Z(theta)|+> on the far qubit (tagged S stand-in on
        its |+>), then the Clifford encoder CX(centre, far), CX(far, corner), CX(centre, partner).
        R_ZZ(theta) on |+>|+> equals CX(c, q) R_Z,q(theta) CX(c, q), so both methods prepare the
        same state; they differ in where the non-Clifford operation sits and what noise it sees.
        """
        # Stim fuses consecutive CX instructions. Separate dependent layers so
        # gate noise propagates through the remaining encoder gates.
        circuit = stim.Circuit()
        if self.method == "unitary":
            circuit.append("S", [self.far], tag=RZ_STANDIN_TAG)
            circuit.append("TICK")
            circuit.append("CX", [self.centre, self.far])
            circuit.append("TICK")
            circuit.append("CX", [self.far, self.corner, self.centre, self.partner])
            return circuit
        circuit.append("CX", [self.centre, self.partner, self.far, self.corner])
        circuit.append("TICK")
        circuit.append("SQRT_ZZ", [self.centre, self.far], tag=RZZ_STANDIN_TAG)
        return circuit

    def flag_circuit(self) -> stim.Circuit:
        """One check of X on every flagged qubit, in parallel: RX, CX(flag, target), MX."""
        if not self.flags:
            raise ValueError("This plan has no flags.")
        ancillas = [a for a, _ in self.flags]
        circuit = stim.Circuit()
        circuit.append("RX", ancillas)
        circuit.append("TICK", tag="SE_start")
        circuit.append("CX", [q for pair in self.flags for q in pair])
        circuit.append("TICK")
        circuit.append("MX", ancillas)
        return circuit


def to_clifft_text(circuit: stim.Circuit, theta: float) -> str:
    """Clifft program text with every ``RZZ_STANDIN`` replaced by R_ZZ(theta) and every
    ``RZ_STANDIN`` by R_Z(theta) (theta in radians).

    Annotations (coordinates, detectors, observables) are dropped.
    """
    lines = []
    for instruction in circuit.flattened():
        if instruction.name in ("QUBIT_COORDS", "SHIFT_COORDS", "DETECTOR", "OBSERVABLE_INCLUDE"):
            continue
        if instruction.name == "SQRT_ZZ" and instruction.tag == RZZ_STANDIN_TAG:
            targets = " ".join(str(t.value) for t in instruction.targets_copy())
            lines.append(f"RZZ({theta / 3.141592653589793:.16g}) {targets}")
        elif instruction.name == "S" and instruction.tag == RZ_STANDIN_TAG:
            targets = " ".join(str(t.value) for t in instruction.targets_copy())
            lines.append(f"R_Z({theta / 3.141592653589793:.16g}) {targets}")
        elif is_placeholder(instruction):
            raise ValueError(
                f"Unresolved physical gate placeholder {instruction.name}[{instruction.tag}]. "
                "Use the originating builder or protocol to export the physical circuit."
            )
        else:
            lines.append(str(stim.CircuitInstruction(
                instruction.name, instruction.targets_copy(), instruction.gate_args_copy())))
    return "\n".join(lines)


__all__ = ["ColorCodeWithFlag", "ColorCodeRZZInjectionPlan", "RZZ_STANDIN_TAG", "RZ_STANDIN_TAG", "INJECTION_METHODS", "to_clifft_text"]
