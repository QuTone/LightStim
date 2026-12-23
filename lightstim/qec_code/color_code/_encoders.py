"""Layered Clifford circuits for triangular color codes.

CC7 and CC17 follow the CZ gates and local rotations of Sales Rodriguez et al.
(arXiv:2412.15165, Figs. 2a and 4a), adapted from QuEra's Tsim encoders.
Keep the final Pauli corrections and separate sequential operations on a wire.
The CC7 CNOT circuit reverses the row operations in the same paper's Methods.
CC17, CC19, CC31 and CC37 use depth-optimized MQT CNOT encoders of Peham et al.
(arXiv:2605.15266, Table I). Disjoint CNOTs are scheduled at their earliest
layer consistent with the gate order on each wire.

Wire numbers below are source indices. See third_party/color_encoders/LICENSE
for upstream revisions, modifications and license terms.
"""

from typing import NamedTuple

from .code_patch import ColorCode


class _Encoder(NamedTuple):
    input_wire: int
    plus: tuple[int, ...]  # All other non-input wires start in |0>.
    layers: tuple[tuple[tuple[str, tuple[int, ...]], ...], ...]


_CC7_CZ = _Encoder(
    input_wire=6,
    plus=(),
    layers=(
        (("SQRT_Y_DAG", (0, 1, 2, 3, 4, 5)),),
        (("CZ", (1, 2, 3, 4, 5, 6)),),
        (("SQRT_Y", (6,)),),
        (("CZ", (0, 3, 2, 5, 4, 6)),),
        (("SQRT_Y", (2, 3, 4, 5, 6)),),
        (("CZ", (0, 1, 2, 3, 4, 5)),),
        (("SQRT_Y", (1, 2, 4)),),
        (("X", (3,)), ("Z", (5, 1))),
    ),
)

_CC17_CZ = _Encoder(
    input_wire=7,
    plus=(),
    layers=(
        (("SQRT_Y", (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16)),),
        (("CZ", (1, 3, 7, 10, 12, 14, 13, 16)),),
        (("SQRT_Y_DAG", (7, 16)),),
        (("CZ", (4, 7, 8, 10, 11, 14, 15, 16)),),
        (("SQRT_Y_DAG", (4, 10, 14, 16)),),
        (("CZ", (2, 4, 6, 8, 7, 9, 10, 13, 14, 16)),),
        (("SQRT_Y", (3, 6, 9, 10, 12, 13)),),
        (("CZ", (0, 2, 3, 6, 5, 8, 10, 12, 11, 13)),),
        (("SQRT_Y", (1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 14)),),
        (("CZ", (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15)),),
        (("SQRT_Y_DAG", (0, 2, 5, 6, 8, 10, 12)),),
        (("X", (14, 7, 5, 2, 1, 4)),),
        (("Z", (11, 6, 4, 2)),),
    ),
)

_CC7_CX = _Encoder(
    input_wire=6,
    plus=(0, 2, 4),
    layers=(
        (("CX", (6, 5, 4, 3, 2, 1)),),
        (("CX", (4, 6, 2, 5, 0, 3)),),
        (("CX", (5, 4, 3, 2, 0, 1)),),
    ),
)

_CC17_CX = _Encoder(
    input_wire=0,
    plus=(1, 2, 3, 4, 5, 7, 9, 15),
    layers=(
        (("CX", (1, 13, 0, 6, 4, 8, 5, 12, 2, 14)),),
        (("CX", (15, 13, 6, 1, 3, 0, 8, 10, 14, 16)),),
        (("CX", (9, 15, 7, 3, 4, 6, 13, 10)),),
        (("CX", (9, 11, 8, 7, 4, 5, 2, 6, 3, 14)),),
        (("CX", (12, 9, 15, 8, 7, 16, 5, 11, 1, 4, 0, 2)),),
    ),
)

_CC19 = _Encoder(
    input_wire=4,
    plus=(0, 1, 2, 3, 10, 11, 14, 16, 17),
    layers=(
        (("CX", (4, 5, 3, 13, 2, 9, 11, 12, 0, 6, 10, 18, 1, 15)),),
        (("CX", (4, 7, 3, 9, 2, 5, 17, 12)),),
        (("CX", (16, 2, 13, 4, 11, 7, 0, 3, 17, 18)),),
        (("CX", (14, 0, 11, 3, 10, 13, 1, 7, 6, 16, 4, 8)),),
        (("CX", (14, 15, 16, 4, 13, 11, 12, 10, 2, 8, 0, 1, 7, 6)),),
    ),
)

_CC31 = _Encoder(
    input_wire=12,
    plus=(0, 1, 2, 4, 5, 6, 8, 9, 10, 11, 16, 17, 19, 20, 23),
    layers=(
        (("CX", (16, 29, 12, 13, 10, 27, 9, 30, 5, 22, 0, 3, 19, 28, 6, 7, 2, 25)),),
        (("CX", (29, 13, 23, 12, 16, 10, 4, 27, 9, 15, 3, 24, 17, 19)),),
        (("CX", (30, 16, 22, 29, 11, 10, 8, 23, 5, 12, 1, 4, 13, 0, 24, 26, 20, 9, 3, 21, 19, 25)),),
        (("CX", (28, 22, 15, 1, 10, 13, 8, 18, 2, 5, 29, 6, 16, 14, 0, 7, 11, 3, 27, 21, 23, 30, 4, 26)),),
        (("CX", (20, 18, 17, 2, 9, 8, 7, 14, 5, 28, 1, 24, 12, 15, 0, 10, 6, 16)),),
    ),
)

_CC37_CX = _Encoder(
    input_wire=10,
    plus=(0, 1, 34, 3, 4, 6, 7, 9, 11, 12, 15, 17, 20, 22, 23, 24, 25, 27),
    layers=(
        (("CX", (
            24, 33, 20, 31, 10, 14, 7, 26, 25, 35, 4, 16, 0, 32,
            12, 29, 11, 30, 1, 13, 22, 36, 17, 21, 15, 19, 9, 28,
        )),),
        (("CX", (33, 31, 26, 24, 10, 20, 7, 14, 3, 35, 32, 29, 27, 30, 28, 19)),),
        (("CX", (23, 7, 6, 33, 4, 10, 0, 26, 3, 5, 14, 11, 36, 29)),),
        (("CX", (34, 4, 23, 25, 12, 6, 1, 7, 0, 18, 26, 16, 5, 9, 17, 10, 14, 8, 35, 36)),),
        (("CX", (
            32, 23, 22, 26, 21, 18, 16, 24, 15, 12, 13, 34,
            7, 11, 1, 2, 0, 3, 20, 17, 4, 14,
        )),),
        (("CX", (
            33, 32, 27, 1, 29, 3, 25, 22, 9, 15, 31, 21, 34, 8,
            12, 5, 26, 23, 6, 0, 24, 18, 11, 13, 30, 2,
        )),),
    ),
)

# Source wire -> position in the local data ordering. The two 6.6.6 layouts
# share the same data ordering. The two families order the Steane code differently.
_STEANE_666 = (0, 1, 2, 4, 5, 3, 6)
_STEANE_488 = (0, 1, 3, 5, 4, 2, 6)
_ENCODERS = {
    ("666", 3, "cnot"): (_CC7_CX, _STEANE_666),
    ("666", 3, "cz"): (_CC7_CZ, _STEANE_666),
    ("666", 5, "cnot"): (_CC19, (0, 1, 7, 8, 14, 18, 5, 3, 11, 17, 6, 9, 12, 13, 4, 2, 16, 15, 10)),
    ("666", 7, "cnot"): (
        _CC37_CX,
        (27, 0, 5, 17, 20, 24, 31, 8, 11, 14, 25, 1, 18, 2, 15, 28, 21, 32, 29,
         23, 35, 34, 6, 12, 26, 9, 16, 4, 19, 22, 3, 36, 30, 33, 7, 13, 10),
    ),
    ("488", 3, "cnot"): (_CC7_CX, _STEANE_488),
    ("488", 3, "cz"): (_CC7_CZ, _STEANE_488),
    ("488", 5, "cnot"): (_CC17_CX, (0, 7, 1, 2, 8, 9, 6, 4, 10, 12, 13, 14, 16, 15, 3, 11, 5)),
    ("488", 5, "cz"): (_CC17_CZ, (11, 8, 10, 7, 15, 13, 12, 14, 9, 16, 5, 4, 3, 6, 2, 0, 1)),
    ("488", 7, "cnot"): (
        _CC31,
        (8, 0, 22, 1, 2, 25, 11, 15, 13, 17, 6, 3, 20, 7, 16, 23, 12, 26, 14, 27, 18, 10, 29, 21, 5, 30, 4, 9, 28, 19, 24),
    ),
}


def encoder_for(patch: ColorCode, method: str | None) -> tuple[_Encoder, tuple[int, ...]]:
    """Resolve source indices to data qubits in the caller's patch view."""
    if not isinstance(patch, ColorCode) or patch.num_logicals != 1:
        raise ValueError("Encoding requires a one-logical-qubit ColorCode patch.")
    family, d = patch.lattice_family, patch.distance
    if method is None:
        method = "cz" if (family, d, "cz") in _ENCODERS else "cnot"
    if method not in ("cnot", "cz"):
        raise ValueError("method must be 'cnot', 'cz' or None.")
    plan = _ENCODERS.get((family, d, method))
    if plan is None or patch.layout not in ("superdense", "triangular"):
        raise ValueError(
            f"No {method} encoder for family {family}, layout {patch.layout}, d={d}."
        )
    encoder, order = plan
    # Reusing a dormant site can assign a low global ID to any local wire.
    # Keep the geometry's original order even in a non-contiguous register.
    mapping = getattr(patch, "_local_to_global_map", None)
    if mapping is None:
        data = sorted(patch.data_indices)
    else:
        data = [mapping[i] for i in sorted(mapping) if mapping[i] in patch.data_indices]
    if len(data) != len(order) or set(data) != patch.data_indices:
        raise ValueError("Patch data do not match the encoder.")
    return encoder, tuple(data[q] for q in order)
