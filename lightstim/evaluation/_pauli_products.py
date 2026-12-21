"""Pauli expansions of pure-state projectors in logical output order.

Keys are unsigned, full-width Pauli words. Coefficients carry the signs
and normalization, including the identity term. No circuit data is needed.
"""

from itertools import product
from math import sqrt

import stim


# Each target contributes (I + r_x X + r_y Y + r_z Z) / 2.
_T = sqrt(0.5)
_BLOCH = {
    **{"+" + axis: ((axis, 1),) for axis in "XYZ"},
    **{"-" + axis: ((axis, -1),) for axis in "XYZ"},
    "T": (("X", _T), ("Y", _T)),
    "T_DAG": (("X", _T), ("Y", -_T)),
}


def validate_product(states: tuple[str, ...]) -> None:
    for state in states:
        if state not in _BLOCH:
            raise ValueError(f"Unknown state {state!r}. Expected a signed Pauli axis, T or T_DAG")


def validate_stabilizers(generators: tuple[str, ...]) -> None:
    """Require a full set of independent commuting signed generators."""
    for word in generators:
        if len(word) != len(generators) + 1 or word[0] not in "+-" or set(word[1:]) - set("IXYZ"):
            raise ValueError("Each stabilizer needs a sign and one I/X/Y/Z per output")
    stim.Tableau.from_stabilizers([stim.PauliString(word) for word in generators])


def product_projector(
    states: tuple[str, ...], positions: tuple[int, ...], *, max_terms: int
) -> dict[str, float]:
    """Expand a subset projector, with identity on the other outputs."""
    axes = []
    size = 1
    for i in positions:
        choices = (("I", 1), *_BLOCH[states[i]])
        size *= len(choices)
        if size > max_terms:
            raise ValueError("Product projector expansion exceeds max_work")
        axes.append(choices)
    scale = 2.0 ** -len(positions)
    result = {}
    word = ["I"] * len(states)
    for factors in product(*axes):
        coefficient = scale
        for i, (axis, value) in zip(positions, factors):
            word[i] = axis
            coefficient *= value
        result["".join(word)] = coefficient
    return result


def stabilizer_projector(generators: tuple[str, ...], *, max_terms: int) -> dict[str, float]:
    """Average over the signed stabilizer group, including product phases."""
    size = 1 << len(generators)
    if size > max_terms:
        raise ValueError("Stabilizer projector expansion exceeds max_work")
    group = [stim.PauliString(len(generators))]
    for word in generators:
        generator = stim.PauliString(word)
        group += [p * generator for p in group]
    return {str(p)[1:].replace("_", "I"): p.sign.real / size for p in group}
