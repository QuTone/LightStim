"""Alignment of ideal Stim operations for comparisons by absolute record ID."""

from itertools import zip_longest
from reprlib import repr as short_repr

import stim

from lightstim.ir._physical_unitary import is_placeholder


def _schedule(circuit: stim.Circuit) -> stim.Circuit:
    """Preserve bases, inversions, feedback, qubit IDs and moment boundaries."""
    result = stim.Circuit()
    for op in circuit.without_noise().flattened():
        if op.name not in ("DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS"):
            # Drop ordinary tags so split gate batches can fuse. A marked
            # physical rotation and a literal Clifford gate must stay distinct.
            tag = op.tag.upper() if op.tag and is_placeholder(op) else ""
            result.append(op.name, op.targets_copy(), op.gate_args_copy(), tag=tag)
    return result


def alignment_error(circuit: stim.Circuit, reference: stim.Circuit) -> str | None:
    # without_noise replaces heralds with padding, erasing their origin.
    for source in (circuit, reference):
        if any(op.name.startswith("HERALDED_") for op in source.flattened()):
            return "Cannot align heralded noise records with ideal measurements"
    cursor = 0
    for i, (left, right) in enumerate(zip_longest(_schedule(circuit), _schedule(reference))):
        if left != right:
            return (f"First mismatch at physical instruction {i} after {cursor} measurements: "
                    f"{short_repr(str(left))} versus {short_repr(str(right))}")
        cursor += left.num_measurements
    return None
