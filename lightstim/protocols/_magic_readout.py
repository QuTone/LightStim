"""Ideal terminal diagnostic for the single-block physical T examples."""

import stim

from lightstim.evaluation import DeliveryContext
from lightstim.evaluation._intent_verification import _validate_encoding


def magic_readout(
    context: DeliveryContext, *, target: str, ancilla: int, recover: bool = False,
) -> str:
    """Append this suffix after all physical noise and live decisions.

    The last len(context.checks) detectors test the delivered code space.
    OBS 0 measures failure of the requested magic-state projection after
    either conditioning on silent terminal checks or using these checks for
    recovery. Only the fixed, single-block X and Z representatives in these
    examples are used.
    """
    if target not in ("T", "T_DAG"):
        raise ValueError("Expected T or T_DAG as the diagnostic target")
    if type(recover) is not bool:
        raise TypeError("recover must be a bool")
    if type(ancilla) is not int or ancilla < 0 or ancilla in context.data_qubits:
        raise ValueError("Supply a nonnegative ancilla index outside the data block")
    if len(context.logical_xz) != 1:
        raise ValueError("Expected one live logical output")
    if any(row.records != () for row in (*context.checks, *context.logical_xz[0])):
        raise ValueError("The diagnostic requires known, record-independent signs")
    _validate_encoding(context)
    x, z = (stim.PauliString(row.pauli) for row in context.logical_xz[0])
    xs, zs = x.pauli_indices(), z.pauli_indices()
    if any(x[q] != 1 for q in xs) or any(z[q] != 3 for q in zs):
        raise ValueError("Expected pure X and Z logical representatives")

    lines = ["TICK"]
    for row in context.checks:
        # One ancilla measures a signed check without measuring logical data.
        check = stim.PauliString(row.pauli)
        lines.append(f"RX {ancilla}")
        for q in check.pauli_indices():
            lines.append(f"C{'IXYZ'[check[q]]} {ancilla} {q}")
        if check.sign == -1:
            lines.append(f"Z {ancilla}")
        lines.extend((f"MX {ancilla}", "DETECTOR rec[-1]"))

    if recover:
        from ._magic_recovery import css_recovery

        lines.extend(css_recovery(context).splitlines())

    # Accumulate the Z parity, invert the target phase, then uncompute.
    # A negative Z representative exchanges the two parity sectors.
    pivot = zs[-1]
    ladder = [f"CX {q} {pivot}" for q in zs[:-1]]
    inverse = "T_DAG" if (target == "T") == (z.sign == 1) else "T"
    lines.extend((*ladder, f"{inverse} {pivot}", *reversed(ladder)))
    if x.sign == -1:
        lines.append(f"Z {xs[0]}")
    lines.append("MX " + " ".join(map(str, xs)))
    lines.append("OBSERVABLE_INCLUDE(0) " + " ".join(f"rec[-{i}]" for i in range(1, len(xs) + 1)))
    return "\n".join(lines) + "\n"
