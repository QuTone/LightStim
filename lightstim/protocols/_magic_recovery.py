"""Ideal terminal CSS recovery for the small, single-block magic-state examples."""

from itertools import combinations

import stim

from lightstim.evaluation import DeliveryContext
from lightstim.evaluation._intent_verification import _validate_encoding


def _corrections(data, checks):
    """Pack the first lightest correction per syndrome, first bit most significant."""
    columns = [
        sum((q in support) << (len(checks) - i - 1) for i, support in enumerate(checks))
        for q in data
    ]
    table = [None] * (1 << len(checks))
    remaining = len(table)
    for weight in range(len(data) + 1):
        for positions in combinations(range(len(data)), weight):
            syndrome = correction = 0
            for i in positions:
                syndrome ^= columns[i]
                correction |= 1 << (len(data) - i - 1)
            if table[syndrome] is None:
                table[syndrome] = correction
                remaining -= 1
                if not remaining:
                    return table
    raise ValueError("Expected independent CSS checks")


def css_recovery(context: DeliveryContext) -> str:
    """Correct using only the last len(checks) ideal measurements in check order.

    Decode X and Z separately by minimum Hamming weight. Resolve equal weights
    by the lexicographically first tuple of positions in context.data_qubits.
    This rule also fixes ties for higher-weight PQRM syndromes. No circuit
    history or error prior enters the decision.
    """
    data = context.data_qubits
    n = len(data)
    if n not in (7, 15) or len(context.checks) != n - 1 or len(context.logical_xz) != 1:
        raise ValueError("Expected one seven- or fifteen-qubit block and n-1 checks")
    _validate_encoding(context)
    sectors = {"X": [], "Z": []}
    for i, row in enumerate(context.checks):
        p = stim.PauliString(row.pauli)
        support = p.pauli_indices()
        axes = {p[q] for q in support}
        if row.records != () or p.sign != 1 or axes not in ({1}, {3}):
            raise ValueError("Expected fixed, positive pure X or Z checks")
        # A Z check diagnoses X errors and an X check diagnoses Z errors.
        sectors["X" if p[support[0]] == 3 else "Z"].append((i, support))

    lines = []
    cursor = len(context.checks)
    for axis, sector in sectors.items():
        if not 1 <= len(sector) <= 10:
            raise ValueError("Expected one to ten checks of each CSS type")
        # MCONTROL emits one physical control per data site. FeedbackTable
        # reserves its targets for predictions of logical flips.
        name = f"terminal_{axis}"
        table = _corrections(data, [support for _, support in sector])
        inputs = " ".join(f"rec[{i - cursor}]" for i, _ in sector)
        lines.append(f"CONTROL_TABLE[{name}](" + ",".join(map(str, table)) + ")")
        lines.append(f"MCONTROL[{name}]({n}) {inputs}")
        cursor += n
        for i, q in enumerate(data):
            lines.append(f"C{axis} rec[{i - n}] {q}")
    return "\n".join(lines) + "\n"
