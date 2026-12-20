"""Compare deterministic record spaces on the same ideal physical schedule."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import stim

from ._alignment import alignment_error
from ._completeness import _Basis, _MAX_COLUMNS, _mask
from ._records import RecordIndex


@dataclass(frozen=True)
class SpaceWitness:
    """An original row from one side that extends the opposite span."""

    kind: Literal["detector", "observable"]
    index: int
    measurements: tuple[int, ...]


@dataclass(frozen=True)
class SpaceComparison:
    """Bidirectional inclusion with independent witnesses in each direction.

    joint_rank is the rank of the sum of the two spaces. Witness sets give
    basis extensions, so they need not list every nonmember.
    """

    left_rank: int
    right_rank: int
    joint_rank: int
    left_only: tuple[SpaceWitness, ...]
    right_only: tuple[SpaceWitness, ...]

    @property
    def equivalent(self) -> bool:
        return not self.left_only and not self.right_only


@dataclass(frozen=True)
class EquivalenceReport:
    """Compare D, raw O and the joint space D + O on both sides.

    Overall equivalence requires equal D and equal D + O. When D agrees,
    logical compares observable classes modulo D. Changed IDs include both
    added or removed IDs and shared IDs whose logical class has changed.
    """

    equivalent: bool | None
    detail: str | None = None
    detectors: SpaceComparison | None = None
    observables: SpaceComparison | None = None
    joint: SpaceComparison | None = None
    logical: SpaceComparison | None = None
    changed_observable_ids: tuple[int, ...] | None = None


def _rows(index):
    det = tuple(SpaceWitness("detector", i, row) for i, row in enumerate(index.detector_records))
    obs = tuple(SpaceWitness("observable", i, row) for i, row in sorted(index.observable_records.items()))
    return det, obs


def _extend(basis, rows):
    extended = basis.copy()
    extra = tuple(row for row in rows if extended.insert(_mask(row.measurements))[0])
    return extended, extra


def _compare(left, right, base):
    # Starting with a common base also handles the quotient by that base.
    a, _ = _extend(base, left)
    b, _ = _extend(base, right)
    _, left_only = _extend(b, left)
    combined, right_only = _extend(a, right)
    return SpaceComparison(
        len(a) - len(base), len(b) - len(base), len(combined) - len(base), left_only, right_only,
    )


def compare_spaces(
    left: stim.Circuit, left_index: RecordIndex, right: stim.Circuit, right_index: RecordIndex,
) -> EquivalenceReport:
    for circuit, index in ((left, left_index), (right, right_index)):
        if max(index.num_measurements + 2 * circuit.num_qubits,
               len(index.detector_records) + len(index.observable_records)) > _MAX_COLUMNS:
            raise ValueError("Space comparison exceeds the column limit")
    mismatch = alignment_error(left, right)
    if mismatch:
        return EquivalenceReport(None, detail=mismatch)
    for circuit in (left, right):
        circuit.without_noise().detector_error_model(allow_gauge_detectors=False)

    ld, lo = _rows(left_index)
    rd, ro = _rows(right_index)
    empty = _Basis()
    detectors = _compare(ld, rd, empty)
    observables = _compare(lo, ro, empty)
    joint = _compare(ld + lo, rd + ro, empty)

    logical = changed = None
    if detectors.equivalent:
        common, _ = _extend(empty, ld)
        logical = _compare(lo, ro, common)
        a, b = left_index.observable_records, right_index.observable_records
        changed = tuple(
            i for i in sorted(a.keys() | b.keys())
            if i not in a or i not in b or common.reduce(_mask(a[i]) ^ _mask(b[i]))[0]
        )

    return EquivalenceReport(
        detectors.equivalent and joint.equivalent,
        detectors=detectors, observables=observables, joint=joint,
        logical=logical, changed_observable_ids=changed,
    )
