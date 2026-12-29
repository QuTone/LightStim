"""Physical inputs and sampled results for an independently declared LogicalIntent."""

from dataclasses import dataclass, field
from itertools import chain
from operator import index
from typing import Literal

import stim

from ._delivery_prefix import delivery_prefix, resolve_delivery_tick
from ._intent import _Address, _addresses, _index


def _indices(values):
    ids = tuple(values)
    if not all(_index(i) for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Expected distinct nonnegative indices")
    return ids


@dataclass(frozen=True)
class FramedPauli:
    """A signed physical Pauli with a residual sign flip given by a record XOR.

    Records are zero-based absolute measurement indices. Use () for no
    remaining correction, including feedback already executed, and None
    for an unknown rule.
    """

    pauli: str
    records: tuple[int, ...] | None

    def __post_init__(self):
        if not isinstance(self.pauli, str) or stim.PauliString(self.pauli).sign.imag:
            raise ValueError("Expected a Hermitian Pauli string")
        if self.records is not None:
            object.__setattr__(self, "records", _indices(self.records))


_XZ = tuple[FramedPauli, FramedPauli]
_Condition = tuple[tuple[int, ...], int]


@dataclass(frozen=True, init=False)
class DeliveryContext:
    """Snapshot of one protocol handoff, independent of the requested state.

    The prefix ends at delivery, before destructive readout. Stim verification
    removes noise. A string holds literal Clifft program text, never a path.
    Qubits use global numbering.
    The supplied encoding defines how to interpret the output. This snapshot
    alone cannot establish whether the protocol built the intended code.
    Each check has expected value +1 after applying its sign and record rule.
    Supply one ordered (X, Z) pair per encoded qubit. Named intent outputs
    can select a subset. With no addresses, order is positional.
    Each postselection condition requires XOR(records) == bit. All conditions
    must hold. Use () for unconditional delivery and None for an unknown rule.
    """

    _prefix: stim.Circuit | str = field(repr=False)
    delivery_tick: int | str | None = field(default=None, init=False)
    _tick_alias: int | str | None = field(default=None, init=False, repr=False)
    data_qubits: tuple[int, ...]
    checks: tuple[FramedPauli, ...]
    logical_xz: tuple[_XZ, ...]
    outputs: tuple[_Address, ...] | None
    postselect: tuple[_Condition, ...] | None

    def __init__(
        self, prefix: stim.Circuit | str, *, data_qubits: tuple[int, ...],
        checks: tuple[FramedPauli, ...], logical_xz: tuple[_XZ, ...],
        postselect: tuple[_Condition, ...] | None, outputs: tuple[_Address, ...] | None = None,
    ):
        if not isinstance(prefix, (stim.Circuit, str)):
            raise TypeError("Expected a Stim circuit or Clifft program text")
        checks = tuple(checks)
        pairs = tuple((x, z) for x, z in logical_xz)
        if not all(isinstance(p, FramedPauli) for p in chain(checks, *pairs)):
            raise TypeError("Checks and logical X/Z representatives must be FramedPauli values")
        if postselect is not None:
            postselect = tuple((_indices(row), index(bit)) for row, bit in postselect)
            if any(bit not in (0, 1) for _, bit in postselect):
                raise ValueError("Expected a postselection bit of 0 or 1")
        object.__setattr__(self, "_prefix", prefix.copy() if isinstance(prefix, stim.Circuit) else prefix)
        object.__setattr__(self, "data_qubits", _indices(data_qubits))
        object.__setattr__(self, "checks", checks)
        object.__setattr__(self, "logical_xz", pairs)
        object.__setattr__(self, "outputs", _addresses(outputs, len(pairs)))
        object.__setattr__(self, "postselect", postselect)

    @classmethod
    def from_stim(cls, circuit: stim.Circuit, *, delivery_tick: int | str, **encoding):
        """Take the prefix before an expanded TICK index or unique TICK tag."""
        prefix, tag = delivery_prefix(circuit, delivery_tick)
        context = cls(prefix, **encoding)
        object.__setattr__(context, "delivery_tick", delivery_tick)
        if isinstance(delivery_tick, str):
            object.__setattr__(context, "_tick_alias", prefix.num_ticks)
        elif tag:
            # A numeric cut remains valid even if the tag occurs more than once.
            try:
                resolve_delivery_tick(circuit, tag)
            except ValueError:
                return context
            object.__setattr__(context, "_tick_alias", tag)
        return context

    @property
    def prefix(self) -> stim.Circuit | str:
        return self._prefix.copy() if isinstance(self._prefix, stim.Circuit) else self._prefix


@dataclass(frozen=True, kw_only=True)
class LogicalIntentReport:
    """Evidence from sampled trajectories. Count each mismatching accepted shot once.

    Detail describes the first failure or the reason verification was inconclusive
    or skipped. Shot numbers are zero-based, before postselection.
    """

    status: Literal["consistent", "mismatch", "inconclusive", "skipped"]
    shots: int
    accepted: int
    mismatches: int
    first_mismatch_shot: int | None = None
    detail: str | None = None

    def __post_init__(self):
        if not all(_index(n) for n in (self.shots, self.accepted, self.mismatches)):
            raise ValueError("Shot counts must be nonnegative integers")
        if not self.mismatches <= self.accepted <= self.shots:
            raise ValueError("Expected 0 <= mismatches <= accepted <= shots")
        if self.status == "consistent" and not self.accepted:
            raise ValueError("Consistency requires at least one accepted shot")
        if (self.status == "mismatch") != bool(self.mismatches):
            raise ValueError("Mismatch status must agree with the mismatch count")
        shot = self.first_mismatch_shot
        if shot is not None and (not self.mismatches or not _index(shot) or shot >= self.shots):
            raise ValueError("Invalid first mismatch shot")
