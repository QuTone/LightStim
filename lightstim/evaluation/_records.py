"""Direct measurement-record dependencies of hard postselection checks."""

from bisect import bisect_left
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral
from types import MappingProxyType
from typing import Literal

import stim

from lightstim._postselection_tags import POST_SELECT_TAG, detector_group
from lightstim.ir import LIVE_BOUNDARY_TAG

from ._delivery_prefix import resolve_tick_reference


@dataclass(frozen=True)
class RecordViolation:
    """A selected parity directly uses an unavailable absolute measurement."""

    kind: Literal["detector", "observable"]
    index: int
    measurement: int
    gate: str

    def __str__(self) -> str:
        prefix = "D" if self.kind == "detector" else "L"
        return f"{prefix}{self.index} uses measurement {self.measurement} from {self.gate}"


@dataclass(frozen=True)
class AcceptanceAudit:
    status: Literal["ok", "violation", "unknown"]
    violations: tuple[RecordViolation, ...]


@dataclass(frozen=True, slots=True)
class BoundaryInfo:
    """One TICK in execution order, before any records of the next layer.

    available_measurements counts records produced through this separator.
    Controller latency or a restricted readout may further limit visibility.
    """

    tag: str
    tick: int
    available_measurements: int

    @property
    def end_tick(self) -> int:
        """Cumulative completed layers, as used by stage_acceptance."""
        return self.tick + 1


@dataclass(frozen=True)
class RecordIndex:
    """Record dependencies and named TICKs in expanded execution order.

    Repeated parity terms cancel. Each occurrence of a named TICK is
    listed in boundaries, even if the name alone would be ambiguous.
    """

    num_measurements: int
    detector_records: tuple[tuple[int, ...], ...]
    observable_records: dict[int, tuple[int, ...]]
    tagged_detectors: tuple[int, ...]
    measurement_gates: tuple[str, ...]
    live_boundary: int | None
    tagged_observables: tuple[int, ...] = ()
    boundaries: tuple[BoundaryInfo, ...] = ()
    _tick_measurements: tuple[int, ...] = field(default=(), repr=False)
    _groups: tuple[tuple[str, tuple[int, ...]], ...] = field(default=(), repr=False)

    @property
    def detector_groups(self) -> Mapping[str, tuple[int, ...]]:
        """Map each DETECTOR[post-select:<name>] group name to its detector IDs."""
        return MappingProxyType(dict(self._groups))

    def resolve_boundary(self, tick: str | int) -> BoundaryInfo:
        """Resolve a unique tag or a zero-based TICK index, including untagged TICKs."""
        named = ((b.tag, b.tick, False) for b in self.boundaries)
        i = resolve_tick_reference(tick, len(self._tick_measurements), named, field="Boundary")
        pos = bisect_left(self.boundaries, i, key=lambda b: b.tick)
        if pos < len(self.boundaries) and self.boundaries[pos].tick == i:
            return self.boundaries[pos]
        return BoundaryInfo("", i, self._tick_measurements[i])

    def available_records(
        self,
        *,
        available_measurements: int | None = None,
        available_records: Sequence[int] | None = None,
        delivery_measurements: int | None = None,
    ) -> range | frozenset[int] | None:
        """Resolve the records visible to a decision, or None for an unknown boundary.

        An explicit set can describe partial readout within a layer. Its IDs
        must exist before both the live marker and delivery, when specified.
        For a prefix, the earlier of those two limits determines visibility.
        """
        if available_measurements is not None and available_records is not None:
            raise ValueError("Specify only one of available_measurements and available_records")
        n = available_measurements
        if n is not None and (not _integer(n) or not 0 <= n <= self.num_measurements):
            raise ValueError(f"available_measurements must be in [0, {self.num_measurements}] or None")
        if self.live_boundary is not None:
            if n is not None and n != self.live_boundary:
                raise ValueError(
                    f"available_measurements={n} conflicts with TICK[{LIVE_BOUNDARY_TAG}] "
                    f"after {self.live_boundary} measurements"
                )
            n = self.live_boundary
        if delivery_measurements is not None:
            if not _integer(delivery_measurements) or not 0 <= delivery_measurements <= self.num_measurements:
                raise ValueError(f"delivery_measurements must be in [0, {self.num_measurements}] or None")
            n = delivery_measurements if n is None else min(n, delivery_measurements)
        if available_records is not None:
            limit = self.num_measurements if n is None else n
            return frozenset(validate_indices("available_records", available_records, range(limit)))
        return range(n) if n is not None else None

    def audit(
        self,
        *,
        detector_indices: Sequence[int],
        observable_indices: Sequence[int],
        available_measurements: int | None = None,
        available_records: Sequence[int] | None = None,
        delivery_measurements: int | None = None,
    ) -> AcceptanceAudit:
        """Check raw parity inputs against the declared record availability."""
        return self._audit_for_records(
            detector_indices=detector_indices, observable_indices=observable_indices,
            available_records=self.available_records(
                available_measurements=available_measurements, available_records=available_records,
                delivery_measurements=delivery_measurements,
            ),
        )

    def _audit_for_records(
        self,
        *,
        detector_indices: Sequence[int],
        observable_indices: Sequence[int],
        available_records: Collection[int] | None,
    ) -> AcceptanceAudit:
        """Check selected parities against visibility resolved by available_records().

        Decoder decisions, feedback and physical timing require separate information.
        """
        detectors = validate_indices("detector_indices", detector_indices, range(len(self.detector_records)))
        observables = validate_indices("observable_indices", observable_indices, self.observable_records)
        if available_records is None:
            return AcceptanceAudit("unknown", ())
        violations = [
            RecordViolation("detector", i, m, self.measurement_gates[m])
            for i in detectors for m in self.detector_records[i] if m not in available_records
        ]
        violations.extend(
            RecordViolation("observable", i, m, self.measurement_gates[m])
            for i in observables for m in self.observable_records[i] if m not in available_records
        )
        return AcceptanceAudit("violation" if violations else "ok", tuple(violations))


def _integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool)


def validate_indices(
    name: str, values: Sequence[int], valid_ids: Collection[int]
) -> tuple[int, ...]:
    """Require distinct, declared IDs and preserve the caller's order."""
    result = []
    for value in values:
        if not _integer(value) or int(value) not in valid_ids:
            raise ValueError(f"{name} contains invalid index {value!r}")
        result.append(int(value))
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must contain unique indices")
    return tuple(result)


def _expanded_work(circuit: stim.Circuit, limit: int, include_arguments: bool) -> int:
    """Bound expansion before iterating a repeated body, including empty loops."""
    work = 0
    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            work += op.repeat_count * max(1, _expanded_work(op.body_copy(), limit, include_arguments))
        else:
            work += 1 + len(op.targets_copy())
            if include_arguments:
                work += len(op.gate_args_copy())
        if work > limit:
            raise ValueError(f"Expanded record analysis exceeds max_work={limit}")
    return work


def analyze_records(
    circuit: stim.Circuit, *, max_work: int = 2_000_000, include_arguments: bool = False,
) -> RecordIndex:
    """Index Stim annotations in execution order, counting one bit per product.

    Each expanded instruction and target costs one unit of max_work.
    Count numeric arguments too when a caller may need to flatten the circuit.
    Observable fragments with the same ID contribute to a single XOR.
    Pauli targets in OBSERVABLE_INCLUDE have no direct record representation.
    """
    if not isinstance(circuit, stim.Circuit):
        raise TypeError("Expected a stim.Circuit")
    if not _integer(max_work) or max_work < 1:
        raise ValueError("max_work must be a positive integer")
    # Reference signs and samplers allocate dense arrays through the largest ID.
    if circuit.num_observables > max_work:
        raise ValueError(f"Observable width exceeds max_work={max_work}")
    _expanded_work(circuit, max_work, include_arguments)

    measurement_gates = []
    detectors = []
    observables = {}
    tagged = []
    tagged_observables = set()
    live_boundary = None
    tick_measurements = []
    boundaries = []
    groups = {}

    def visit(block):
        nonlocal live_boundary
        for op in block:
            if isinstance(op, stim.CircuitRepeatBlock):
                body = op.body_copy()
                for _ in range(op.repeat_count):
                    visit(body)
                continue

            cursor = len(measurement_gates)
            if op.name == "TICK":
                if op.tag == LIVE_BOUNDARY_TAG:
                    if live_boundary is not None:
                        raise ValueError(
                            f"Multiple TICK[{LIVE_BOUNDARY_TAG}] markers after expanding REPEAT. "
                            "Specify a single live boundary."
                        )
                    live_boundary = cursor
                if op.tag:
                    boundaries.append(BoundaryInfo(op.tag, len(tick_measurements), cursor))
                tick_measurements.append(cursor)
                continue
            parity = set()
            for target in op.targets_copy():
                if target.is_measurement_record_target:
                    record = cursor + target.value
                    if not 0 <= record < cursor:
                        raise ValueError(f"{op.name} references rec[{target.value}] after {cursor} measurements")
                    parity ^= {record}
                elif op.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
                    raise ValueError(f"{op.name} requires measurement record targets for this audit")

            if op.name == "DETECTOR":
                group = detector_group(op.tag)
                if group is not None:
                    groups.setdefault(group, []).append(len(detectors))
                if op.tag == POST_SELECT_TAG or group is not None:
                    tagged.append(len(detectors))
                detectors.append(tuple(sorted(parity)))
            elif op.name == "OBSERVABLE_INCLUDE":
                index = int(op.gate_args_copy()[0])
                if op.tag == POST_SELECT_TAG:
                    tagged_observables.add(index)
                observables.setdefault(index, set()).symmetric_difference_update(parity)
            if op.num_measurements:
                measurement_gates.extend([op.name] * op.num_measurements)

    visit(circuit)
    return RecordIndex(
        len(measurement_gates), tuple(detectors),
        {k: tuple(sorted(v)) for k, v in observables.items()}, tuple(tagged),
        tuple(measurement_gates), live_boundary, tuple(sorted(tagged_observables)),
        tuple(boundaries), tuple(tick_measurements),
        tuple((name, tuple(ids)) for name, ids in groups.items()),
    )
