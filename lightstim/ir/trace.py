"""Queryable, builder-local Atomic Operation Trace.

All indices are zero based. Gate IDs enumerate noiseless Stim target groups in
execution order. A TICK advances the tick number and is never a gate.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from hashlib import sha256

import stim

from ._recording import _Delta, _Event, _Journal, capture_builders

__all__ = ["AtomicOperationTrace", "AtomicOperationRecord", "PhysicalGate",
           "DetectorInspection", "capture_builders"]


def _digest(circuit):
    return sha256(str(circuit).encode()).hexdigest()


def _target(target):
    if target.is_measurement_record_target:
        return f"rec[{target.value}]"
    if target.is_sweep_bit_target:
        return f"sweep[{target.value}]"
    prefix = "!" if target.is_inverted_result_target else ""
    axis = "" if target.pauli_type == "I" else target.pauli_type
    return f"{prefix}{axis}{target.value}"


@dataclass(frozen=True, slots=True)
class PhysicalGate:
    """One Stim target group. CX control comes first, MPP factors stay together."""

    id: int
    tick: int
    name: str
    qubits: tuple[int, ...]
    targets: tuple[str, ...]
    args: tuple[float, ...]
    tag: str
    measurement_index: int | None
    operation_id: int | None

    def to_dict(self):
        return dict(id=self.id, tick=self.tick, name=self.name, qubits=list(self.qubits),
                    targets=list(self.targets), args=list(self.args), tag=self.tag,
                    measurement_index=self.measurement_index, operation_id=self.operation_id)


@dataclass(frozen=True)
class AtomicOperationRecord(_Event):
    """A committed builder action. A state-only event has no gates or ticks."""

    id: int
    gates: tuple[PhysicalGate, ...]
    detector_indices: tuple[int, ...]
    observable_indices: tuple[int, ...]

    @property
    def ticks(self):
        """Only occupied ticks, including any shared with other operations."""
        return tuple(dict.fromkeys(g.tick for g in self.gates))

    @property
    def qubits(self):
        return tuple(sorted({q for g in self.gates for q in g.qubits}))

    @property
    def measurement_indices(self):
        return tuple(g.measurement_index for g in self.gates if g.measurement_index is not None)

    def gate_counts(self):
        return Counter(g.name for g in self.gates)

    def to_dict(self):
        return dict(id=self.id, kind=self.kind, targets=list(self.targets),
                    anchor_tick=self.anchor_tick, ticks=list(self.ticks),
                    rounds=self.rounds, logical_operation=self.logical_operation,
                    logical_id=self.logical_id, readout_id=self.readout_id,
                    parameters=dict(self.parameters), qubits=list(self.qubits),
                    gate_ids=[g.id for g in self.gates],
                    measurement_indices=list(self.measurement_indices),
                    detector_indices=list(self.detector_indices),
                    observable_indices=list(self.observable_indices))


@dataclass(frozen=True)
class DetectorInspection:
    """The operation emitting D and the producers of its raw rec targets."""

    emitted_by: AtomicOperationRecord | None
    measurements: tuple[int, ...]
    source_operations: tuple[AtomicOperationRecord | None, ...]


def _check_size(circuit, limit=2_000_000, *, used=0):
    """Bound physical inspection before expanding potentially huge REPEATs."""
    def size(body, count=0):
        for op in body:
            if isinstance(op, stim.CircuitRepeatBlock):
                count += max(1, size(op.body_copy())) * op.repeat_count
            else:
                count += max(1, len(op.targets_copy()))
            if count > limit:
                raise ValueError(f"Expanded trace exceeds the {limit} instruction/target budget.")
        return count

    return size(circuit, used)


def _instructions(circuit):
    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            body = op.body_copy()
            for _ in range(op.repeat_count):
                yield from _instructions(body)
        else:
            yield op


def _without_coords(circuit):
    # Define-by-run registration can move new QUBIT_COORDS to the prefix.
    result = stim.Circuit()
    for inst in circuit:
        if inst.name != "QUBIT_COORDS":
            result.append(inst)
    return result


def _frame_count(circuit):
    # Stim omits only the interval after a *top-level* final TICK.
    trailing_tick = len(circuit) > 0 and circuit[-1].name == "TICK"
    return circuit.num_ticks + 1 - int(trailing_tick)


def _has_structural_tags(circuit):
    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            if op.tag or _has_structural_tags(op.body_copy()):
                return True
        elif op.name == "SHIFT_COORDS" and op.tag:
            return True
    return False


def _same_schedule(left, right):
    """Allow equivalent REPEAT spelling. Preserve tags, rec order and coordinates."""
    # Stim 1.15 circuit equality can ignore tags on REPEAT blocks.
    if left == right and str(left) == str(right):
        return True
    if _frame_count(left) != _frame_count(right):
        return False
    _check_size(left)
    _check_size(right)
    # Flattening erases structural tags and may change the final coordinates
    # of qubits declared inside a repeated block.
    if _has_structural_tags(left) or _has_structural_tags(right):
        return False
    return (left.get_final_qubit_coordinates() == right.get_final_qubit_coordinates()
            and left.flattened() == right.flattened())


def _reconcile(replay, final):
    """Validate a committed append history against the actual output.

    A client may sort independent *initial* resets in a parallel batch for
    reproducible serialization. Match them by unique qubit, never by position.
    All further gates and annotations must still agree in order.
    """
    permutations = []
    if replay == final:
        return permutations
    left = _without_coords(replay)
    right = _without_coords(final)
    if left == right:
        return permutations
    offset = 0
    if len(left) == len(right):
        for i, (a, b) in enumerate(zip(left, right)):
            if a.name not in ("RX", "RY", "R") or (a.name, a.tag) != (b.name, b.tag):
                if left[i:] == right[i:]:
                    return permutations
                break
            before, after = a.targets_copy(), b.targets_copy()
            if before != after:
                if len(set(before)) != len(before) or Counter(before) != Counter(after):
                    break
                indices = {t: offset + j for j, t in enumerate(before)}
                permutations.append((offset, [indices[t] for t in after]))
            offset += len(before)
        else:
            return permutations
    raise ValueError("Recorded instructions differ from the final builder circuit.")


class _Index:
    """Materialize only on a physical query. Each delta retains its owner."""

    def __init__(self, events, deltas, circuit):
        _check_size(circuit)
        # Bound the entire history independently of the final buffer. Replacing
        # that buffer can hide an arbitrarily large REPEAT from the first check.
        replay = stim.Circuit()
        bodies = []
        used = 0
        for delta in deltas:
            body = delta.body.without_noise()
            used = _check_size(body, used=used)
            replay += body
            bodies.append((body, delta.owner))
        permutations = _reconcile(replay, circuit)

        gates = []
        by_owner = [[] for _ in events]
        detectors = [[] for _ in events]
        observables = [[] for _ in events]
        self.measurements = []
        self.detectors = []
        self.observable_records = {}
        tick = 0
        for body, owner in bodies:
            for op in _instructions(body):
                if op.name == "TICK":
                    tick += 1
                elif op.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
                    records = tuple(len(self.measurements) + t.value for t in op.targets_copy()
                                    if t.is_measurement_record_target)
                    if any(m < 0 for m in records):
                        raise ValueError("Record target before the beginning of the circuit.")
                    if op.name == "DETECTOR":
                        if owner is not None:
                            detectors[owner].append(len(self.detectors))
                        self.detectors.append((owner, records))
                    else:
                        obs = int(op.gate_args_copy()[0])
                        self.observable_records.setdefault(obs, []).extend(records)
                        if owner is not None:
                            observables[owner].append(obs)
                elif op.name not in ("QUBIT_COORDS", "SHIFT_COORDS"):
                    groups = op.target_groups()
                    if op.num_measurements and op.num_measurements != len(groups):
                        raise ValueError(f"Unsupported measurement grouping for {op.name}.")
                    args = tuple(op.gate_args_copy())
                    for group in groups:
                        qubits = () if op.name == "MPAD" else tuple(
                            t.qubit_value for t in group if t.qubit_value is not None)
                        index = owner.get(qubits[0]) if isinstance(owner, dict) else owner
                        m = len(self.measurements) if op.num_measurements else None
                        gate = PhysicalGate(len(gates), tick, op.name, qubits,
                                            tuple(map(_target, group)), args, op.tag, m, index)
                        gates.append(gate)
                        if m is not None:
                            self.measurements.append(index)
        for offset, indices in permutations:
            gates[offset:offset + len(indices)] = [
                replace(gates[source], id=offset + j) for j, source in enumerate(indices)
            ]
        for gate in gates:
            if gate.operation_id is not None:
                by_owner[gate.operation_id].append(gate)
        self.gates = tuple(gates)
        self.records = tuple(
            AtomicOperationRecord(**vars(event), id=i, gates=tuple(by_owner[i]),
                                  detector_indices=tuple(detectors[i]),
                                  observable_indices=tuple(dict.fromkeys(observables[i])))
            for i, event in enumerate(events)
        )


class AtomicOperationTrace(Sequence[AtomicOperationRecord]):
    """Read-only snapshot of a builder and its committed operation sequence.

    len() and count_by_type() keep REPEAT compressed. Indexing or requesting
    physical gates lazily checks and expands the final circuit once.
    """

    def __init__(self, circuit: stim.Circuit, journal: _Journal):
        if journal.invalid:
            raise ValueError("Circuit changed outside the builder's append history.")
        self._circuit = circuit.without_noise()
        self._events = tuple(journal.events)
        self._deltas = tuple(
            _Delta(d.body, d.owner.copy()) if isinstance(d.owner, dict) else d
            for d in journal.deltas
        ) + (_Delta(journal.pending(circuit), None),)

    @cached_property
    def _index(self):
        return _Index(self._events, self._deltas, self._circuit)

    @property
    def circuit_sha256(self):
        """Digest of the canonical noiseless Stim text."""
        return _digest(self._circuit)

    def validate(self, circuit: stim.Circuit):
        """Reject a different noiseless schedule, even with the same TICK count."""
        if not _same_schedule(self._circuit, circuit.without_noise()):
            raise ValueError("Atomic Operation Trace does not match the supplied circuit.")
        _ = self._index

    def __len__(self):
        return len(self._events)

    def __getitem__(self, item):
        return self._index.records[item]

    @property
    def gates(self):
        """All noiseless target groups, including unassigned direct writes."""
        return self._index.gates

    def count_by_type(self, *, expand_rounds=False):
        counts = Counter()
        for event in self._events:
            counts[event.kind] += event.rounds if expand_rounds else 1
        return counts

    def gate_counts(self):
        return Counter(g.name for g in self.gates)

    def at_tick(self, tick: int):
        """Return all operations with gates here, in semantic order."""
        return tuple(op for op in self if tick in op.ticks)

    def gates_at_tick(self, tick: int):
        """All physical groups in this interval, including unassigned groups."""
        return tuple(g for g in self.gates if g.tick == tick)

    def for_qubit(self, qubit: int):
        """Operations physically touching a global qubit, in semantic order."""
        return tuple(op for op in self if any(qubit in g.qubits for g in op.gates))

    def detectors_for_measurement(self, index: int):
        """Detector IDs with odd multiplicity of the specified measurement."""
        if not 0 <= index < len(self._index.measurements):
            raise IndexError(index)
        return tuple(d for d, (_, records) in enumerate(self._index.detectors)
                     if records.count(index) % 2)

    def _owner(self, index):
        return None if index is None else self[index]

    def for_measurement(self, index: int):
        if index < 0:
            raise IndexError(index)
        return self._owner(self._index.measurements[index])

    def for_detector(self, index: int):
        if index < 0:
            raise IndexError(index)
        return self._owner(self._index.detectors[index][0])

    def inspect_detector(self, index: int):
        emitter = self.for_detector(index)
        records = self._index.detectors[index][1]
        return DetectorInspection(emitter, records, tuple(map(self.for_measurement, records)))

    def observable_measurements(self, index: int):
        """Raw record references across OBSERVABLE_INCLUDEs, before XOR cancellation."""
        return tuple(self._index.observable_records[index])

    def summary(self):
        return dict(operations=len(self), counts=dict(self.count_by_type()),
                    num_ticks=self._circuit.num_ticks, gate_counts=dict(self.gate_counts()),
                    unassigned_gates=sum(g.operation_id is None for g in self.gates),
                    measurements=self._circuit.num_measurements,
                    detectors=self._circuit.num_detectors, observables=self._circuit.num_observables)

    def to_dict(self):
        """Return a detached JSON-compatible snapshot."""
        return dict(schema="lightstim.atomic-operation-trace.v1",
                    circuit_sha256=self.circuit_sha256, num_ticks=self._circuit.num_ticks,
                    operations=[op.to_dict() for op in self],
                    gates=[g.to_dict() for g in self.gates],
                    detectors=[dict(operation_id=i, measurements=list(ms))
                               for i, ms in self._index.detectors],
                    observables=[dict(index=i, measurements=list(ms))
                                 for i, ms in self._index.observable_records.items()])
