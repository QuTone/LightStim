"""Builder-local append log. Store compressed Stim deltas, never compiler trials."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from inspect import signature

import stim


_captures = ContextVar("lightstim_builder_captures", default=())


@contextmanager
def capture_builders():
    """Collect builders constructed in this context, e.g. in a circuit factory.

    Prefer experiment.builder when available. Nested captures also report to
    their outer scope. No implicit selection or merging of multiple builders.
    """
    builders = []
    token = _captures.set((*_captures.get(), builders))
    try:
        yield builders
    finally:
        _captures.reset(token)


@dataclass(frozen=True)
class _Event:
    kind: str
    anchor_tick: int
    targets: tuple[str, ...]
    rounds: int
    logical_id: int | None
    logical_operation: str | None
    readout_id: int | None
    parameters: tuple[tuple[str, bool | str], ...]


@dataclass(frozen=True)
class _Delta:
    body: stim.Circuit
    # A shared readout layer has a separate owner for each measured qubit.
    owner: int | dict[int, int] | None


class _Journal:
    def __init__(self, builder):
        self.events = []
        self.deltas = []
        self.logical = (None, None, ())
        self.logical_count = 0
        self.readout_id = None
        self.readout_count = 0
        self.offset = self.tick = 0
        self.tail_size = None
        self.tail_measurements = 0
        self.exposed = False
        self.invalid = False
        for builders in _captures.get():
            builders.append(builder)

    def pending(self, circuit):
        """Return only the suffix, including extra targets in a fused instruction."""
        if len(circuit) < self.offset:
            raise ValueError("Circuit was shortened after an atomic operation.")
        body = circuit[self.offset:]
        if self.offset and self.tail_size is not None:
            last = circuit[self.offset - 1]
            if isinstance(last, stim.CircuitRepeatBlock):
                raise ValueError("A recorded instruction was replaced by a REPEAT.")
            extra = last.targets_copy()[self.tail_size:]
            if extra:
                head = stim.Circuit()
                head.append(last.name, extra, last.gate_args_copy(), tag=last.tag)
                body = head + body
        return body

    def drain(self, circuit, owner=None):
        try:
            body = self.pending(circuit)
        except ValueError:
            # Direct edits must never change whether a scientific build succeeds.
            # Refuse the trace on inspection instead of inventing an attribution.
            self.invalid = True
            return
        self._commit(circuit, body, owner)

    def _commit(self, circuit, body, owner):
        if not len(body):
            return
        self.deltas.append(_Delta(body, owner))
        self.tick += body.num_ticks
        # A one-instruction append can extend an existing batch in place.
        # Inspect the newly appended block only, never the growing batch.
        last = body[-1]
        if isinstance(last, stim.CircuitInstruction):
            fused = len(circuit) == self.offset
            prefix = (self.tail_size or 0) if fused else 0
            self.tail_size = prefix + len(last.targets_copy())
            # MPP records count products, not individual Pauli targets.
            self.tail_measurements = (self.tail_measurements if fused else 0) + last.num_measurements
        else:
            self.tail_size = None
            self.tail_measurements = 0
        self.offset = len(circuit)

    def _before_operation(self, circuit):
        # Once the mutable buffer has been shared, a caller can append through
        # a saved reference at any time. Even an unchanged instruction count
        # may then hide additional targets. A fused measurement adds records.
        if len(circuit) == self.offset:
            if not self.exposed or self.tail_size is None:
                return
            if self.tail_measurements:
                # Counting the whole buffer here would rescan every prior
                # block. Only the last instruction can have gained targets.
                # Slice in Stim to avoid materializing a Python target list.
                tail = circuit if self.offset == 1 else circuit[-1:]
                if tail.num_measurements == self.tail_measurements:
                    return
        self.drain(circuit)

    def retag_boundary(self, circuit):
        """Mirror an intentional edit to an already committed trailing TICK."""
        if self.offset == len(circuit) and self.deltas:
            last = self.deltas[-1]
            if last.body[-1].name == "TICK":
                body = last.body[:-1]
                body.append(circuit[-1])
                self.deltas[-1] = _Delta(body, last.owner)

    @contextmanager
    def operation(self, builder, kind, *, targets=(), rounds=1, body=None, **parameters):
        # Keep any previous direct writes explicitly unassigned.
        self._before_operation(builder._circuit)
        logical_id, logical_name, patches = self.logical
        event = _Event(kind, self.tick, tuple(targets or patches), int(rounds),
                       logical_id, logical_name, self.readout_id, tuple(parameters.items()))
        try:
            yield
        except BaseException:
            # An append can survive a rejected tracker update. Never allow
            # the next successful action to claim its targets.
            self.drain(builder._circuit)
            raise
        if body is None:
            self.drain(builder._circuit, len(self.events))
        else:
            self._commit(builder._circuit, body, len(self.events))
        self.events.append(event)

    @contextmanager
    def staged(self):
        previous = self.readout_id
        self.readout_id = self.readout_count
        self.readout_count += 1
        try:
            yield
        finally:
            self.readout_id = previous


def _record(method):
    """Declare a non-nesting builder method as an atomic operation."""
    sig = signature(method)
    kind = method.__name__.removeprefix("apply_")

    @wraps(method)
    def run(self, *args, **kwargs):
        builder = self
        bound = sig.bind(builder, *args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        rounds = values.get("rounds", 1)
        if rounds < 1:
            return method(builder, *args, **kwargs)
        targets = ()
        params = {k: bool(values[k]) for k in ("noiseless", "z_only", "live_boundary")
                  if k in values}
        if kind in ("activate_coupler", "deactivate_coupler"):
            targets = (values["name"],)
        if kind == "combine_patches":
            targets = tuple(values["patch_names"])
            # A one-shot iterable must also reach the implementation intact.
            values["patch_names"] = targets
            params["output"] = values["name"]
        with builder._journal.operation(builder, kind, targets=targets, rounds=rounds, **params):
            return method(*bound.args, **bound.kwargs)

    return run


class _HasAtomicOperations:
    @property
    def atomic_operations(self):
        """Take a read-only snapshot of the current builder after build()."""
        if getattr(self, "builder", None) is None:
            raise ValueError("Call build() before requesting atomic_operations.")
        return self.builder.atomic_operations
