"""Resolve a TICK reference and cut a delivery prefix without expanding repeats."""

from collections.abc import Iterable

import stim

from ._intent import _index


def resolve_tick_reference(
    tick: str | int, num_ticks: int, named: Iterable[tuple[str, int, bool]], *, field: str,
) -> int:
    """Resolve against (tag, index, repeated) entries from a circuit or record index."""
    if _index(tick):
        if tick >= num_ticks:
            raise ValueError(f"{field} is outside the expanded circuit's TICK range")
        return int(tick)
    if not isinstance(tick, str) or not tick.strip():
        raise ValueError(f"{field} must be a nonnegative index or a nonempty tag")

    found = None
    error = f"{field} must identify exactly one TICK[{tick}]"
    for tag, index, repeated in named:
        if tag == tick:
            if repeated or found is not None:
                raise ValueError(error)
            found = index
    if found is None:
        raise ValueError(error)
    return found


def _named_ticks(block, offset=0, repeated=False):
    """Visit each instruction once, marking tags that cannot be unique."""
    for op in block:
        if isinstance(op, stim.CircuitRepeatBlock):
            body = op.body_copy()
            yield from _named_ticks(body, offset, repeated or op.repeat_count > 1)
            offset += op.repeat_count * body.num_ticks
        elif op.name == "TICK":
            if op.tag:
                yield op.tag, offset, repeated
            offset += 1


def resolve_delivery_tick(circuit: stim.Circuit, tick: str | int) -> int:
    """Return the zero-based TICK index in execution order."""
    return resolve_tick_reference(tick, circuit.num_ticks, _named_ticks(circuit), field="delivery_tick")


def delivery_prefix(circuit: stim.Circuit, tick: str | int) -> tuple[stim.Circuit, str]:
    """Return the prefix and the selected TICK's tag, splitting only enclosing repeats."""
    index = resolve_delivery_tick(circuit, tick)
    for i, op in enumerate(circuit):
        if isinstance(op, stim.CircuitRepeatBlock):
            body = op.body_copy()
            stride = body.num_ticks
            span = op.repeat_count * stride
            if index < span:
                complete, local = divmod(index, stride)
                prefix = circuit[:i]
                if complete:
                    prefix.append(stim.CircuitRepeatBlock(complete, body, tag=op.tag))
                partial, tag = delivery_prefix(body, local)
                if op.tag and partial:
                    prefix.append(stim.CircuitRepeatBlock(1, partial, tag=op.tag))
                else:
                    prefix += partial
                return prefix, tag
            index -= span
        elif op.name == "TICK":
            if index == 0:
                return circuit[:i], op.tag
            index -= 1
    raise AssertionError("Missing validated delivery TICK")
