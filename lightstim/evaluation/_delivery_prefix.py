"""Locate an existing delivery TICK without expanding repeated operations."""

import stim

from ._intent import _index


def resolve_delivery_tick(circuit: stim.Circuit, tick: str | int) -> int:
    """Return the zero-based TICK index in execution order."""
    if _index(tick):
        if tick >= circuit.num_ticks:
            raise ValueError("delivery_tick is outside the expanded circuit's TICK range")
        return int(tick)
    if not isinstance(tick, str) or not tick.strip():
        raise ValueError("delivery_tick must be a nonnegative index or a nonempty tag")

    found = None
    error = f"delivery_tick must identify exactly one TICK[{tick}]"

    def scan(block, offset, repeated):
        nonlocal found
        for op in block:
            if isinstance(op, stim.CircuitRepeatBlock):
                body = op.body_copy()
                scan(body, offset, repeated or op.repeat_count > 1)
                offset += op.repeat_count * body.num_ticks
            elif op.name == "TICK":
                if op.tag == tick:
                    if repeated or found is not None:
                        raise ValueError(error)
                    found = offset
                offset += 1

    scan(circuit, 0, False)
    if found is None:
        raise ValueError(error)
    return found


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
