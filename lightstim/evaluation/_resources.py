"""Time and occupied qubit-time for serial attempts with optional early rejection."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import fsum, isfinite
from numbers import Integral, Real
from typing import Literal

import numpy as np
import stim

from lightstim.ir import LIVE_BOUNDARY_TAG
from lightstim.noise import MomentIdling


@dataclass(frozen=True)
class ResourceCost:
    """Elapsed time and its integral weighted by occupied qubit count."""

    ticks: float
    seconds: float | None
    qubit_ticks: float | None
    qubit_seconds: float | None


@dataclass(frozen=True)
class ResourceEstimate:
    """Full path, mean cost of one attempt and expected cost per success."""

    until: Literal["end", "live_boundary"]
    acceptance_rate: float | None
    full_run: ResourceCost
    per_attempt: ResourceCost
    per_output: ResourceCost | None


def _moment_sizes(circuit, until):
    """Minimum occupied qubits per moment, using the idle-noise convention."""
    if until not in ("end", "live_boundary"):
        raise ValueError("until must be 'end' or 'live_boundary'")
    operated = set()
    for op in circuit.flattened():
        if op.name == "TICK":
            yield len(operated)
            if until == "live_boundary" and op.tag == LIVE_BOUNDARY_TAG:
                return
            operated.clear()
        else:
            operated.update(MomentIdling._operated_qubits(op))
    if until == "live_boundary":
        raise ValueError("until='live_boundary' requires a TICK[live-boundary] marker")
    if operated:
        yield len(operated)


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds the floating-point range") from exc
    if not isfinite(number) or (value and number == 0):
        raise ValueError(f"{name} must be finite and representable")
    return number


def _probability(value):
    rate = _number(value, "acceptance rate")
    if rate > 1:
        raise ValueError("acceptance rate must be at most one")
    return rate


def _profile(value, ticks, name):
    if value is None:
        return None

    def check(v):
        if name == "active_qubits" and not isinstance(v, Integral):
            raise ValueError("active_qubits requires integer counts")
        return _number(v, name)

    if isinstance(value, Real):
        return [check(value)] * ticks
    if isinstance(value, np.ndarray) and value.ndim == 1:
        value = value.tolist()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != ticks:
        raise ValueError(f"{name} requires a scalar or one value for each of {ticks} ticks")
    return [check(v) for v in value]


def _stages(ticks, acceptance_rate, stage_acceptance):
    if stage_acceptance is None:
        return [(ticks, None if acceptance_rate is None else _probability(acceptance_rate))]
    if acceptance_rate is not None:
        raise ValueError("Specify either acceptance_rate or stage_acceptance")
    if not isinstance(stage_acceptance, Sequence) or not stage_acceptance:
        raise ValueError("stage_acceptance requires (end_tick, conditional_rate) pairs")
    previous = 0
    stages = []
    for entry in stage_acceptance:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError("Each stage must be an (end_tick, conditional_rate) pair")
        end, rate = entry
        if (isinstance(end, bool) or not isinstance(end, Integral)
                or not previous < end <= ticks):
            raise ValueError(f"Stage ends must increase strictly from 1 through {ticks}")
        stages.append((int(end), _probability(rate)))
        previous = end
    if previous != ticks:
        raise ValueError(f"Last stage must end at tick {ticks}")
    return stages


def _finite_sum(values, divisor=1.0):
    try:
        value = fsum(values) / divisor
    except OverflowError as exc:
        raise ValueError("Resource estimate exceeds the floating-point range") from exc
    if not isfinite(value):
        raise ValueError("Resource estimate exceeds the floating-point range")
    return value


def estimate_resources(
    circuit: stim.Circuit, *, until: Literal["end", "live_boundary"],
    active_qubits: int | Sequence[int] | None,
    seconds_per_tick: float | Sequence[float] | None,
    acceptance_rate: float | None,
    stage_acceptance: Sequence[tuple[int, float]] | None,
) -> ResourceEstimate:
    sizes = list(_moment_sizes(circuit, until))
    ticks = len(sizes)
    qubits = _profile(active_qubits, ticks, "active_qubits")
    seconds = _profile(seconds_per_tick, ticks, "seconds_per_tick")
    if qubits is not None:
        for i, (allocated, used) in enumerate(zip(qubits, sizes)):
            if allocated < used:
                raise ValueError(f"active_qubits[{i}] must cover at least {used} operated qubits")

    # All moments in a stage incur cost on entry, even if that stage fails.
    stages = _stages(ticks, acceptance_rate, stage_acceptance)
    costs: list[ResourceCost] = []
    reach: list[float] = []
    survival = 1.0
    start = 0
    for end, rate in stages:
        span = range(start, end)
        costs.append(ResourceCost(
            ticks=end - start,
            seconds=None if seconds is None else _finite_sum(seconds[i] for i in span),
            qubit_ticks=None if qubits is None else _finite_sum(qubits[i] for i in span),
            qubit_seconds=(
                None if qubits is None or seconds is None
                else _finite_sum(qubits[i] * seconds[i] for i in span)
            ),
        ))
        reach.append(survival)
        if rate is not None:
            if survival and rate and survival * rate == 0:
                raise ValueError("Combined acceptance rate is too small to represent")
            survival *= rate
        start = end

    def combine(weights, divisor=1.0):
        def total(field):
            if getattr(costs[0], field) is None:
                return None
            return _finite_sum((w * getattr(c, field) for w, c in zip(weights, costs)), divisor)

        return ResourceCost(
            ticks=total("ticks"), seconds=total("seconds"),
            qubit_ticks=total("qubit_ticks"), qubit_seconds=total("qubit_seconds"),
        )

    success = None if stages[-1][1] is None else survival
    return ResourceEstimate(
        until=until,
        acceptance_rate=success,
        full_run=combine([1.0] * len(stages)),
        per_attempt=combine(reach),
        per_output=combine(reach, success) if success else None,
    )
