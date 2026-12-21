"""Logical state declarations and fidelity from supplied Pauli expectations."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from math import fsum
from numbers import Integral, Real
from typing import Literal

from ._pauli_products import (
    product_projector, stabilizer_projector, validate_product, validate_stabilizers,
)


_Address = tuple[str, int]
_Scope = Literal["individual", "joint"] | int | Sequence[Sequence[int]] | None
_Target = str | Mapping[str, Sequence[str]]


def _sequence(value):
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _index(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 0


def _addresses(outputs, width):
    if outputs is None:
        return None
    if not _sequence(outputs) or len(outputs) != width:
        raise ValueError("Expected one output address per logical qubit")
    result = []
    for pair in outputs:
        if not _sequence(pair) or len(pair) != 2:
            raise ValueError("Each output must be a (patch name, logical index) pair")
        patch, index = pair
        if not isinstance(patch, str) or not patch.strip() or not _index(index):
            raise ValueError(f"Invalid logical output address {pair!r}")
        result.append((patch, int(index)))
    if len(set(result)) != width:
        raise ValueError("Logical outputs must be distinct")
    return tuple(result)


def _groups(scope: _Scope, width: int) -> Iterator[tuple[int, ...]]:
    if isinstance(scope, str):
        if scope not in ("individual", "joint"):
            raise ValueError("Expected 'individual', 'joint', a group size or a list of groups")
        scope = 1 if scope == "individual" else width
    if _index(scope) and 1 <= scope <= width:
        yield from combinations(range(width), int(scope))
        return
    if not _sequence(scope) or not scope:
        raise ValueError(f"Specify a scope size in [1, {width}] or nonempty groups")
    seen = set()
    for group in scope:
        if not _sequence(group) or not group or any(not _index(i) or i >= width for i in group):
            raise ValueError(f"Invalid scope group {group!r} for {width} outputs")
        positions = tuple(sorted(map(int, group)))
        if len(set(positions)) != len(positions) or positions in seen:
            raise ValueError("Repeated position or group in scope")
        seen.add(positions)
        yield positions


@dataclass(frozen=True)
class StateFidelity:
    """Squared overlap with a pure target on one requested group of outputs."""

    positions: tuple[int, ...]
    outputs: tuple[_Address, ...] | None
    fidelity: float | None
    missing_paulis: tuple[str, ...]

    @property
    def infidelity(self) -> float | None:
        return None if self.fidelity is None else 1 - self.fidelity


@dataclass(frozen=True, init=False)
class LogicalIntent:
    """Declare a pure target at one handoff, independently of terminal OBS IDs.

    A target is a signed axis such as '+Y', 'T' (T applied to |+>), 'T_DAG',
    a product of these states, or a full set of signed stabilizers. Pauli
    columns follow the order of the optional (patch, logical index) addresses.
    Without addresses, columns are positional. A delivery tick names a TICK
    tag or the zero-based TICK index after expanding repeats.

    For example, request joint measurements or evaluate the two marginals.

        intent = LogicalIntent(target={"product": ["+Z", "T"]})
        words = intent.required_paulis(scope="joint")
        first, second = intent.fidelity({"ZI": 1, "IX": 0.7, "IY": 0.7})
    """

    outputs: tuple[_Address, ...] | None
    delivery_tick: str | int | None
    _kind: str
    _words: tuple[str, ...]

    def __init__(
        self, target: _Target, *, outputs: Sequence[_Address] | None = None,
        delivery_tick: str | int | None = None,
    ):
        if isinstance(target, str):
            kind, words = "named", (target,)
        elif isinstance(target, Mapping) and set(target) in ({"product"}, {"stabilizers"}):
            kind, values = next(iter(target.items()))
            if not _sequence(values) or not values or not all(isinstance(v, str) for v in values):
                raise ValueError(f"{kind} must be a nonempty sequence of strings")
            words = tuple(values)
        else:
            raise ValueError("Expected a named state, product or stabilizers")
        if kind == "stabilizers":
            validate_stabilizers(words)
        else:
            validate_product(words)
        if delivery_tick is not None:
            if _index(delivery_tick):
                delivery_tick = int(delivery_tick)
            elif not isinstance(delivery_tick, str) or not delivery_tick.strip():
                raise ValueError("delivery_tick must be a nonnegative index or a nonempty tag")
        object.__setattr__(self, "outputs", _addresses(outputs, len(words)))
        object.__setattr__(self, "delivery_tick", delivery_tick)
        object.__setattr__(self, "_kind", kind)
        object.__setattr__(self, "_words", words)

    @property
    def target(self) -> _Target:
        """Return a copy of the declaration in constructor form."""
        return self._words[0] if self._kind == "named" else {self._kind: list(self._words)}

    def to_dict(self) -> dict:
        """Return the public settings for JSON storage or LogicalIntent(**settings)."""
        result = {"target": self.target}
        if self.outputs is not None:
            result["outputs"] = [list(pair) for pair in self.outputs]
        if self.delivery_tick is not None:
            result["delivery_tick"] = self.delivery_tick
        return result

    def _projectors(self, scope: _Scope, max_work: int):
        if not _index(max_work) or max_work < 1:
            raise ValueError("max_work must be a positive integer")
        width = len(self._words)
        stabilizers = self._kind == "stabilizers"
        if scope is None:
            scope = "joint" if stabilizers else "individual"
        remaining = int(max_work) // width
        if remaining < 2:
            raise ValueError("Projector expansion exceeds max_work")
        for group in _groups(scope, width):
            if stabilizers:
                if len(group) != width:
                    raise ValueError("Stabilizer targets require joint fidelity over all outputs")
                terms = stabilizer_projector(self._words, max_terms=remaining)
            else:
                terms = product_projector(self._words, group, max_terms=remaining)
            remaining -= len(terms)
            yield group, terms

    def required_paulis(
        self, *, scope: _Scope = None, max_work: int = 2_000_000,
    ) -> tuple[str, ...]:
        """Return the sorted union of required logical words, excluding identity.

        Products default to 'individual'. 'joint' requests one full overlap.
        An integer k requests all k-subsets. Explicit groups such as [(0, 2)]
        index output positions from zero. Stabilizer targets support joint only.
        max_work bounds total Pauli letters across groups before deduplication,
        counting the identity in each projector.
        """
        words = set()
        for _, terms in self._projectors(scope, max_work):
            words.update(terms)
        words.discard("I" * len(self._words))
        return tuple(sorted(words))

    def fidelity(
        self, expectations: Mapping[str, float], *, scope: _Scope = None,
        max_work: int = 2_000_000,
    ) -> tuple[StateFidelity, ...]:
        """Evaluate the same groups as required_paulis using corrected expectations.

        Supply signed means on one accepted ensemble in the declared logical
        frame. Use joint moments for products. Means must be in [-1, 1]
        up to 1e-12 of roundoff. Identity has expectation one.
        Missing terms leave only the affected estimates undefined. Estimates
        are returned without clipping or any assumption of independent errors.
        """
        identity = "I" * len(self._words)
        if not isinstance(expectations, Mapping):
            raise ValueError("Expected a mapping from logical Pauli words to means")
        for word, value in expectations.items():
            if not isinstance(word, str) or len(word) != len(identity) or set(word) - set("IXYZ"):
                raise ValueError(f"Invalid logical Pauli word {word!r}")
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not -1 - 1e-12 <= value <= 1 + 1e-12):
                raise ValueError(f"Expected a real Pauli mean in [-1, 1] for {word}")
            if word == identity and value != 1:
                raise ValueError("Identity must have expectation one")

        results = []
        for group, terms in self._projectors(scope, max_work):
            constant = terms.pop(identity)
            missing = tuple(sorted(p for p in terms if p not in expectations))
            fidelity = None
            if not missing:
                fidelity = constant + fsum(c * float(expectations[p]) for p, c in terms.items())
            outputs = None if self.outputs is None else tuple(self.outputs[i] for i in group)
            results.append(StateFidelity(group, outputs, fidelity, missing))
        return tuple(results)
