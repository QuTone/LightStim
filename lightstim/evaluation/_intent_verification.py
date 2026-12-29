"""Check an independently declared state on accepted ideal trajectories."""

from itertools import chain
from numbers import Real
from random import Random

import numpy as np
import stim

from lightstim.ir._physical_unitary import has_placeholder_text, is_placeholder
from lightstim.simulation.simulator_backend import ClifftSampler
from lightstim.simulation.simulator_backend.registry import _run_seed

from ._completeness import _Basis, _MAX_COLUMNS, _pauli_mask
from ._delivery import DeliveryContext, LogicalIntentReport
from ._intent import LogicalIntent, _index
from ._pauli_products import _BLOCH
from ._records import _expanded_work


class _Unavailable(Exception):
    """A required protocol rule or live output is missing."""


def _check_prefix(circuit, data, paulis):
    if circuit.num_sweep_bits:
        raise ValueError("Resolve sweep bits before verifying a delivery")
    # Stim can also extend the tableau for trailing identities in a probe.
    width = max(circuit.num_qubits, max(map(len, paulis), default=0))
    if 2 * width > _MAX_COLUMNS:
        raise ValueError(f"Delivery tableau exceeds the {_MAX_COLUMNS}-column limit")
    _expanded_work(circuit, 2_000_000, include_arguments=True)
    active = set()
    retired = set()
    for op in circuit.flattened():
        if is_placeholder(op):
            raise _Unavailable(f"Cannot verify the physical state from a {op.tag} placeholder")
        gate = stim.gate_data(op.name)
        if op.name == "MPAD" or not (gate.is_unitary or gate.is_reset or gate.produces_measurements):
            continue
        targets = op.targets_copy()
        # Stim 1.15 accepts e.g. MXX 0 !0 but can disturb the qubit.
        if op.name in ("MXX", "MYY", "MZZ") and any(
            a.value == b.value for a, b in zip(targets[::2], targets[1::2])
        ):
            raise ValueError(f"{op.name} requires distinct qubits within each pair")
        for target in targets:
            if target.is_combiner or target.is_measurement_record_target:
                continue
            q = target.value
            if op.name in ("M", "MX", "MY"):
                retired.add(q)
            elif gate.is_reset:
                retired.discard(q)
            active.add(q)
    missing = set(data) - (active - retired)
    if missing:
        raise _Unavailable(f"Output data qubits absent or already read out: {sorted(missing)}")


def _check_records(context, count):
    if any(i >= count for row, _ in context.postselect for i in row):
        raise ValueError("Postselection uses a record unavailable at delivery")
    for row in chain(context.checks, *context.logical_xz):
        if row.records is not None and any(i >= count for i in row.records):
            raise ValueError(f"Frame for {row.pauli} uses a record unavailable at delivery")


def _validate_encoding(context):
    """Check the declared Pauli algebra, independent of the simulated state."""
    data = set(context.data_qubits)
    pairs = context.logical_xz
    if not pairs:
        raise _Unavailable("Missing logical representatives")

    def physical(row):
        p = stim.PauliString(row.pauli)
        if not data.issuperset(p.pauli_indices()):
            raise ValueError(f"{row.pauli} acts outside the declared data qubits")
        return p

    checks = [physical(row) for row in context.checks]
    width = max(map(len, checks), default=0)
    basis = _Basis()
    previous = []
    for p in checks:
        if not p.weight:
            raise ValueError("A code check must have nonempty support")
        if not all(p.commutes(q) for q in previous):
            raise ValueError("Code checks must commute")
        basis.insert(_pauli_mask(p, width))
        previous.append(p)
    if len(basis) != len(data) - len(pairs):
        raise ValueError("Code check rank must equal data qubits minus encoded qubits")
    for pair in pairs:
        x, z = map(physical, pair)
        if x.commutes(z) or not all(x.commutes(q) and z.commutes(q) for q in previous):
            raise ValueError("Expected canonical logical X/Z pairs commuting with the code checks")
        previous.extend((x, z))


def _required(row):
    if row.records is None:
        raise _Unavailable(f"Unknown frame for {row.pauli}")
    return stim.PauliString(row.pauli), row.records


def _logical_term(word, pairs):
    """Multiply physical representatives with their phases and XOR their frame bits."""
    p = stim.PauliString(0)
    records = set()
    for axis, (x, z) in zip(word, pairs):
        if axis == "Y":
            p *= 1j  # Y = iXZ
        for factor in {"I": (), "X": (x,), "Y": (x, z), "Z": (z,)}[axis]:
            physical, indices = _required(factor)
            p *= physical
            records.symmetric_difference_update(indices)
    return p, tuple(sorted(records))


def _probes(context, intent):
    pairs = context.logical_xz
    if intent.outputs is not None:
        if context.outputs is None or not set(intent.outputs) <= set(context.outputs):
            raise _Unavailable(f"Missing mapping for requested outputs {intent.outputs!r}")
        pairs = tuple(pairs[context.outputs.index(address)] for address in intent.outputs)
    if len(pairs) != len(intent._words):
        raise ValueError("Expected one logical output per target qubit")
    for i, row in enumerate(context.checks):
        yield f"code check {i}", [(1, *_required(row))]
    if intent._kind == "stabilizers":
        # Checking independent generators avoids expanding the stabilizer group.
        for word in intent._words:
            yield f"logical {word}", [(1 if word[0] == "+" else -1, *_logical_term(word[1:], pairs))]
    else:
        for i, name in enumerate(intent._words):
            terms = [(c, *_logical_term(axis, (pairs[i],))) for axis, c in _BLOCH[name]]
            yield f"logical output {i} ({name})", terms


def _stim_rows(context, prefix, paulis, shots, seed):
    circuit = prefix.without_noise()
    _check_prefix(circuit, context.data_qubits, paulis)
    _check_records(context, circuit.num_measurements)
    rng = Random(seed)
    for _ in range(shots):
        sim = stim.TableauSimulator(seed=rng.getrandbits(64))
        sim.do_circuit(circuit)
        yield sim.current_measurement_record(), (sim.peek_observable_expectation(p) for p in paulis)


def _clifft_rows(context, text, paulis, shots, seed):
    # The sampler normally removes Stim tags before compiling. Catch known
    # placeholders first so a tagged S never stands in for a physical T.
    if has_placeholder_text(text):
        raise _Unavailable("Supply the physical Clifft program without proxy gates")
    # Clifft accepts unsigned products. Restore signs including the phase of iXZ.
    words = ["*".join(f"{'IXYZ'[p[q]]}{q}" for q in p.pauli_indices()) for p in paulis]
    signs = np.array([p.sign.real for p in paulis])
    program = text + "\nEXP_VAL " + " ".join(words) + "\n"
    with ClifftSampler(program, seed=_run_seed(seed, mix=True), inspect_circuit=True) as sampler:
        if sampler.has_noise:
            raise ValueError("Supply a noiseless Clifft program ending at delivery")
        missing = set(context.data_qubits) - sampler.active_qubits
        if missing:
            raise _Unavailable(f"Output data qubits absent or already read out: {sorted(missing)}")
        _check_records(context, sampler.num_measurements)
        remaining = shots
        while remaining:
            count = min(remaining, 4096)
            batch = sampler.sample_batch(count)
            # Earlier EXP_VAL instructions retain their original columns.
            if batch.expectations.shape[1] < len(words):
                raise RuntimeError("Missing Clifft delivery expectations")
            values = batch.expectations[:, -len(words):] * signs
            if not np.isfinite(values).all() or (np.abs(values) > 1 + 1e-9).any():
                raise RuntimeError("Invalid Clifft Pauli expectation")
            yield from zip(batch.measurements, values)
            remaining -= count


def _parity(record, indices):
    return sum(int(record[i]) for i in indices) % 2


def _first_failure(values, record, probes, atol):
    values = iter(values)
    for label, terms in probes:
        raw = [next(values) for _ in terms]
        value = sum(c * x * (-1) ** _parity(record, indices)
                    for x, (c, _, indices) in zip(raw, terms))
        if abs(1 - value) > atol:
            evidence = ", ".join(
                f"{p} raw {x:g} records {indices} bits {tuple(int(record[i]) for i in indices)}"
                for x, (_, p, indices) in zip(raw, terms)
            )
            return f"{label} expected +1, got {value:g} after correction ({evidence})"
    return None


def verify_logical_intent(
    context: DeliveryContext | None, intent: LogicalIntent | None, *,
    shots: int = 256, seed: int = 0, atol: float = 1e-9,
) -> LogicalIntentReport:
    """Sample the ideal delivered state. No terminal observable is required.

    Use DeliveryContext(prefix, ...) for an already truncated circuit or
    DeliveryContext.from_stim(circuit, delivery_tick=..., ...) for an existing
    separator. A tick declared on the intent must match the context. Supply
    literal noiseless Clifft text ending at delivery for physical Clifford+T
    circuits. Existing EXP_VAL probes may precede the handoff.
    Each accepted trajectory is checked first against the code and then
    against signed target generators or single-output Bloch directions.
    Consistency applies only to sampled accepted trajectories.
    For Clifft, the run seed is mixed before assigning consecutive batch seeds.
    """
    if not _index(shots) or not shots or not _index(seed) or seed >= 2**64:
        raise ValueError("Expected positive shots and an unsigned 64-bit seed")
    if isinstance(atol, bool) or not isinstance(atol, Real) or not 0 <= atol < 1:
        raise ValueError("atol must be in [0, 1)")
    if intent is None:
        return LogicalIntentReport(status="skipped", shots=0, accepted=0, mismatches=0,
                                   detail="No logical intent declared")
    if not isinstance(intent, LogicalIntent) or (context is not None and not isinstance(context, DeliveryContext)):
        raise TypeError("Expected a DeliveryContext and a LogicalIntent")
    try:
        if context is None:
            raise _Unavailable("Missing delivery context")
        if intent.delivery_tick is not None and intent.delivery_tick not in (context.delivery_tick, context._tick_alias):
            raise ValueError("delivery_tick does not match the resolved context")
        if context.postselect is None:
            raise _Unavailable("Unknown delivery postselection")
        _validate_encoding(context)
        probes = tuple(_probes(context, intent))
        paulis = [p for _, terms in probes for _, p, _ in terms]
        prefix = context.prefix
        sample = _stim_rows if isinstance(prefix, stim.Circuit) else _clifft_rows
        accepted = mismatches = 0
        first = detail = None
        for shot, (record, values) in enumerate(sample(context, prefix, paulis, int(shots), int(seed))):
            if any(_parity(record, row) != bit for row, bit in context.postselect):
                continue
            accepted += 1
            failure = _first_failure(values, record, probes, atol)
            if failure is not None:
                mismatches += 1
                if first is None:
                    first, detail = shot, failure
    except _Unavailable as error:
        return LogicalIntentReport(status="inconclusive", shots=0, accepted=0, mismatches=0,
                                   detail=str(error))

    if not accepted:
        detail = "No trajectories accepted by the delivery conditions"
    return LogicalIntentReport(
        status="mismatch" if mismatches else "consistent" if accepted else "inconclusive",
        shots=shots, accepted=accepted, mismatches=mismatches, first_mismatch_shot=first, detail=detail,
    )
