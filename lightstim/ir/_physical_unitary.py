"""Lower physical phase gates to a tagged Clifford schedule for the tracker."""

from collections.abc import Iterator

import stim


_PHASE_TAG = "true-T"
_PROXY = {"T": "S", "T_DAG": "S_DAG"}
_PHYSICAL = {v: k for k, v in _PROXY.items()}
PHYSICAL_PLACEHOLDERS = frozenset(
    (gate, tag) for gate in _PHYSICAL
    for tag in (_PHASE_TAG.upper(), "ENUM_T", "ENUM_T_DAG", "RZ_STANDIN")
) | {("SQRT_ZZ", "RZZ_STANDIN"), ("SQRT_ZZ_DAG", "RZZ_STANDIN"), ("MPP", "ENUM_EXP_VAL")}
_PLACEHOLDER_PREFIXES = tuple(
    f"{alias}[{tag}]" for gate, tag in PHYSICAL_PLACEHOLDERS
    for alias in stim.gate_data(gate).aliases
)
T_PROXY_ERROR = (
    "Cannot execute a true-T placeholder as a Clifford gate. "
    "Use builder.to_clifft_text() with ClifftSampler or the Born evaluator."
)


def has_t_proxy(circuit: stim.Circuit) -> bool:
    """Detect builder T proxies without expanding repeats or matching Born parser tags."""
    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            if has_t_proxy(op.body_copy()):
                return True
        elif op.name in _PHYSICAL and op.tag.upper() == _PHASE_TAG.upper():
            return True
    return False


def reject_t_proxy(circuit: stim.Circuit) -> None:
    """Guard direct Clifford execution before a tag can be lost."""
    if has_t_proxy(circuit):
        raise ValueError(T_PROXY_ERROR)


def is_placeholder(op: stim.CircuitInstruction) -> bool:
    return (op.name, op.tag.upper()) in PHYSICAL_PLACEHOLDERS


def has_placeholder_text(text: str) -> bool:
    """Check physical input before ordinary Stim tags are stripped."""
    return "[" in text and any(
        line.lstrip().upper().startswith(_PLACEHOLDER_PREFIXES) for line in text.splitlines()
    )


def physical_block(text: str, width: int) -> stim.Circuit:
    """Validate the entire block before changing the circuit or tracker."""
    circuit = stim.Circuit()
    for number, line in enumerate(text.splitlines(), 1):
        words = line.partition("#")[0].split()
        if not words:
            continue
        gate = words[0].upper()
        if gate in _PROXY:
            words[0] = f"{_PROXY[gate]}[{_PHASE_TAG}]"
        try:
            op = stim.CircuitInstruction(" ".join(words))
        except ValueError as exc:
            raise ValueError(f"Unsupported unitary instruction on line {number}: {exc}") from exc
        if op.tag and gate not in _PROXY:
            raise ValueError("Tags are reserved in physical unitary text")
        if op.name != "TICK":
            targets = op.targets_copy()
            if (not stim.gate_data(op.name).is_unitary or not targets
                    or any(t.is_measurement_record_target or t.is_sweep_bit_target for t in targets)):
                raise ValueError(f"Expected a unitary gate with quantum targets on line {number}")
        circuit.append(op)
    if not len(circuit) or circuit.num_qubits > width:
        raise ValueError("Expected a non-empty block on qubits in the tracker")
    # Stim parses anti-Hermitian products such as SPP X0*Z0 but rejects
    # them at tableau construction. Check before committing a TICK or proxy.
    if any(op.name in ("SPP", "SPP_DAG") for op in circuit):
        stim.Tableau.from_circuit(circuit)
    return circuit


def phase_positions(block: stim.Circuit, offset: int) -> dict[int, stim.CircuitInstruction]:
    # Take positions after Stim has fused adjacent targets. The builder starts
    # each block at a layer boundary so the first gate cannot fuse backwards.
    return {offset + i: op for i, op in enumerate(block) if op.tag == _PHASE_TAG}


def check_noiseless_tags(block: stim.Circuit) -> None:
    for op in block:
        if isinstance(op, stim.CircuitRepeatBlock):
            check_noiseless_tags(op.body_copy())
        elif is_placeholder(op):
            raise ValueError("noiseless=True would overwrite a physical gate tag. "
                             "Build a clean circuit without applying a noise injector.")


def clifft_lines(
    circuit: stim.Circuit, phases: dict[int, stim.CircuitInstruction], *, strip_tags: bool = True,
) -> Iterator[str]:
    """Restore only phase gates recorded by this builder and strip Stim tags."""
    for i, expected in phases.items():
        if i >= len(circuit) or circuit[i] != expected:
            raise ValueError("The recorded T gate proxy was moved or modified")
    for i, op in enumerate(circuit):
        if isinstance(op, stim.CircuitRepeatBlock):
            yield f"REPEAT {op.repeat_count} {{"
            yield from clifft_lines(op.body_copy(), {}, strip_tags=strip_tags)
            yield "}"
        elif i in phases:
            yield _PHYSICAL[op.name] + " " + " ".join(str(t.value) for t in op.targets_copy())
        else:
            if is_placeholder(op):
                raise ValueError(f"Unresolved physical gate placeholder {op.name}[{op.tag}]")
            args = op.gate_args_copy()
            if strip_tags and op.tag:
                op = stim.CircuitInstruction(op.name, op.targets_copy(), args)
            text = str(op)
            if args and stim.gate_data(op.name).is_noisy_gate:
                # Stim display text rounds probabilities to six significant digits.
                prefix, _, rest = text.rpartition("(")
                text = prefix + "(" + ",".join(map(repr, args)) + ")" + rest.partition(")")[2]
            yield text
