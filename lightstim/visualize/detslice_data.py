"""Versioned detector slices built directly from Stim and optional builder semantics."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import stim

from lightstim.ir._recording import _Delta
from lightstim.ir.trace import (
    AtomicOperationTrace, _Index, _check_size, _digest, _frame_count, _instructions, _same_schedule,
)


def _read(source):
    if isinstance(source, stim.Circuit):
        return source.copy(), _digest(source)
    raw = Path(source).read_bytes()
    return stim.Circuit(raw.decode("utf-8")), sha256(raw).hexdigest()


def _pairs(circuit, gates):
    """Only fold a wire touched by one plain measurement and one matching reset."""
    touches = defaultdict(list)
    for gate in gates:
        for qubit in gate.qubits:
            touches[gate.tick, qubit].append(gate)
    # A Pauli term in OBSERVABLE_INCLUDE reads the wire at that exact
    # point. Unlike rec targets, it cannot commute through the reset.
    # Conservatively leave this wire alone for the entire tick.
    if circuit.num_observables:
        tick = 0
        for op in _instructions(circuit):
            if op.name == "TICK":
                tick += 1
            elif op.name == "OBSERVABLE_INCLUDE":
                for target in op.targets_copy():
                    if target.qubit_value is not None:
                        touches.pop((tick, target.qubit_value), None)

    merged = {}
    for pair in touches.values():
        if len(pair) != 2:
            continue
        m, r = pair
        if (m.name, r.name) in (("M", "R"), ("MX", "RX"), ("MY", "RY")):
            if m.targets == r.targets == (str(m.qubits[0]),):
                merged[m.id] = (f"M{r.name}", r)
                merged[r.id] = None
    return merged


def _compact(circuit, merged):
    """Split batches in place. Never move a measurement across another record."""
    if not merged:
        return circuit
    out = stim.Circuit()
    index = 0
    for op in circuit.flattened():
        if op.name in ("TICK", "QUBIT_COORDS", "DETECTOR", "OBSERVABLE_INCLUDE"):
            out.append(op)
            continue
        groups = op.target_groups()
        if op.name in ("M", "MX", "MY", "R", "RX", "RY"):
            for i, group in enumerate(groups, index):
                if i not in merged:
                    out.append(op.name, group, op.gate_args_copy(), tag=op.tag)
                elif merged[i] is not None:
                    out.append(merged[i][0], group)
        else:
            out.append(op)
        index += len(groups)
    return out


def _compatible_drawing(clean, drawing):
    # Flattening can expose a trailing TICK or change repeated QUBIT_COORDS.
    if (_frame_count(drawing) != _frame_count(clean)
            or drawing.num_measurements != clean.num_measurements
            or drawing.get_final_qubit_coordinates() != clean.get_final_qubit_coordinates()):
        return False
    try:
        return clean.detecting_regions() == drawing.detecting_regions()
    except ValueError:
        # A display optimization must not make an otherwise usable input fail.
        return False


def _frames(circuit, gates, merged):
    count = _frame_count(circuit)
    frames = [dict(tick=i, operation_ids=set(), glyphs=[], regions=[]) for i in range(count)]
    for gate in gates:
        if gate.id in merged and merged[gate.id] is None:
            continue
        name, sources = gate.name, (gate,)
        if gate.id in merged:
            name, reset = merged[gate.id]
            sources = (gate, reset)
        ops = sorted({g.operation_id for g in sources if g.operation_id is not None})
        frame = frames[gate.tick]
        frame["operation_ids"].update(ops)
        frame["glyphs"].append(dict(name=name, qubits=list(gate.qubits),
                                    operation_ids=ops, source_gate_ids=[g.id for g in sources]))
    for frame in frames:
        frame["operation_ids"] = sorted(frame["operation_ids"])

    for detector, regions in circuit.detecting_regions(targets=["D"]).items():
        for tick, pauli in regions.items():
            factors = [[q, "_XYZ"[pauli[q]]] for q in pauli.pauli_indices()]
            axes = {axis for _, axis in factors}
            frames[tick]["regions"].append(dict(
                detector=detector.val, basis=axes.pop() if len(axes) == 1 else "mixed",
                paulis=factors))
    return frames


def _json(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode()


class DetsliceData:
    """Portable snapshot. Render drawing_circuit with detslice-with-ops-svg."""

    def __init__(self, drawing, payload):
        self._drawing = drawing.copy()
        self._payload = _json(payload)

    @property
    def drawing_circuit(self) -> stim.Circuit:
        return self._drawing.copy()

    def to_dict(self) -> dict:
        """Return detached data suitable for JSON transport."""
        return json.loads(self._payload)

    def write_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_bytes(self._payload)
        return path

    def validate(self, payload: dict):
        """Check an external payload against this freshly generated snapshot."""
        if _json(payload) != self._payload:
            raise ValueError("Detector slice data does not match the source snapshot.")


def detslice_data(circuit: stim.Circuit | str | Path, *,
                  trace: AtomicOperationTrace | None = None, compact: bool = False,
                  clean: stim.Circuit | str | Path | None = None) -> DetsliceData:
    """Return noiseless physical gates, per-tick Pauli support and optional ownership.

    Paths bind the original bytes. Stim objects bind their Stim text. Supply
    clean when a separately exported noiseless circuit is available. The
    optional compact drawing joins compatible measurement/reset pairs without
    changing the source gates, their IDs, the TICKs, or the download.
    """
    raw, raw_hash = _read(circuit)
    stripped = raw.without_noise()
    if clean is None:
        clean, clean_hash = stripped, _digest(stripped)
    else:
        clean, clean_hash = _read(clean)
        if not _same_schedule(stripped, clean.without_noise()):
            raise ValueError("Clean and source circuit schedules differ.")
        # Stim treats explicit zero error arguments such as M(0) as noiseless.
        for op in _noisy_instructions(clean):
            raise ValueError(f"Expected a noiseless clean circuit, got {op.name}.")

    _check_size(clean)
    trace_hash = None
    operations = []
    if trace is not None:
        trace.validate(clean)
        snapshot = trace.to_dict()
        trace_hash = sha256(_json(snapshot)).hexdigest()
        operations = snapshot["operations"]
        gates = trace.gates
        gate_data = snapshot["gates"]
    else:
        gates = _Index((), (_Delta(stripped, None),), stripped).gates
        gate_data = [gate.to_dict() for gate in gates]
    merged = _pairs(clean, gates) if compact else {}
    drawing = _compact(clean, merged)
    if merged and not _compatible_drawing(clean, drawing):
        drawing, merged = clean, {}
    source = dict(circuit_sha256=raw_hash, clean_sha256=clean_hash,
                  drawing_sha256=_digest(drawing), trace_sha256=trace_hash,
                  transform="mr.v1" if merged else "identity", stim_version=stim.__version__)
    return DetsliceData(drawing, dict(
        schema="lightstim.detslice.v1", source=source, num_ticks=clean.num_ticks,
        operations=operations, gates=gate_data, frames=_frames(drawing, gates, merged)))


def _noisy_instructions(circuit):
    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            yield from _noisy_instructions(op.body_copy())
        elif op.name == "MPAD":
            # Stim can strip this flip probability even when the gate is
            # not classified as noisy. An explicit zero is still clean.
            if any(op.gate_args_copy()):
                yield op
        elif stim.gate_data(op.name).is_noisy_gate:
            if not op.num_measurements or any(op.gate_args_copy()) or op.name.startswith("HERALDED"):
                yield op
