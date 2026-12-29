# Atomic Operation Trace

A builder keeps the connection between each successful atomic operation and
the Stim target groups it emitted. Use this connection to count work, inspect
a detector or select one operation in a detector slice. Building an experiment
still returns a `stim.Circuit`. Recording adds no tags, gates or TICKs to it.

Start with [operation counts](#count-operations-and-gates) or
[inspect a shared tick](#inspect-a-shared-tick).
The [detector slice examples](#export-detector-slices) reuse that
Hadamard circuit. [Code structure](#inspect-code-structure-without-building-a-circuit)
can be inspected separately.

## Count operations and gates

```python
from lightstim.protocols.memory import MemoryExperiment
from lightstim.qec_code.surface_code.rotated import RotatedSurfaceCode

exp = MemoryExperiment(qec_patch=RotatedSurfaceCode(distance=3), rounds=5)
circuit = exp.build()
ops = exp.atomic_operations   # also available as exp.builder.atomic_operations

assert len(ops) == 3
assert ops.count_by_type()["syndrome_extraction"] == 1
assert ops.count_by_type(expand_rounds=True)["syndrome_extraction"] == 5
assert ops[1].gate_counts()["CX"] == 120
assert ops.summary()["unassigned_gates"] == 0
ops.validate(circuit)
```

This build has three operations — initialization, five rounds of syndrome
extraction in one call and final readout. `expand_rounds=True` counts each
requested round. A zero-round extraction contributes no operation.
Gate counts use Stim target groups, so `CX 0 1 2 3` contributes two CX gates.
Neither count measures hardware duration.

Each access takes a snapshot. Keep it alongside the circuit returned by the
same build. Subsequent builds and edits do not change that snapshot.
When using [`CircuitBuilder`](ir.md#inspect-a-completed-build) directly,
call `builder.to_stim_circuit()` before reading `builder.atomic_operations`
so the trace includes finalized observables. Discard partial state after
a failed build.

For a [physical T or T_DAG block](ir.md#3-circuitbuilder--circuit-construction),
the trace counts the corresponding tagged S or S_DAG gates in the tracking
circuit. Use `builder.to_clifft_text()` to get the physical instructions.
Calling Stim directly on the drawing executes the Clifford placeholders.

## Inspect a shared tick

The last two SWAPs of this logical Hadamard share tick 19 with the first
eight resets of the following syndrome extraction. `ops.at_tick(19)`
returns both operations. Each physical gate carries its owner's ID.

The function below returns only a circuit. `capture_builders()` collects
the builders created inside its context, in order. This particular function
creates one builder. For multiple builders, choose the one that produced
the circuit you want to inspect.

```python
from lightstim.ir.trace import capture_builders
from lightstim.protocols.fold_transversal import build_gate_verification_circuit
from lightstim.qec_code.surface_code.rotated import (
    RotatedSurfaceCode, RotatedSurfaceCodeExtractionBlock,
)

with capture_builders() as builders:
    circuit = build_gate_verification_circuit(
        3, ["fold_transversal_hadamard"], "Z", "X", rounds=2,
        code_patch_class=RotatedSurfaceCode,
        extraction_block_class=RotatedSurfaceCodeExtractionBlock,
    )
(builder,) = builders
ops = builder.atomic_operations
ops.validate(circuit)
h, extraction = ops.at_tick(19)
assert h.ticks[-1] == extraction.ticks[0] == 19
gates = ops.gates_at_tick(19)
assert [(g.name, g.qubits) for g in gates if g.operation_id == h.id] == [
    ("SWAP", (1, 3)), ("SWAP", (2, 9)),
]
assert [g.name for g in gates if g.operation_id == extraction.id] == ["R"] * 8
assert h in ops.for_qubit(1)
```

### Which measurements contribute to detector D12?

The second extraction emits D12. Its measurements come from both sides
of the Hadamard. The trace resolves Stim's relative `rec` offsets to absolute,
zero-based measurement indices.

```python
d = ops.inspect_detector(12)
assert d.emitted_by == extraction
assert d.measurements == (12, 16)
assert d.source_operations == (ops[1], extraction)
assert ops.for_measurement(16) == ops.for_detector(12)
assert 12 in ops.detectors_for_measurement(16)
```

`source_operations` follows the `rec` targets in order, including duplicates.
`ops.detectors_for_measurement(m)` returns the detectors in which m occurs
an odd number of times. `ops.observable_measurements(k)` returns the raw measurement indices
across all `OBSERVABLE_INCLUDE` instructions for k, before parity cancellation.
It omits Pauli targets. Logical history annotations finalized after an operation
can have no single emitter. Use `lightstim.evaluation.Evaluation` for parity,
sign, independence and completeness checks.

## Export detector slices

```python
from lightstim.visualize import visualize_detslice

view = visualize_detslice(circuit, trace=ops)
view.save_html("hadamard.html")
view  # display in a trusted notebook
```

Selecting either operation at tick 19 dims the other operation's gates on
the same diagram. Physical tick numbers and detector regions stay unchanged.
When an operation occupies nonconsecutive ticks, playback follows those
ticks. Exporting a range includes all physical ticks between the endpoints.
If the viewer cannot identify the gates in a Stim drawing, it shows the
original drawing without highlighting.

`visualize_detslice(circuit)` and `detslice_data("example.stim")` also accept
plain Stim. Without a trace, operation lists are empty and physical targets
remain available. For legacy labels, `visualize_detslice` accepts
`operations=` in place of `trace=`. A label range cannot verify ownership.

### Export JSON and render a single frame

```python
import json
from lightstim.visualize import annotate_detslice_gates, detslice_data

data = detslice_data(circuit, trace=ops)
path = data.write_json("hadamard.json")
payload = json.loads(path.read_bytes())
data.validate(payload)
frame = payload["frames"][19]
assert frame["operation_ids"] == [h.id, extraction.id]
assert payload["operations"][extraction.id]["ticks"][0] == 19
region = next(r for r in frame["regions"] if r["detector"] == 12)
assert region["paulis"] == [[0, "Z"], [1, "X"], [2, "X"]]

svg = str(data.drawing_circuit.diagram("detslice-with-ops-svg", tick=19))
annotated_svg = annotate_detslice_gates(svg, frame["glyphs"])
```

For data received from another tool, regenerate `data` from trusted inputs
and run `data.validate(payload)`. A mismatch raises `ValueError`.
Render `data.drawing_circuit` and pass the original Stim SVG to
`annotate_detslice_gates` before styling. The helper adds SVG groups with
source IDs only when it recognizes the complete layer. Keep simulation and
noise injection on the original circuit.

### Detector slice fields and display options

The `lightstim.detslice.v1` dictionary is also available via `data.to_dict()`.

* `num_ticks` counts Stim TICK instructions. Frame 0 precedes the first TICK.
  Each TICK advances the current frame by one. Consecutive TICKs preserve
  empty intervals. Stim omits the empty interval after a top-level final
  TICK. Use the actual `frames` array for display.
* `operations` and `gates` carry the trace's physical mapping. Several
  operations may share a frame. A no-gate event has an empty tick list.
* `frame["regions"]` comes from Stim detecting regions. Each detector's
  Pauli support is a list of qubit and axis pairs. Its basis can change
  between frames. Use the basis stored at the current tick.
* Each entry in `frame["glyphs"]` represents a drawing group with ordered
  qubits, source gate IDs and operation IDs. With `compact=True`, a plain
  measurement and a matching reset touching a wire exactly twice in one
  tick may share an MR tile. Both source IDs remain available. A Pauli
  target in `OBSERVABLE_INCLUDE` protects its wire for that tick. If the
  drawing would change the final qubit coordinates, visible intervals,
  measurement count or any detector or logical observable region, the
  original drawing is kept.
  This display option never inserts a TICK. The default drawing preserves
  the original grouping.
* `source` binds SHA-256 digests of the download, clean input, drawing
  circuit and optional trace, together with Stim version and drawing
  transform. Paths preserve exact bytes. Stim objects use UTF-8 Stim text.
  Pass `clean=` for a separate noiseless artifact. Matching requires the
  same noiseless schedule including annotations, final qubit coordinates
  and visible frame count. Keep tagged `REPEAT` and `SHIFT_COORDS`
  instructions intact because flattening can erase their tags.
  Explicit nonzero flip probabilities, including those on `MPAD`, are
  rejected in the clean input. Omit `clean` to let Stim remove noise.
  Stim text serialization can round high-precision coordinates. A trace
  built from the original object can reject a rounded file. To retain
  exact coordinates for validation, pass the original object.
  Different programs can produce the same circuit. Preserve the
  corresponding trace and experiment configuration.

## Inspect code structure without building a circuit

This example checks the same logical X representative before and after
registering a second patch.

```python
from lightstim.ir.qec_system import QECSystem
from lightstim.qec_code.surface_code.rotated import RotatedSurfaceCode
from lightstim.visualize import structure_data


def logical_x(operators):
    return next(op for op in operators
                if op["category"] == "logical" and op["basis"] == "X")


patch = RotatedSurfaceCode(distance=3)
local = logical_x(structure_data(patch)["operators"])
system = QECSystem()
system.add_patch(RotatedSurfaceCode(distance=3), name="left")
system.add_patch(patch, name="right", offset=(8, 0))
geometry = structure_data(system)
right = next(p for p in geometry["patches"] if p["id"] == "right")
mapping = dict(right["local_to_global"])
registered = logical_x(right["declarations"])
assert registered["sign"] == local["sign"]
assert registered["support"] == [[mapping[q], axis] for q, axis in local["support"]]
```

`structure_data(patch)` and `structure_data(system)` return
`lightstim.structure.v1` dictionaries. Patch scope uses the patch's IDs.
System scope includes global qubit coordinates, roles by patch, local to
global maps, registered operators, gauge and stabilizer activation, and
unregistered IDs retained for history. Operator IDs are scoped to this
snapshot. Signs and explicit Pauli factors are preserved. Local integer
IDs include NumPy integers. Invalid support keys are rejected at registration.

A system check can have several owners. Its `support` reflects the current
defect projection and `declared_support` retains the registered factors.
Each patch's `declarations` preserves its individual check and logical
definitions, including repeated checks with distinct syndrome sites.
The data API has no HTML viewer size limit. Capture a new snapshot at each
desired geometry change. The final system alone cannot reconstruct earlier
patch layouts.

## Trace reference

`lightstim.ir.trace.AtomicOperationTrace` is a read-only sequence of
`AtomicOperationRecord` objects. Operations, gate groups, ticks, measurements
and detectors use zero-based indices.

| Query | Meaning |
| --- | --- |
| `op.id`, `op.kind`, `op.rounds` | Semantic order, builder action and requested repetitions |
| `op.targets`, `dict(op.parameters)` | Explicit names such as a coupler or registered logical operand, and recorded builder options. Names may be absent |
| `op.logical_operation`, `op.logical_id` | Name and call ID from LogicalExecutor, when supplied. Several atomic operations may implement one logical call |
| `op.readout_id` | Groups events belonging to one staged readout |
| `op.qubits`, `op.gates`, `op.ticks` | Actual qubits, ordered physical groups and exactly the occupied ticks |
| `op.anchor_tick` | Number of TICKs at entry. A state event can have an anchor and no physical tick |
| `op.measurement_indices`, `op.detector_indices`, `op.observable_indices` | Produced measurements and emitted declarations |
| `ops.count_by_type()` | Operation counts by kind. Pass `expand_rounds=True` to count individual rounds |
| `ops.gates`, `ops.gate_counts()` | All noiseless target groups, including direct writes with unknown ownership |
| `ops.at_tick(t)` | Every operation with gates at t, in semantic order |
| `ops.gates_at_tick(t)`, `ops.for_qubit(q)` | Gates in physical order at t, or operations touching global qubit q |
| `ops.inspect_detector(d)` | Emitter, absolute measurement indices and source operations for detector d |
| `ops.detectors_for_measurement(m)` | Detector indices containing m an odd number of times |
| `ops.for_measurement(m)`, `ops.for_detector(d)` | Producer or emitter. Unassigned entries return `None` |
| `ops.observable_measurements(k)` | Absolute measurement indices for observable k, including duplicates |
| `ops.summary()` | Operation and physical counts, including gates without an assigned operation |
| `ops.validate(circuit)` | Check the noiseless schedule and the trace's append history. Raises `ValueError` on mismatch |
| `ops.to_dict()` | Detached JSON-compatible data, schema `lightstim.atomic-operation-trace.v1` |

Operation kinds include `initialize`, `syndrome_extraction`, `unitary_block`,
`data_readout`, `mid_data_readout`, `staged_data_readout`, `activate_coupler`,
`deactivate_coupler` and `combine_patches`. The last three change state without
physical gates. A protocol stage is an optional author-defined grouping of
operation IDs. It cannot be recovered reliably from a Stim circuit.

Staged readout preserves the single physical XYZ layer. Each nonempty stage
owns its own qubits and absolute measurement records. Coupler deactivations
are separate events. With legacy tracking the builder records one plain
readout followed by any deactivations in execution order.

Each `PhysicalGate` has an ID, tick, Stim name, ordered qubits, typed target
strings, gate arguments, tag, optional measurement index and optional
operation ID. CX direction is preserved. Each Pauli product is one group,
with its factors in order. Record and sweep references carry no physical
qubit ID. Stim's `MPAD` adds padding bits to the measurement record without
measuring physical qubits. Stim may fuse consecutive batches while the trace
keeps each group's owner.

Only committed output is indexed. Writes directly to `builder.circuit`
outside a recorded action have `operation_id=None`. Changing earlier gates
can invalidate inspection. Independent initial resets can be reordered
within one unique-target batch. The log stores compressed deltas, so
`len(ops)` and `count_by_type()` need no REPEAT expansion. Physical queries
expand lazily and reject more than 2,000,000 expanded instruction/target
units in either the final circuit or the cumulative recorded history. The
compressed history is checked against the output before expansion.
Large renders can consume substantial memory even below this limit.
