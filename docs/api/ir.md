# LightStim IR Layer API Reference

The IR layer (`lightstim/ir/`) is the engine of LightStim. It provides three interlocking
abstractions: **QECPatch** (code geometry + physics), **QECSystem** (global canvas), and
**CircuitBuilder + SyndromeTracker** (circuit construction + automatic detector generation).

Use the [Atomic Operation Trace guide](atomic_operations.md) to connect
builder calls to Stim gates, measurements, detector declarations and slices.

---

## 1. `QECPatch` — Code Definition

**Module:** `lightstim.ir.qec_patch`

Abstract base class for all QEC codes. Subclass it to define a new code family.

### Key Attributes

| Attribute | Type | Description |
|---|---|---|
| `qubit_coords` | `Dict[int, (float,float)]` | `uid → (x, y)` for all qubits |
| `index_map` | `Dict[(float,float), int]` | `(x, y) → uid` reverse lookup |
| `data_indices` | `Set[int]` | UIDs of data qubits |
| `syndrome_indices` | `Set[int]` | UIDs of all syndrome (ancilla) qubits |
| `syndrome_indices_x` | `Set[int]` | UIDs used for X-syndrome readout |
| `syndrome_indices_z` | `Set[int]` | UIDs used for Z-syndrome readout |
| `stabilizers` | `List[Dict]` | See stabilizer record format below |
| `gauges` | `List[Dict]` | Optional subsystem gauge generators; same record format. `stabilizers` then declares their centre. |
| `logical_ops` | `List[Dict]` | See logical op record format below |
| `num_logicals` | `int` | Number of logical qubits (must set in `build()`) |

### Stabilizer record format

```python
{
    "pauli":       {uid: "X"/"Z"/"Y", ...},  # data qubit support
    "type":        "X" | "Z" | "Mixed",
    "data_indices": [uid, ...],              # same as pauli keys, sorted
    "syn_coord":   (float, float) | None,    # coordinate of ancilla, if any
    "syn_idx":     int | None,               # uid of ancilla, if any
}
```

### Methods to call in `build()`

```python
uid = self.add_qubit(x, y, role)
# role: 'data' | 'syndrome' | 'syndrome_x' | 'syndrome_z'
# 'syndrome' is a shared/role-neutral ancilla. Add it to the relevant
# syndrome_indices_x/z sets when the schedule uses it in those roles.
# Returns the assigned integer uid.

self.create_stim_stabilizer(
    target_dict,     # {(x, y): "X"/"Z"/"Y", ...}  — data qubit coords + Pauli type
    syn_coord,       # (x, y) of the ancilla
    type,            # "X" or "Z"
)
# Appends one entry to self.stabilizers.

self.create_stim_gauge(target_dict, syn_coord=None, type=None)
# Appends one entry to self.gauges. Gauge generators may anticommute.
# Centre stabilizers inferred from gauge outcomes can have syn_coord=None.

self.create_stim_logical(
    target_dict,     # {(x, y): "X"/"Z"/"Y", ...}
    op_type,         # "X" or "Z"
)
# Appends one entry to self.logical_ops.
```

### Abstract methods to implement

```python
def _process_params(self):
    # Validate self.params (called by __init__ before build).
    ...

def build(self):
    # Register all qubits, stabilizers, logical_ops, set num_logicals.
    ...
```

### Geometry helpers

```python
patch.shift_coords(dx, dy)         # Translate all qubit coords in place.
patch.transpose_coords()           # Reflect across y=x (swaps x↔y).
patch.rotate_coords(theta, center) # Rotate by theta radians (CCW).
patch._get_bounds()                # → (min_x, max_x, min_y, max_y)
patch.get_info()                   # → dict of code metadata
```

### Interactive visualization

```python
from lightstim.qec_code.surface_code.rotated import RotatedSurfaceCode

patch = RotatedSurfaceCode(distance=3)
view = patch.visualize()
view  # Last expression in a notebook cell displays the interactive HTML.
```

`visualize(*, title=None, overlays=None)` returns a `PatchVisualization` HTML
snapshot for a self-contained patch. The opening view shows the stabilizers
together. Switch layers to inspect X or Z checks and logical representatives,
or select an individual operator to see its signed Pauli string and physical
support. While inspecting an operator, click another check to switch directly.
The back button returns to the overview you started from.
Filled circles mark data qubits and hollow circles mark syndrome qubits.
Click a qubit for its ID, coordinates, and role. While inspecting an operator,
selecting a syndrome qubit associated with one active check also focuses that check.
X uses coral, Z uses blue,
and Y uses green. For mixed operators, individual factors remain visible
in the inspector. Logical X and Z layers follow the declared logical labels,
including mixed physical representatives. A double ring marks an overlap
with an anticommuting logical representative. Gauge generators have their own
category. A noncollinear weight-three check forms a triangle over its three
support sites. A weight-two boundary check can also form a triangle when it
has an off-axis syndrome qubit. The hollow vertex marks the measurement site
and the displayed Pauli string contains the two support sites.

The QuTone website repository keeps the shared palette and legend in the
**Code Structure visual reference** section of `qpz/README.md`.

The viewer accepts at most **500 registered qubits**, counting data and auxiliary
qubits together. Exactly 500 is allowed; larger patches raise `ValueError` before
generating or saving HTML. This keeps the interactive view small enough to inspect.

Standalone patch operators use integer IDs with coordinates stored in the patch
(or a signed `stim.PauliString` over those IDs). To inspect a coupler and its
cross-patch support, register it in a system and call `system.visualize()`.

```python
view.save_html("patch.html")  # Save one standalone file for viewing or sharing.
html = view.html             # Full document as a Python string; also str(view).
```

In a notebook, either leave `view` as the final expression or call
`display(view)`. Each output uses an isolated iframe so several views can coexist
without conflicting HTML IDs, scripts or styles. The notebook frontend must
allow trusted HTML/JavaScript output. The saved HTML opens directly in a browser;
no server, extension, or Python process is needed to view it. IPython is not a
required dependency for constructing or saving a view.

Optional `overlays` are explicit caller annotations: a sequence of dictionaries
with a display `name`, a collection of existing `qubits`, and an optional
six-digit hex `color`. They are empty by default and do not change the code.
Creating a view does not mutate the patch; regenerate it after changing geometry
or operators. This API displays code structure; circuit operations and detector
slices remain available through Stim's circuit diagrams.

See the executed [patch visualization notebook](../../notebooks/System/qec_patch_visualization.ipynb).

The Python regression tests run with `python -m pytest tests/visualize/`.
Optional browser regressions check filtering and independent notebook frames:

```bash
python -m pip install playwright
python -m playwright install chromium
python -m pytest tests/visualize/test_patch_html_browser.py
```

Browser tests skip when Playwright or its Chromium binary is not installed;
neither is a runtime dependency of the viewer.

---

## 2. `QECSystem` — Global Canvas

**Module:** `lightstim.ir.qec_system`

Aggregates multiple patches into one globally indexed system. Manages stabilizer
activation/deactivation and coupler lifecycle.

### Construction

```python
from lightstim.ir.qec_system import QECSystem

system = QECSystem()
```

### Visualizing a configuration

```python
from lightstim.qec_code.surface_code.rotated import RotatedSurfaceCode

system.add_patch(RotatedSurfaceCode(distance=3), name="left")
system.add_patch(RotatedSurfaceCode(distance=3), name="right", offset=(8, 0))
view = system.visualize(title="Two rotated surface code patches")
view.save_html("system.html")
view  # Interactive output in a trusted notebook
```

The snapshot uses registered global qubit IDs. Select a patch or coupler by name to highlight its
members. The overview shows active stabilizers.
The operator inspector also includes inactive declarations and indicates
their status. The logical count sums the declarations on registered patches.
Regenerate the snapshot after activating a coupler or changing a patch.
The same 500-qubit limit applies to the whole system, counting each global
qubit once. No circuit or round of syndrome extraction is needed.

For programmatic access, `lightstim.visualize.structure_data(system)` returns
the global geometry, each patch's local-to-global map and operator declarations.
Pass a `QECPatch` to inspect it in its own coordinates and qubit IDs. See
[Inspect code structure](atomic_operations.md#inspect-code-structure-without-building-a-circuit).

### Adding patches

```python
global_patch = system.add_patch(
    patch,          # QECPatch instance
    offset=(0, 0),  # (dx, dy) translation applied before registration
    name="p1",      # Unique string key. Auto-generated if None.
    is_active=True, # If True, patch's stabilizers immediately go active.
)
# Returns: deep copy of patch with all indices converted to global.
# Side effect: allocates global qubit indices; expands tracker/builder if registered.
```

### Key attributes (read after all patches added)

| Attribute | Description |
|---|---|
| `system.num_qubits` | Total qubit count (property) |
| `system.num_logicals` | Total logical qubit count |
| `system.data_indices` | Set of all data qubit global indices |
| `system.syndrome_indices` | Set of all syndrome qubit global indices |
| `system.qubit_coords` | `{global_idx: (x, y)}` |
| `system.index_map` | `{(x, y): global_idx}` |
| `system.index_to_owner_map` | `{global_idx: patch_name}` |
| `system.local_to_global_map` | `{patch_name: {local_idx: global_idx}}` |
| `system.stabilizers` | Master list of all stabilizer records (global indices) |
| `system.active_stabilizer_indices` | Set of stabilizer UIDs currently ON |
| `system.gauges` | Declared gauge records in global indices |
| `system.active_gauge_indices` | Active gauge inventory; unchanged when the measurement phase alternates |

### Active stabilizer properties

```python
system.active_stabilizers         # List of active stabilizer records
system.active_stabilizers_x       # X-type only
system.active_stabilizers_z       # Z-type only
system.active_gauges              # Declared gauges, independent of the round phase
system.active_gauges_x            # X-type only
system.active_gauges_z            # Z-type only
system.active_syndrome_indices    # Global indices of active syndrome qubits
system.active_syndrome_indices_x  # X-syndrome only
system.active_syndrome_indices_z  # Z-syndrome only
```

For subsystem patches, registration validates that S is the full centre of G
and that `num_logicals` is the protected count `n - (rank(G) + rank(S))/2`.
Ancillas belonging to active gauges are included in the active syndrome
properties. A patch without gauges retains the existing stabilizer-code path.

`SyndromeTracker.infer_gauge_fixed_stabilizers(system)` returns a derived
`PauliTableau` snapshot with measurement-record parities. It computes the
intersection of the tracked physical state and the gauge span, including
products of rows. The Builder automatically classifies subsystem state before
and after each physical measurement block; users do not update active
stabilizers between X/Z rounds. See
[subsystem state classification](#subsystem-state-classification) for initialization and
the supported scope.

### Define-by-run (dynamic patch addition)

Register tracker and builder first; subsequent `add_patch` calls auto-expand both:

```python
system.register_tracker(tracker)   # tracker.expand() called on add_patch
system.register_builder(builder)   # QUBIT_COORDS appended on add_patch
```

### Coupler management

```python
# Register a coupler (inactive by default)
coupler_patch = system.register_coupler(
    protocol,          # LogicalCouplerProtocol instance
    patch_names,       # List[str] — names of patches to couple
    name="coupler_12", # Optional explicit name
    **kwargs,          # Passed to protocol._build_coupler_geometry()
)

# Activate: replaces boundary stabilizers with joint coupler stabilizers
system.activate_coupler("coupler_12")

# Deactivate: restores original boundary stabilizers
system.deactivate_coupler("coupler_12")

# Remove: frees coordinate space for re-registration (call after deactivate)
system.remove_coupler("coupler_12")
```

---

## 3. `CircuitBuilder` — Circuit Construction

**Module:** `lightstim.ir.builder`

Constructs the Stim circuit step by step. Every method both emits circuit instructions
and updates the `SyndromeTracker`.

### Construction

```python
from lightstim.ir.builder import CircuitBuilder

builder = CircuitBuilder(tracker, system, if_detector=True)
```

### A. Setup

```python
builder.write_coordinates()
# Emits QUBIT_COORDS instructions for all qubits in system.
# Call once at the start, before any other instructions.
```

### B. Initialization

```python
builder.initialize(
    init_dict,     # {global_idx: "X"/"Y"/"Z"}  — which qubits, in which basis
    n,             # system.num_qubits (total qubit count for tableau padding)
    noiseless=False, # If True, tags resets as 'noiseless' (noise injector skips them)
)
# Emits: RX / R / RY for the respective qubits.
# Tracker: calls process_initialization() — adds rows to stabilizer tableau.
# Does NOT add a TICK automatically.
```

### C. Syndrome Extraction

```python
builder.apply_syndrome_extraction(
    circuit_chunk,  # stim.Circuit — exactly ONE round of stabilizer measurement
                    # ending in a contiguous M/MX syndrome readout layer
    rounds=1,       # Round 1: initialization boundary; round 2: steady transition;
                    # rounds 3+: verified state advancement or explicit updates
    noiseless=False,# Tag all instructions as 'noiseless'
    z_only=False,   # Suppress X-ancilla DETECTOR instructions (for Z-basis memory)
    measurement_blocks=None,
                    # Optional physical reset+Clifford+measurement blocks whose
                    # concatenation is one Builder-level SE round
)
# Emits: an explicit first round, an explicit second round when requested,
#        then verified or byte-identical rounds may be packed into REPEAT
# Tracker:
#   Back-propagates terminal measurements to construct detectors at the input boundary.
#   Forward-propagates reset stabilizers to write the output tableau and record parities.
#   Each physical block performs the same tracker update. After the complete
#   Builder-level round, Builder explicitly classifies/rebases the state basis.
#   Analyzes round 2 explicitly. A single-logical steady state is checked using
#   two probe rounds before advancing the remaining rounds together.
#   Accumulated logical-record deltas, history, and more complex transitions
#   require explicit tracker updates; byte-identical output can still use REPEAT.
```

**Critical constraint:** The `circuit_chunk` must use global qubit indices.
Build it from `system.active_stabilizers` (or `_x` / `_z` subsets) and
`system.index_map` to look up global indices.

#### Physical measurement blocks and round boundaries

A physical measurement block consists of input resets, Clifford gates, and
one commuting terminal measurement layer. An SE round groups one or more
such blocks. Terminal measurement targets, reset qubits, and patch-declared
syndrome ancillas have distinct roles: only syndrome ancillas are discarded
from the tracked output state. Measured data remains tracked with its
measurement-record parity.

For patches without subsystem gauges, Builder classifies the state after
the complete round: it promotes eligible rows for a single disposable-ancilla
block, rebases onto the code basis for multiple disposable-ancilla blocks,
or retains the physical state basis and validates the logical count for a
retained-data round. For subsystem gauges, classification instead runs
before the first physical block and after each block.

In Middle-Out extraction, the extraction block prepares representative data
qubits; memory initialization prepares only passive data. Builder finds a
Clifford frame where the active code checks are known, canonicalizes there
while preserving record parities, and maps the state back. Repeated rounds
use `REPEAT` only after both detector records and the tableau transition are
verified to repeat; otherwise Builder executes them explicitly.

#### Unitary encoding of a triangular color code

`ColorCodeLogicalOpSet.encode` maps a single physical input to the patch's
logical qubit. With `logical_basis="X"`, `"Y"` or `"Z"`, it prepares the
positive eigenstate on the input and initializes the other data wires.
Choose `method="cnot"` for either family at distances 3, 5 or 7.
The `"cz"` method supports CC7 and CC17 and is the default on those
patches. Elsewhere the default is `"cnot"`.

To encode a previously prepared state, first get the wire with
`ops.encoder_input(patch, method=method)`. Prepare the state there and
call `ops.encode(builder, patch, method=method)` without a basis. This
preserves entanglement with an external reference. The other data wires
must be inactive. Use the same method for both calls. For example, on
an isolated CC17 patch CNOT uses wire 0 and CZ uses wire 14.

```python
from lightstim.ir.builder import CircuitBuilder
from lightstim.ir.qec_system import QECSystem
from lightstim.ir.tracker import SyndromeTracker
from lightstim.qec_code.color_code import ColorCode, ColorCodeLogicalOpSet

system = QECSystem()
patch = system.add_patch(ColorCode(distance=5, lattice_family="488"), name="code")
builder = CircuitBuilder(SyndromeTracker(system.num_qubits, system.num_logicals), system)
ops = ColorCodeLogicalOpSet()
wire = ops.encode(builder, patch, logical_basis="Y", method="cnot")
builder.stabilizer_canonicalization()
```

Use the global patch returned by `add_patch`. Canonicalize the tracker
after preparing all active patches and before syndrome extraction.
The counts below include only two-qubit gates and their parallel layers.

| Family | Layout | Distance | Gates | Layers | Source |
| --- | --- | ---: | ---: | ---: | --- |
| 6.6.6 or 4.8.8 | Triangular, also superdense for 6.6.6 | 3 | 9 CX | 3 | [Sales Rodriguez et al., Methods](https://arxiv.org/html/2412.15165v1) |
| 6.6.6 or 4.8.8 | Triangular, also superdense for 6.6.6 | 3 | 9 CZ | 3 | [Sales Rodriguez et al., Fig. 2a](https://arxiv.org/pdf/2412.15165#page=3) |
| 4.8.8 | Triangular | 5 | 25 CX | 5 | [Peham et al., Table I](https://arxiv.org/pdf/2605.15266#page=14) |
| 4.8.8 | Triangular | 5 | 24 CZ | 5 | [Sales Rodriguez et al., Fig. 4a](https://arxiv.org/pdf/2412.15165#page=5) |
| 6.6.6 | Triangular or superdense | 5 | 29 CX | 5 | [Peham et al., Table I](https://arxiv.org/pdf/2605.15266#page=14) |
| 4.8.8 | Triangular | 7 | 48 CX | 5 | [Peham et al., Table I](https://arxiv.org/pdf/2605.15266#page=14) |
| 6.6.6 | Triangular or superdense | 7 | 63 CX | 6 | [Peham et al., Table I](https://arxiv.org/pdf/2605.15266#page=14) |

The CZ circuits preserve the single-qubit rotations and final Pauli
corrections in [Tsim](https://github.com/QuEraComputing/tsim/blob/b6fbb2dac2268ef4eafc77dcce4fd4675912e9ac/src/tsim/utils/encoder.py#L177-L261).
For CC7, the CX schedule applies the row operations in reverse order as
specified in "Design and optimization of state injection circuits" in
Sales Rodriguez et al. The remaining CX circuits use the depth-optimized encoder files in
[MQT QECC](https://github.com/munich-quantum-toolkit/qecc/tree/24782a883887448ca8de861f105feea8b48cb76d/scripts/encoding_circuits/best_circuits).
The encoders allow nonlocal gates and include no fault detection. A single fault may
propagate to multiple data qubits.

#### 4.8.8 middle-out memory

Use `ColorCode(distance=5, lattice_family="488", layout="rectangle")`
with `MemoryExperiment` in the X or Z basis. The reusable
`ColorCodeMiddleOutBlock` groups two alternating measurement layers into
a cycle. The 4.8.8 memory interface follows the
[Clorco round convention](https://github.com/quantumlib/chromobius/blob/30fd419025e7e61aa75a54708ec1dc9d8c3e0863/src/clorco/color_code/_midout_planar_color_code_circuits.py).
For `rounds=r` it performs `r - 1` intermediate measurements and ends with
one joint readout. At width 5 this yields `10 * (r - 1) + 21` records.
The 4.8.8 schedule requires one complete active patch. It marks each
measurement layer with `TICK[SE_start]` after reset, so tag-based noise
adds one data-noise channel per layer when `p_idle` is set. The existing
6.6.6 memory interface continues to count and tag complete cycles.

A block with a special terminal schedule can implement
`apply_memory_rounds(builder, *, rounds, data_basis)`. It emits operations
through the last fold and returns the final per-site basis map.
`MemoryExperiment` then performs the joint readout and applies the selected
noise model. The final rebase in the 4.8.8 block expresses known checks in
the unfolded code basis without inserting additional measurements.

The tracker derives detector and logical parities. The
[reference comparison](../../tests/color_code/data/README.md#488-middle-out)
aligns measurement records and checks the logical observable modulo detector
parities. Reusing an external decoder may require a logical frame conversion
and decoder-specific color coordinates.

### D. Unitary Blocks (gates between SE rounds)

```python
builder.apply_unitary_block(
    unitary_block,  # stim.Circuit or physical unitary text
    noiseless=False,
)
# Emits: TICK (if not already present) + the unitary block.
# Tracker: conjugates stabilizer/logical tableau by the unitary's symplectic matrix.
```

For a physical phase layer, write one instruction per line on qubits
already allocated in the system. This example assumes qubits 0 and 1.

```python
builder.apply_unitary_block("T 0\nT_DAG 1")
proxy = builder.to_stim_circuit()
physical_text = builder.to_clifft_text()
```

Text accepts Stim unitary gates on quantum targets, TICK, T and T_DAG.
The tracker follows `S[true-T]` and `S_DAG[true-T]` respectively. This is
a structural proxy convention. It makes no prediction about the nearest
Clifford for an arbitrary angle. Keep the original builder to export the
physical text. Editing a recorded phase or stripping its tag can break
that correspondence. For an ideal T layer omit the noise injector.
The option `noiseless=True` would replace these tags and is rejected.

Check candidate detectors and observable signs on the physical program.
If a detector is removed, rebuild or remap any decoder model to the same
ordered check set. A proxy completeness check alone cannot validate that
model for physical non-Clifford faults.

### E. Coupler activation

```python
builder.activate_coupler("coupler_12")   # Wrapper for system.activate_coupler()
builder.deactivate_coupler("coupler_12") # Wrapper for system.deactivate_coupler()
# Changes system.active_stabilizer_indices — takes effect at next apply_syndrome_extraction.
```

### F. Data Qubit Readout

```python
builder.apply_data_readout(
    final_measurements,  # {global_idx: "X"/"Y"/"Z"} — defaults to all data in Z
    noiseless=False,
    z_only=False,        # Must match z_only used in apply_syndrome_extraction
)
# Emits: MX / MY / M for the specified qubits.
# Tracker: calls process_data_measurement() — resolves remaining stabilizers into
#          DETECTOR instructions and logicals into OBSERVABLE_INCLUDE.
```

### G. Canonicalization (before SE, after encoding)

```python
builder.stabilizer_canonicalization()
# Re-organizes tracker tableau into stabilizer vs. logical subspaces
# using the code's canonical stabilizer basis.
# Call after encoding (unitary gates), before first SE round.

builder.logical_canonicalization(canonical_logicals)
# canonical_logicals: {logical_index: pauli_vector (2n,)}
# Call after stabilizer_canonicalization() to choose preferred logical representatives.
```

### H. Noise Injection

```python
noisy_circuit = builder.build_noisy_circuit(
    noise_params,        # NoiseConfig
    noise_model,         # str — includes 'circuit_level' and 'circuit_level_with_idling'
)
# Returns a new stim.Circuit with noise channels injected.
# Does NOT modify builder.circuit in place.
```

### I. Patch combination

```python
combined = builder.combine_patches(
    patch_names=["source", "extension"],
    output_patch=output_template,
    name="source",
)
```

`output_patch` is a locally indexed `QECPatch` template whose coordinates
are already in the global frame. The operation adopts existing qubit IDs
and returns a fresh global patch view. It emits no gates or measurements;
the component checks must already match the output checks, including
syndrome locations, and be known by the tracker.

The initial scope is one ordinary source patch plus one or more active
zero-logical couplers, with the protected logical count unchanged.
Subsystem or disabled geometry, pending absorbed logicals, and external
overlapping couplers are unsupported. Validation completes before changes
are committed. The output registration replaces the component registrations
and their coupler restoration histories; use the returned view instead of
old patch handles.

The output logical operators are checked for commutation and canonical X/Z
pairing. This adoption API does not infer a logical map between the old and
new code: the physical protocol must establish that correspondence. The
rotated enlargement operation supplies a fixed target and is tested as a
logical identity channel using an entangled reference patch.

### Full call sequence

```
write_coordinates()
initialize(data_qubits, n)
[stabilizer_canonicalization()]          ← only needed after encoding gates
apply_syndrome_extraction(se_block, rounds=d)
[apply_unitary_block(gate_circuit)]      ← only for logical gates mid-circuit
[activate_coupler / deactivate_coupler]  ← only for lattice surgery
apply_data_readout(final_measurements)
noisy_circuit = build_noisy_circuit(noise_params, noise_model)
```

### Inspect a completed build

Finalize the circuit before taking a snapshot so it includes any logical
history observables added at export.

```python
circuit = builder.to_stim_circuit()
ops = builder.atomic_operations
ops.validate(circuit)
print(ops.count_by_type())
print(ops.gate_counts())
```

`experiment.atomic_operations` gives the same read-only sequence after
`experiment.build()` on a `QECExperiment`. Each record describes a
successful atomic operation. For a specific tick, `ops.at_tick(t)` finds
all operations with gates there and `ops.gates_at_tick(t)` gives the
physical gates in order. Use `ops.inspect_detector(d)` to find both the
operation that emitted detector d and the producers of its measurements.

---

## 4. `SyndromeTracker` — Automatic Detector Generation

**Module:** `lightstim.ir.tracker`

Maintains the symplectic tableau (stabilizers + logicals) and generates DETECTOR /
OBSERVABLE_INCLUDE instructions automatically. You rarely call tracker methods directly —
`CircuitBuilder` wraps all of them.

### Construction

```python
from lightstim.ir.tracker import SyndromeTracker

tracker = SyndromeTracker(
    num_qubits,               # Initial system size
    expected_num_logicals=0,  # Initial encoded-state declaration
    post_select_detector_coords=None,  # Set[Tuple[float,...]] — coords where detectors get post-select tag
    logical_tracking="slabs",  # Default; "legacy" is an explicit regression control
)
```

The default `slabs` mode uses three tableaus: `stabilizers` (S), `logicals`
(L), and `absorbed_logicals` (L_absorbed, an alias of `absorbed_ops`). Each row
carries its Pauli operator and measurement-record parity. S is partitioned into
`S_bare`, the known constraints in the current code/gauge role space, and
`S_dressed`, its remaining directions carrying protected information.

Projection updates all three tableaus, choosing a bare S pivot before a
dressed S pivot or an L pivot. Mid-measurement refresh canonicalizes L and
selects its surviving complement once. After propagation into the output
frame, S is classified against the declared code space. L_absorbed is rebuilt
from the current dressed directions independent modulo S_bare and L; it is
redundant state information, not a separate source of observables. Previously
closed logical relations remain in `logical_history`.

Destructive readout projects each declared measurement stage jointly and
computes the full intersections of the surviving bare and total state spaces
with the measured span. This also closes products whose individual rows are
not readable. Observable emission uses S_dressed and L, while preserving
already established record-only relations and exact postselection constraints.
Initialization, emission, and postselection remain integrated with the existing
builder paths.
`TwoPatchLSExperiment`, `CNOTLSExperiment`, and `RotatedSurfacePPMExperiment`
also use this default. `logical_tracking="legacy"` is retained only for explicit
regression comparisons, not as a protocol-dependent choice.

`CircuitBuilder` supplies continuing active checks from the existing
`QECSystem.active_stabilizers` and active-qubit set. Direct tracker callers can
pass `active_stabilizers=` to `process_data_measurement`; these rows declare
the continuing code, not known eigenvalues. Omission means no continuing-code
declaration. An active check's record expression is reconstructed from S.

Protocols that combine a split with final data readout declare their tracking
boundaries through `DataReadoutStage` and `apply_staged_data_readout`. These
stages preserve the original physical measurement layer, record order, TICKs,
and noise placement. The tracker does not infer corridor or patch ownership.
See the [algorithm and API contract](slabs_tracker.md).

### Key state

| Attribute | Type | Description |
|---|---|---|
| `tracker.stabilizers` | `PauliTableau` | Rows = current stabilizer generators (GF(2) symplectic) |
| `tracker.logicals` | `PauliTableau` | Rows = current logical operators |
| `tracker.absorbed_logicals` | `PauliTableau` | Current dressed representatives modulo S_bare and L; redundant with S/L |
| `tracker.total_measurements` | `int` | Running count of all measurements so far |
| `tracker.expected_num_logicals` | `int` | Current known protected rank, `rank(S,L) - rank(S_bare)`, in default mode |
| `tracker.num_qubits` | `int` | System size (expanded by `expand()`) |

### Methods called by `CircuitBuilder` (you usually don't call these directly)

```python
tracker.process_initialization(init_tableau)
# Adds rows from |0⟩/|+⟩/|Y⟩ initialization to stabilizer tableau.

tracker.process_mid_measurement(
    circuit,
    forward_symplectic_matrix,
    back_propagated_paulis,
    reset_paulis,
    measurement_qubit_indices=measurement_qubit_indices,
    measurement_bases=measurement_bases,
    measurement_coords=measurement_coords,
    discarded_measurement_qubit_indices=syndrome_ancilla_indices,
    no_detector_mask=no_detector_mask,
)
# Handles one physical measurement block: emits input-boundary detectors,
# forward-propagates the post-measurement state, and writes the output tableau
# with record parities. Returns rows eligible for later logical classification;
# Builder decides when to classify them at a protocol boundary.

tracker.promote_stabilizer_rows_to_logicals(row_indices)
tracker.rebase_stabilizers_onto_code_basis(system)
# Pure tableau-basis operations requested by CircuitBuilder at its chosen
# protocol boundary. They are not part of the physical measurement update.

tracker.process_data_measurement(circuit, final_paulis, idx_to_coord_map, syndrome_qubit_indices)
# Final readout: resolves remaining rows into DETECTOR + OBSERVABLE_INCLUDE.

tracker.process_unitary_block(circuit_chunk)
# Conjugates tableau by the unitary's symplectic matrix (forward evolution).
```

### Methods you may call directly

```python
tracker.expand(delta)
# Add delta new qubits to the tracker (for define-by-run).
# Call BEFORE using new qubit indices in any circuit instruction.

tracker.set_expected_logicals(k)
# Update the expected logical count mid-circuit (e.g. after a logical is consumed).

tracker.reset_records_for_qubits(qubit_indices)
# Clean tracker state for qubits being re-initialized mid-circuit.
# Preserves operators with mixed support; removes operators supported only on target qubits.
```

### The Logical Count Guardrail

At Builder-requested classification checkpoints and SE-round boundaries,
the stabilizer-code path checks:

```
tracker.num_absorbed_dof() + tracker.logicals.count == tracker.expected_num_logicals
```

If this fails, it raises `RuntimeError` with the checkpoint and actual versus
expected counts. Common causes:

| Error pattern | Likely cause |
|---|---|
| Too many logical constraints | Coupler data qubits accidentally initialized (see gotchas 1-A) |
| Missing logical constraints | Wrong SE circuit (ancilla indices don't match system) |
| `commutes with all rows but is linearly independent` | Data qubit not initialized before SE |

### Historical logical relations and default observable export

The live logical-DOF census is different from the number of historical
measurement parities available for evaluation. A joint logical measurement
can expose an additional deterministic record relation even when it does
not increase the number of encoded qubits.

When a mid-measurement dependency uses logical-tableau rows, the tracker
stores its complete record XOR in `tracker.logical_history` **before**
writeback changes the live representatives. These immutable
`LogicalHistoryRelation` entries have absolute zero-based `records`, a
`measurement_index`, and capture-time `logical_indices`. Those logical
indices are provenance, not stable logical-qubit identifiers. The archive
is separate from `absorbed_ops`, which remains an operator-only DOF ledger.
Random measurements do not create deterministic historical relations.

Finished protocol circuits export all captured historical relations by
default. The export step preserves existing observable IDs and record
supports; new IDs are appended after them. For a custom builder workflow, finalize after the
last physical operation and native readout:

```python
circuit = builder.to_stim_circuit()
# Noise injection through the builder also finalizes before making a noisy copy.
```

`builder.circuit` is the mutable construction buffer, not a finalization
call. `to_stim_circuit(include_logical_history=False)` is an explicit legacy
selection option when used before any export; it does not remove targets
already exported. Avoid finalizing a protocol in the middle of construction.

The default does **not** prune a relation because it is linearly dependent
on other observables or detectors. Such relations can represent distinct
evaluation targets. Exact duplicate history supports are emitted once, and
repeated finalization on the same circuit is idempotent. New annotations
carry the Stim tag `logical-history`; use
`lightstim.ir.logical_history.logical_history_observable_indices(circuit)`
to identify them. The live logical-DOF census is unchanged.

Finalizing a saved complete copy with the same native annotations reuses the
history IDs assigned to the original, including when the original was exported
first and the copy is later passed to `build_noisy_circuit(circuit=...)`.
Native reservations are preserved. If a custom copy adds a native observable
at a previously assigned history ID, that copy receives a fresh history ID
instead of overwriting or XORing into the native target.

For an explicit basis-extension audit, use the following on a completed
construction buffer **before** its default export:

```python
new_ids = builder.append_logical_history_observables(independent_only=True)
audit_circuit = builder.to_stim_circuit(include_logical_history=False)
```

This optional policy adds only directions independent modulo the joint span
of existing detectors and observables. Its elimination uses sparse record
supports rather than integers whose size grows with the absolute record index.
Before either export policy, Stim verifies that the
archived parities are deterministic in the supplied physical circuit. The
unsigned tracker does not assert that their ideal XOR is zero: Stim's
reference sample supplies the fixed offset, including an ideal value of one.
Unknown record sentinels are rejected rather than interpreted as zero.

For unrotated distance-3 two-patch Z/Z preparation, one-round ZZ surgery,
and Z/Z readout, native DET+OBS rank is 50; exporting the history adds one
observable, reaching the full fixed-input parity rank of 51. With Z/X
preparation and X/Z readout, the teleportation circuit already has full rank
49 and keeps its one observable. Tests compare row spaces against Stim's
record-only flow generators, not merely observable counts.

Canonical basis changes preserve known record expressions, including empty
expressions for known preparation constraints. Unknown eigenvalues remain
explicitly unknown. The tracker keeps stabilizer-role metadata separately
from record emptiness, so a known code check is not mistaken for a fresh
logical preparation. The optimized repeated-round tracker advance declines
blocks whose logical records accumulate across rounds; those blocks use
explicit updates so later history capture can still access their complete
record expressions. A physical Stim `REPEAT` can still be retained.

Preserving known canonical constraints can also restore previously omitted
closure detectors. This is separate from appending historical observables:
CrossLS, for example, can acquire additional checks, a different native
observable representative modulo those checks, and a stronger hybrid
postselection condition. Its previous acceptance/LER data must not be reused
as results for the updated annotations without reevaluation.

The archive covers the logical-dependent mid-measurement path; it is not
a claim of complete history generation for arbitrary circuits or unsupported
protocols. Protocol intent still determines which available observables to
score. Exporting new IDs changes that evaluation task: regenerate DEMs and
decoder artifacts, and rescore/redecode (or rerun) affected experiments.
Distillation is one example of an explicit task policy: its analysis helpers
retain the native distilled output and outer-code postselection checks.
Additional history targets remain in the circuit but are not automatically
made into acceptance checks. This choice is separate from circuit export.

### Subsystem state classification

For a declared subsystem code, let `S` be its stabilizer centre, `G` its
gauge span, and `T` the complete tracked conditional-state span (both tracker
tables). Declaring `S` and `G` does not establish their eigenvalues;
initialization and physical measurements do.

`classify_subsystem_state(system)` derives the known gauge constraints
`A = T ∩ G` and the data-supported constraints `B = T ∩ G^perp` that commute
with every gauge. Independent representatives of `B` modulo `A` form the
protected logical-state constraints. These are intersections of row spaces,
so products of tracked rows are included and their measurement records are
XORed consistently. Valid existing logical representatives are preserved
where possible; observable IDs follow the resulting tracker basis, not
the patch's `logical_id` metadata.

During preparation, the state may not yet contain all of `S`. Residual
preparation constraints remain in the stabilizer bank without inserting
unmeasured checks. Once the centre is known, classification requires the
declared number of initialized protected logical constraints. Final data
readout requires the centre to be established. The read-only
`infer_gauge_fixed_stabilizers(system)` snapshot returns `A`, which can be
smaller than the stabilizer bank during preparation.

This path supports fixed-algebra CSS subsystem memory. Mixed protected
states, logical/gauge-entangled inputs, pending absorbed logical relations,
and row-index post-selection metadata require additional support and are
rejected by the classifier. Use the full detector pipeline for both X and Z
memories; the `z_only` shortcut is rejected for subsystem gauges.
Gauge-bearing coupler lifecycles and changes to the declared code algebra
are outside this supported scope. Successful circuit and DEM construction
alone does not establish fault distance or single-shot error correction.

### Post-selection

Mark specific detectors for post-selection at construction time:

```python
tracker = SyndromeTracker(
    num_qubits=n,
    post_select_detector_coords={(x, y, t), ...}  # Detectors at these coords get POST_SELECT tag
)
```

The `SimulationPipeline` reads tagged detectors and discards shots with any flagged detection event.

---

## 5. `LogicalCouplerProtocol` — Coupler Factory

**Module:** `lightstim.ir.coupler`

Abstract factory that takes a list of `QECPatch` objects and produces a new `LogicalCouplerPatch`
containing the boundary and corridor stabilizers for a logical joint measurement.

### Interface

```python
from lightstim.ir.coupler import LogicalCouplerProtocol, LogicalCouplerPatch

class MyProtocol(LogicalCouplerProtocol):
    EXPECTED_PATCH_COUNT = 2  # or None for variable

    def __init__(self):
        super().__init__(name_prefix="my_coupler")

    def _build_coupler_geometry(self, coupler_patch: LogicalCouplerPatch,
                                patches: List[QECPatch], **params):
        # 1. Analyze geometry of patches (positions, boundary structure)
        # 2. Register new corridor qubits: coupler_patch.add_qubit(x, y, role)
        # 3. Register stabilizers: coupler_patch.stabilizers.append(record)
        # 4. Mark conflicting boundary stabilizers:
        #    coupler_patch.conflicting_stabilizer_coords.add(syn_coord)
        ...
```

### `LogicalCouplerPatch` extras

Beyond `QECPatch`, `LogicalCouplerPatch` adds:

```python
coupler_patch.conflicting_stabilizer_coords  # Set[(x,y)] — syndrome coords whose
                                              # original stabilizer gets paused on activate.
```

### Stabilizer record format for couplers

Couplers use coordinate keys (not local index keys) in the pauli dict, because
corridor qubits are not yet in the global index map when the coupler patch is built:

```python
{
    "pauli":    {(x, y): "X"/"Z", ...},  # coord keys (translated to global by QECSystem)
    "type":     "X" | "Z",
    "syn_coord": (float, float),
}
# Note: "syn_idx" and "data_indices" are resolved by QECSystem.add_patch().
```

### Lifecycle

```python
# 1. Build protocol (stateless)
protocol = MyProtocol()

# 2. Register coupler (allocates qubits, inactive by default)
coupler_patch = system.register_coupler(protocol, ["p1", "p2"], name="c12", interaction_type="ZZ")

# 3. Activate (boundary stabs paused, joint stabs active)
builder.activate_coupler("c12")
# → initialize coupler data qubits → apply_syndrome_extraction → apply_data_readout (coupler only)

# 4. Deactivate (restores original boundary stabs)
builder.deactivate_coupler("c12")

# 5. (Optional) Remove for reuse
system.remove_coupler("c12")
```

---

## 6. Rotated surface-code logical operations

**Module:** `lightstim.qec_code.surface_code.rotated.operation`

### Enlargement

```python
from lightstim.ir.logical_executor import LogicalExecutor
from lightstim.qec_code.surface_code.rotated import (
    RotatedSurfaceCode,
    RotatedSurfaceCodeExtractionBlock,
    RotatedSurfaceCodeLogicalOpSet,
)

executor = LogicalExecutor(builder)
executor.register_op_set(
    RotatedSurfaceCode,
    RotatedSurfaceCodeLogicalOpSet(RotatedSurfaceCodeExtractionBlock),
)
patch = executor.apply_logical_operation(
    "enlarge",
    [patch],
    target_distance=5,
    direction="+x,+y",
    rounds=1,
)
```

`patch` must be the current global view of an initialized, encoded square
rotated patch with odd distance at least 3. `target_distance` is an odd
integer larger than its current distance. The first implementation supports
canonical, defect-free patches, arbitrary translation, and growth toward
`+x,+y`; rotated or transposed geometry and other directions are rejected.

Source checks must already be established in the tracked state. Coherent
encoders are supported without an input SE round: when needed, known rows
are classified as code stabilizers and logical-state rows before growth.
This classification adds no physical gates or measurements.

Dynamic registration must be enabled with `system.register_tracker(tracker)`
and `system.register_builder(builder)`, or through `QECExperiment` setup,
before enlargement so that added qubits expand the tracker and receive
circuit coordinates.

The retained minimum-coordinate corner stays fixed. Only added data qubits
are initialized: relative to that corner, `y >= x` receives `RX` and
`y < x` receives `R`. This reuses the corner-injection basis pattern while
preserving the old encoded data. No injection gate or postselection tags
are added.

`rounds` is a positive integer counting all enlarged-code SE rounds.
The first round includes the new-data initialization and one native
four-CNOT-layer SE cycle; the remaining `rounds - 1` rounds repeat SE.
There is no additional implicit stabilization round.
SE gates address the enlarged patch only; other initialized active patches
can remain in the system. Noise is applied separately through the builder's
selected noise model.

The result has the same registered patch name and retains existing global
qubit IDs. Assign the returned view back to `patch`: the old handle is
stale. Subsequent readout or logical operations use the enlarged view.
Transversal CNOT pairs the returned patches by local data position, preserving
the correspondence even when global qubit allocation order differs.

The legacy single-patch `z_only=True` final-readout path is supported after
enlargement; its measurement-offset cache is refreshed to the target SE round.
This does not make that legacy readout helper a general multi-patch interface.

See the executed [minimal enlargement notebook](../../notebooks/LogicalOps/rotated_surface_enlarge.ipynb)
for preparation, source SE, enlargement, final readout, and the full
`detslice-with-ops-svg` circuit diagram.

For a packaged experiment, use
`lightstim.protocols.RotatedSurfaceEnlargeExperiment(distance=3,
target_distance=5, basis="X", source_rounds=1, rounds=1)` and call `.build()`.
It supports X/Z preparation and final readout, with optional `noise_params`
and `noise_model` applied to the whole circuit. The
[enlargement benchmark](../../benchmarks/logical_ops/README_rotated_enlarge.md)
runs this experiment through `SimulationPipeline` with configurable decoding
and records raw Monte Carlo counts. Its LER includes source preparation,
growth, and readout; it is not an isolated enlargement-gate error rate.

### Rotated surface-code shrinking

The same operation set exposes measurement-only contraction:

```python
patch = executor.apply_logical_operation(
    "shrink", [patch], target_distance=3, direction="-x,-y", rounds=0,
)
```

The first implementation supports a prepared, canonical, defect-free square
rotated code at odd distance, shrinking to an odd distance at least 3 and
strictly smaller than its source. Translations are supported. The
minimum-coordinate corner stays fixed: `-x,-y` moves the right and bottom
boundaries inward, reversing the supported enlargement direction.

No coupler is needed. Removed data are measured in X on/below the diagonal
through that corner, and in Z above it. `rounds=0` is the default: there is no
additional SE cycle. A positive value appends that many native four-CNOT-layer
SE cycles on the retained patch only. The tracker generates detectors from
the old syndrome history and the destructive data readout. If target SE is
requested, a shortened boundary check closes as

```text
new target syndrome XOR previous source syndrome XOR removed-support outcomes.
```

The output generally carries a known logical Pauli frame. For canonical edge
representatives, let `pX` be the parity of X readout on the removed part of the
leftmost column, and `pZ` the parity of Z readout on the removed part of the
topmost row. The output frame is `Z_L**pX X_L**pZ`. These parities are retained
in the tracker and included in subsequent logical observables; shrinking does
not apply physical feed-forward corrections or add postselection. Subsequent
Clifford operations propagate the tracked logical rows and their records.
Raw expectation values of the output patch's Pauli strings must likewise
account for the frame; the patch definition alone does not encode its sign.

After success, the returned global view and registered local patch have the
target geometry, stabilizers, logical operators, and distances. Retained data
are never reset. Released data and syndrome sites leave the live role and
ownership sets; their physical IDs and historical coordinates remain allocated
so past circuit instructions stay valid and later enlargement can reuse them.
Use the returned patch for subsequent operations. Failed validation or a failed
staged transition leaves the caller's circuit and state unchanged.

Historical data IDs remain eligible for noise injection on the earlier circuit
prefix; lifetime filtering prevents tagged idle noise after their measurement.
This supports contraction and same-role regrowth. Reusing a former data site
as a syndrome site requires time-dependent role handling beyond this operation's
noise-history support.

The legacy `z_only=True` final-readout shortcut requires a current target SE
measurement ordering. Measurement-only shrink invalidates that shortcut's old
cache. Use the default tracker readout, or perform whole-system SE with
`z_only=True` before using the shortcut. `shrink(rounds>0)` refreshes an existing
Z-only cache only when its target SE covers the whole active code; with spectator
patches, that cache stays invalid rather than omitting their syndrome history.

`lightstim.protocols.RotatedSurfaceShrinkExperiment` provides the complete
X/Z preparation, source SE, contraction, and final readout experiment, with
optional whole-circuit noise. See the executed
[shrinking notebook](../../notebooks/LogicalOps/rotated_surface_shrink.ipynb)
for configuration and the full `detslice-with-ops-svg` diagram.

## 7. Unrotated surface-code deformation

### Complete experiments

Each experiment prepares an unrotated patch in the X or Z basis, runs
syndrome extraction (SE), changes the distance, and reads out the logical
state in the preparation basis. These examples build two independent circuits.

```python
from lightstim.protocols import (
    UnrotatedSurfaceEnlargeExperiment,
    UnrotatedSurfaceShrinkExperiment,
)

growth = UnrotatedSurfaceEnlargeExperiment(
    distance=3, target_distance=5, basis="Z", source_rounds=1, rounds=1,
)
shrink = UnrotatedSurfaceShrinkExperiment(
    distance=5, target_distance=3, basis="Z", source_rounds=1, rounds=0,
)
growth_circuit = growth.build()
shrink_circuit = shrink.build()
shrink_circuit.diagram("detslice-with-ops-svg")
```

Both distances must be odd and at least 3. Each SE round uses four CNOT
layers. Set `source_rounds` to at least one. For growth, `rounds` includes
the first target projection and must be at least one. For shrinking, it
counts SE rounds after measuring the removed data and defaults to zero.
The final observable incorporates the logical Pauli frame from those
measurements. After `build()`, inspect `source_patch` for the input geometry
and `output_patch` for the resized patch.

The circuits are noiseless by default. Pass a `NoiseConfig` via
`noise_params` to apply the selected `noise_model` (default
`"circuit_level"`) to the full experiment. Neither experiment postselects.

### Enlargement

**Module:** `lightstim.qec_code.surface_code.unrotated.operation`

The unrotated operation set uses the same executor interface:

```python
from lightstim.qec_code.surface_code.unrotated import (
    UnrotatedSurfaceCode,
    UnrotatedSurfaceCodeExtractionBlock,
    UnrotatedSurfaceCodeLogicalOpSet,
)

executor.register_op_set(
    UnrotatedSurfaceCode,
    UnrotatedSurfaceCodeLogicalOpSet(UnrotatedSurfaceCodeExtractionBlock),
)
patch = executor.apply_logical_operation(
    "enlarge", [patch], target_distance=5, direction="+x,+y", rounds=1,
)
```

The source must be an initialized, encoded, defect-free square patch with
odd distance at least 3. The target is a larger odd distance; only `+x,+y`
growth is supported. Native layouts, translations, coordinate transposition,
and subclasses implementing uniform coordinate scaling are supported.
Other rotations and modified check geometry are rejected. Register the builder
and tracker with `QECSystem` before growth, as for rotated enlargement.

Only new data are initialized. In the **native unrotated frame** relative to
the retained corner, `y >= x` receives `RX` and `y < x` receives `R`.
The rule is mapped through the patch's coordinate transform, so a transposed
display reverses the apparent sides without exchanging Pauli labels. It is
not a universal rule for arbitrary surface-code orientations. For native
distance 3 to 5 growth, 28 data sites are added: 16 in X and 12 in Z.

This preserves both canonical logical operators: logical X lies on the left
edge, whose added sites have X=+1; logical Z lies on the top edge, whose added
sites have Z=+1. All target stabilizers commute with these extended logicals.
Measuring them preserves the logical state while determining target check
signs; newly introduced checks need not have outcome +1. Their actual records
are retained by the tracker, without postselection. Tests verify exact signed
Stim flows for both logical generators and every target check, including
translated, transposed, and scaled distance 3→5, 3→7, and 5→7 growth. Encoded
Bell-state tests additionally exercise an untouched entangled reference.

`rounds` counts all native target SE cycles, including the growth projection;
each uses four CNOT layers. Added-data initialization occurs once. No old data
are reset, spectator patches are not operated on, and no noise or rejection
policy is introduced by enlargement itself. The returned current patch view
has the new distances, geometry, stabilizers, and logical operators; its
registered name and retained physical IDs stay unchanged. The old handle
retires. Failed validation or extraction leaves the original state unchanged.

These checks establish ideal logical-state preservation and valid detector
construction. They do not assert that one growth round provides target-distance
fault tolerance, or remove faults already logical at the smaller input distance.
Circuit-level performance must be evaluated for the complete noisy protocol.

### Shrinking

The same operation set contracts a prepared patch by measuring its removed data:

```python
patch = executor.apply_logical_operation(
    "shrink", [patch], target_distance=3, direction="-x,-y", rounds=0,
)
```

The target must be an odd distance at least 3 and smaller than the source.
The same defect-free square layouts, translations, transpositions, and uniform
coordinate scaling supported by enlargement are supported by shrinking.
Both operations retain the minimum-coordinate corner. Only `-x,-y` contraction
is supported; arbitrary rotations and modified checks are rejected.
The builder and tracker must be registered with `QECSystem` before shrinking.

Removed data are measured in X where native coordinates relative to the retained
corner satisfy `y >= x`, and in Z where `y < x`. The basis rule is mapped through
the coordinate transform, exactly as for initialization during enlargement.
Retained data are never reset. `rounds=0` adds no target SE; a positive integer
appends that many native four-CNOT-layer SE cycles on the smaller patch.

The readout introduces a known logical Pauli frame. In the native frame, let
`pX` be the parity of X outcomes on the removed portion of the left edge and
`pZ` the parity of Z outcomes on the removed portion of the top edge. The frame
is `Z_L**pX X_L**pZ`. The tracker keeps these measurement records and includes
them in subsequent logical observables. There is no physical feed-forward
correction or postselection; a bare target logical Pauli string alone does not
include its measurement-dependent sign.

Assign the returned view to `patch` before further operations or readout.
Its `get_info()` and the registered patch now describe the smaller distances,
data, checks, and logical operators. The patch name and retained global IDs
are preserved. Released sites leave the live role and ownership sets, while
their IDs and historical coordinates remain allocated for the existing circuit
and later regrowth. Validation and the staged transition must succeed before
the caller's circuit and state are changed.

See the executed [unrotated deformation notebook](../../notebooks/LogicalOps/unrotated_surface_deformation.ipynb)
for a configurable 5→3 shrink or 3→5 enlargement, before/after patch metadata,
and the full `detslice-with-ops-svg` circuit diagram. Set `ROUNDS = 1` to include
one ordinary target SE round after shrinking.

## 8. Color-code R_Z injection and surgery teleportation

**Modules:** `lightstim.qec_code.color_code.operation`, `lightstim.qec_code.color_code.surgery`

Everything here uses the superdense layout. Extraction is Bell-multiplexed
(`ColorCodeBellMultiplexingBlock` on one patch, `ColorCodeSurgeryBlock` across
several), never a generic or bare extraction.

### R_Z injection

```python
from lightstim.ir.logical_executor import LogicalExecutor
from lightstim.qec_code.color_code import ColorCodeLogicalOpSet, ColorCodeWithFlag

executor = LogicalExecutor(builder)
executor.register_op_set(ColorCodeWithFlag, ColorCodeLogicalOpSet())
plan = executor.apply_logical_operation(
    "rzz_injection", [patch], rounds=2, flag=True, method="rzz",
)
```

`patch` is a superdense `ColorCodeWithFlag` (`ColorCode` when `flag=False`) of
any odd distance at least 3. The seed sits on one fixed corner face for every
distance; relative to the corner `r`, the partner `p`, centre `c` and far
qubit `q` are initialized, entangled by Bell-pair CXs, and the rotation is
applied by one of two equivalent methods:

* `method="rzz"`: a single R_ZZ(theta) between `c` and `q`.
* `method="unitary"`: R_Z(theta) on `q` followed by the CX encoder. It prepares
  the same state but exposes the rotation to single-qubit noise.

Then the optional flag checks run (one ancilla per |+> qubit of the logical X
along the bottom edge, `d - 2` in total), followed by `rounds` Bell-multiplexed
growth rounds. Only the selected patch participates. Every growth and flag
detector is tagged for post-selection unless `post_select_coords` selects a
subset (an empty set tags none). The operation restores the caller's
post-selection settings before returning the `ColorCodeRZZInjectionPlan`
with the seed roles and flag pairs.

The rotation is the Clifford stand-in `SQRT_ZZ` tagged `RZZ_STANDIN` (or `S`
tagged `RZ_STANDIN`), which prepares the logical Y state and makes the readout
deterministic. `to_clifft_text(circuit, theta)` swaps in the exact rotation for
state-level checks with Clifft at any angle. `logical_y_readout` applies a
noiseless transversal `S_DAG` and reads every data qubit in X.

`lightstim.protocols.ColorRZZInjectionExperiment(distance=3, rounds=2,
flag=True, injection="rzz", post_select_mode="full_postselection",
readout="Y")` packages injection and readout. `post_select_mode` is
`"full_postselection"` (every growth and flag detector), `"flag_only"` or
`"full_qec"` (none, for decoding).

### Z-Z lattice surgery

```python
from lightstim.qec_code.color_code import ColorCode, ColorCodeWithFlag, ColorCodeZZSurgeryCoupler

system.add_patch(ColorCodeWithFlag(distance=5), name="magic", offset=(0, 3))
system.add_patch(ColorCode(distance=5, mirrored=True), name="compute")
system.register_coupler(ColorCodeZZSurgeryCoupler(), patch_names=["compute", "magic"], name="zz")
```

`mirrored=True` reflects a superdense `ColorCode` through `y -> -y` before
translation, preserving qubit IDs and extraction order. Mirror the compute
patch so its base edge faces the unmirrored injection patch. The coupler
gauges the logical Z_A Z_B measurement over a
ladder of `3d - 2` data qubits, with `d - 1` rail qubits next to each patch and
`d` rung qubits between them. Its checks use `3d - 1` additional syndrome
qubits. Gauss-law checks `Z_v Z_rung Z_rail[v-1] Z_rail[v]` run on
every base qubit of both patches, flux checks on the `d - 1` ladder squares, and
every X check touching the base edge is extended along the rails.

Initialize the ladder in X after `activate_coupler`, run the merged rounds,
then split with `apply_mid_data_readout` (X on the ladder) before
`deactivate_coupler`. Using `apply_data_readout` there drops the merged to
original X-check transition detectors and leaves a weight-1 logical XX fault.
The circuit distance of the merged and split rounds is `d` in both bases
(checked at `d = 3` and `d = 5`).

### S-gate teleportation

`lightstim.protocols.ColorMagicTeleportationExperiment(distance=3,
injection="rzz", rounds=None, rounds_init=2, rounds_split=2, flag=True,
post_select_mode="full_postselection", readout="Y")` runs:

1. flagged injection of the magic patch (two growth rounds);
2. compute patch initialized in |+>, `rounds_init` rounds;
3. merge Z_A Z_B for `rounds` rounds (default `distance`);
4. split, then `rounds_split` rounds;
5. X readout of the magic patch, then the Y readout of the compute patch.

The merge outcome `p` and the magic-patch X outcome `q` leave the compute
patch in `S Z^(p xor q)|+>`. The correction is a Pauli frame: `p xor q` is
folded into the logical observable, with no physical feed-forward and no
Clifford correction. Post-selection applies to the injection stage only.
Only the S rotation (theta = pi/2 stand-in) is a deterministic readout; other
angles need the exact-gate check above.
