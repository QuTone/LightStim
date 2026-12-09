---
name: visualize-protocol
description: Generate standalone interactive HTML from a Stim circuit or LightStim patch. Use for tick-by-tick detector slices with gates, QEC Protocol Zoo-style atomic operation navigation, or inspection of patch and multi-patch geometry.
---

# Visualize a QEC protocol

Use the circuit and metadata from the requested run. Generate the HTML locally
and return a link to the file. Each export opens directly in a browser.

## Stim circuit

From the LightStim checkout, render the supplied file with the project's Python:

```bash
python -m lightstim.visualize.detslice_html circuit.stim --output detslice.html
```

The viewer draws `detslice-with-ops-svg` frames from a noiseless copy. It embeds
the input circuit for download. Pass the original file path to retain comments
and formatting. With only a circuit, show its ticks and any declared detectors.
Keep a physical non-Clifford circuit intact. If the author supplies a Clifford
proxy for Stim, identify it in the viewer title and the link text.

For a `stim.Circuit` already in Python or a notebook:

```python
from lightstim.visualize import visualize_detslice

view = visualize_detslice(circuit, title="Memory experiment")
view.save_html("detslice.html")
display(view)  # In a trusted notebook, run the cell and keep its output.
```

## Atomic operations

If the circuit comes with a QEC Protocol Zoo compiled preset, pass the matching
`bundle.json` to the same exporter:

```bash
python -m lightstim.visualize.detslice_html circuit.stim \
    --operations bundle.json --output protocol.html
```

For a protocol using the Zoo's LightStim builder conventions, record
`builder.circuit.num_ticks` immediately before and after each atomic call.
Use the operation name and targets from that call.
Pass the records to `visualize_detslice(circuit, operations=records)`, or save
them as a JSON array for `--operations`. For example, the Zoo's distance-3
rotated memory preset with three rounds records:

```json
[
  {"op": "initialize", "targets": ["memory"], "tick_start": 0, "tick_end": 0},
  {"op": "syndrome_extraction", "targets": ["@active"], "tick_start": 0, "tick_end": 23},
  {"op": "data_readout", "targets": ["memory"], "tick_start": 23, "tick_end": 24}
]
```

These are builder TICK counts. For this preset, initialization and extraction
share frame 0, extraction includes frame 23, and the final readout appears on
frame 24. Selecting an operation jumps to its frames for playback.

For a custom schedule, including a unitary block that supplies its own tick
boundaries, use the first and last **visible frame** from the author's
annotations or generated circuit. Both ends are inclusive. For example,
`{"op": "merge", "targets": ["left", "right"], "frame_start": 4, "frame_end": 9}`
labels frames 4 through 9. Use one timing convention per record. Labels without
timing need boundaries from the generator. Check a shared boundary and the
final measurement against the source when reviewing the result.

## Patch or system geometry

If a `QECPatch` or `QECSystem` is available, export its stabilizers, logical
operators, and qubit coordinates as a separate structure view. Use the owning
`QECSystem` for couplers so qubit IDs resolve across patches.

```python
from lightstim.visualize.patch_html import export_patch_html

export_patch_html(system, "structure.html")
```

For an importable factory:

```bash
python -m lightstim.visualize.patch_html \
    --factory lightstim.qec_code.surface_code.rotated:RotatedSurfaceCode \
    --kwargs '{"distance": 3}' --output patch.html
```

## Working examples

- [Circuit export and atomic operation tests](../../tests/visualize/test_detslice_html.py)
- [Executed patch visualization notebook](../../notebooks/System/qec_patch_visualization.ipynb)
- [Multi-patch system examples](../../tests/visualize/test_system_view.py)
