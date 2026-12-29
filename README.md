# LightStim

[![PyPI version](https://img.shields.io/pypi/v/lightstim)](https://pypi.org/project/lightstim/)
[![CI](https://github.com/QuTone/LightStim/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/QuTone/LightStim/actions/workflows/ci.yml)
[![arXiv: 2604.21472](https://img.shields.io/badge/arXiv-2604.21472-b31b1b.svg)](https://arxiv.org/abs/2604.21472)

LightStim is a quantum error correction (QEC) framework built on [Stim](https://github.com/quantumlib/Stim). Build circuits with **automatic detector generation** or bring an annotated Stim circuit. Verify the protocol, simulate it with a decoder and compare logical errors and resource costs.

## What's new in 1.0

[LightStim 1.0.0](https://github.com/QuTone/LightStim/releases/tag/v1.0.0) is our first [PyPI release](https://pypi.org/project/lightstim/1.0.0/).

- **Verification.** Check that live decisions use only available measurement records. Run dedicated checks for [logical intent](docs/api/evaluation.md#verify-the-delivered-state), [fault distance and fault tolerance](docs/api/evaluation.md#distinguish-a-decoding-failure-from-a-silent-logical-flip).
- **Simulation and metrics.** Compare logical error rates, acceptance and qubit-ticks per accepted output. The [memory example](docs/api/evaluation.md#read-the-trade-off) shows how postselection can lower the error rate while raising the cost.
- **Experimental physical T protocols.** Use Clifft to study [Steane T teleportation](notebooks/LogicalOps/steane_t_teleportation.ipynb), [PQRM transversal T](notebooks/LogicalOps/pqrm_transversal_t.ipynb) and [color-code cultivation before escape](notebooks/LogicalOps/color_code_cultivation.ipynb).

Upgrading an experiment? Check the [migration notes](CHANGELOG.md) for the LDPC 3 transition and the cases where earlier results need to be rerun.

## Quick start

LightStim 1.0.0 provides Linux x86-64 wheels for CPython 3.11–3.13.
Install it from PyPI in a fresh environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install "lightstim==1.0.0"
python -m pip check
```

Have an annotated Stim circuit or file already? Start with
`from lightstim import Evaluation` and
`result = Evaluation("memory.stim").run(shots=256)`. Pass a
`stim.Circuit` in place of the path for an in-memory circuit.
Read `result.verification` for the automatic checks and `result.metrics`
for counts and rates. Logical error rates require a measured target observable.

To build a circuit from scratch, try three noiseless rounds of a distance-3
memory. Here the acceptance decision must precede data readout.

```python
from lightstim import Evaluation
from lightstim.protocols import MemoryExperiment
from lightstim.qec_code.surface_code.rotated import (
    RotatedSurfaceCode, RotatedSurfaceCodeExtractionBlock,
)

experiment = MemoryExperiment(
    qec_patch=RotatedSurfaceCode(distance=3),
    extraction_block_class=RotatedSurfaceCodeExtractionBlock,
    rounds=3, basis="Z", live_boundary=True,
)
circuit = experiment.build()
task = Evaluation(circuit, evaluation_mode="live", postselect_detectors=[19])
result = task.run(shots=256)
print(result.metrics)
```

Expect 256 accepted shots and zero errors. Detector 19 is available before
final data readout. Selecting detector 20 instead raises an error because
its inputs arrive too late.

The [evaluation tutorial](docs/api/evaluation.md) adds noise and measures
how selection changes the conditional logical error rate and the cost per
accepted block. With optional Clifft 0.15.0 on Python 3.12, it shows how a
Z fault after a physical T gate can leave every detector quiet while the
encoded state is orthogonal to its target. See [installation options](docs/getting_started.md) for the
source fallback and [release notes](CHANGELOG.md) for migration guidance.

Find experiments by task in the [protocol index](lightstim/protocols/README.md).
Import experiment classes from `lightstim.protocols`. Existing imports from
individual protocol modules also work. For a fixed input in the three
[physical T examples](docs/api/evaluation.md#measure-logical-target-errors-in-the-three-t-examples),
use `from lightstim.evaluation import evaluate_magic_state`. Read
`result.metrics.logical_infidelity` after ideal recovery on live acceptances,
or `result.metrics.in_code_infidelity` after also requiring silent terminal checks.

## What this repo is for

- Build QEC experiments from reusable abstractions (`QECPatch`, `QECSystem`, `CircuitBuilder`, `SyndromeTracker`)
- Support multi-patch workflows (transversal gates, lattice surgery, state injection)
- Inject standardized noise models (`code_capacity`, `phenomenological`, `circuit_level`, `circuit_level_with_idling`, `XZ_biased`)
- Decode with a unified backend (PyMatching, BP+OSD CPU/GPU, MWPF, Relay-BP, Tesseract)
- Analyze and visualize logical error rates
- Inspect circuits interactively in a browser (DEM 3D, Circuit Timeline, DetSlice animator)

## Repository layout

```text
LightStim/
├── lightstim/                  # Main library package
│   ├── analysis/               # Fault enumeration and logical failure analysis
│   ├── config/                 # Experiment JSON schema, compiler and local runner
│   ├── evaluation/             # Verification, postselection, metrics and logical targets
│   ├── ir/                     # Core abstractions (QECPatch, QECSystem, CircuitBuilder, SyndromeTracker)
│   ├── qec_code/               # Code implementations (surface, toric, BB, color, PQRM, repetition)
│   ├── noise/                  # Noise config and injectors
│   ├── protocols/              # Experiment orchestration (memory, CNOT, lattice surgery, ...)
│   ├── simulation/             # Decoder backend and simulation pipeline
│   ├── visualize/              # Standalone DetSlice and patch viewers, circuit JSON exports
│   ├── frontend/               # Compatibility imports for the former visualization namespace
│   └── plot/                   # Plotting helpers
├── server/                     # Optional FastAPI HTTP server (powers the web UI)
├── docs/
│   ├── api/                    # Evaluation, simulation, IR and atomic operations
│   ├── getting_started.md      # Installation, quick start, QEC concepts
│   └── vision.md               # Design philosophy and LightStim + AI workflow
├── skills/                     # Claude Code skill definitions
│   ├── builder-tracker-api/    # Direct CircuitBuilder + SyndromeTracker usage
│   ├── logical-coupler-design/ # Design a new LogicalCouplerProtocol
│   ├── simulate-decode/        # Run SimulationPipeline and get LER
│   ├── custom-noise/           # Configure noise models
│   ├── extend-new-code/        # Add a new QEC code
│   ├── extend-new-decoder/     # Add a new decoder backend
│   └── gotchas/                # Known pitfalls and debugging patterns
├── notebooks/                  # Jupyter notebooks by topic
├── tutorials/                  # Compose decoders or write a plugin
├── examples/                   # Evaluation scripts, configs and integrations
├── benchmarks/                 # Simulation scripts and paper artifacts
├── requirements.txt
└── Dockerfile
```

## Install from a checkout

```bash
git clone --recurse-submodules https://github.com/QuTone/LightStim.git
cd LightStim
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

A C++20 compiler and the pinned Stim submodule enable native Tracker
acceleration. Source installs can fall back to the reference implementation
without the optional extensions. The default `LIGHTSTIM_PAULI_BACKEND=auto`
uses available kernels while preserving the current bare/dressed Tracker.
Use `reference` to compare against the original algebra or `native` to require
the extension. See [native Tracker algebra](docs/api/native_tracker.md) for
scope, validation, and credit to Hou Yuewen's [PR #110](https://github.com/QuTone/LightStim/pull/110).

> **GPU decoder** (`nv-qldpc-decoder`) requires NVIDIA GPU + CUDA 12.x. Install it only with
> `python -m pip install -e ".[gpu]"` on compatible systems.
>
> **Tesseract**: a prebuilt `tesseract-decoder` wheel may not match every CPU. If it fails to
> import on your machine, build it from source (the repo's `CMakeLists.txt` uses `-march=native`).
> LightStim imports `tesseract_decoder` lazily, so this only affects the Tesseract decoder — not
> `import lightstim` or the other decoders.

For notebooks and optional decoders see [Getting Started](docs/getting_started.md).

## Usage examples

### Run an experiment from JSON

An experiment config describes the patches, operations, noise, decoder, and
sampling settings for a local run. The installed package includes the
[v1 schema](lightstim/config/schema.json) and the `python -m lightstim.config`
command. The v1 compiler covers two protocols, with executable examples for
[rotated surface-code memory](examples/config/rotated-surface-memory.json) and
[lattice-surgery CNOT](examples/config/lattice-surgery-cnot.json).

This command runs one distance and two physical error rates from the repository root.

```bash
python -m lightstim.config --config examples/config/rotated-surface-memory.json \
    --distances 3 --p-values 0.001 0.002 --max-shots 1000 --max-errors 1000 \
    --num-workers 1 --output memory.csv
```

The source distribution includes both example files. With a wheel installation,
pass the path to a local copy of the JSON file.
Explicit CLI flags override the file. The memory example defines `rounds` as
`{"$param": "distance"}`. Independent axes form a Cartesian product and the
parameters in each zip group advance together. The loader also accepts
existing `lightstim-config/v1-draft` files.

```python
from lightstim.config import compile, expand_sweep, export_benchmarks_json, load_config

config = load_config("examples/config/rotated-surface-memory.json")
point = next(expand_sweep(config))
circuit, system = compile(point)
export_benchmarks_json("memory.csv", config)  # writes benchmarks.json beside the CSV
```

Each CSV row records a finished sweep point, its resolved parameters, the
number of shots accepted, and its logical error rate. `config_sha256`
identifies the compile inputs at that point. `run_config_sha256` identifies
the effective config including the decoder, simulation settings, and sweep.
Repeating the command with the same output file skips compatible completed
points. CPU BP and Relay-BP runs also check `decoder_implementation`, including
the native package version and adapter settings. Keep older CSVs for analysis
and use a fresh output path if this field is missing or differs.
Use a separate CSV for each configuration you want to export to JSON.

All five repository benchmark runners also accept `--config`. Passing it
selects the experiment defined in the file. Their protocol-specific CLI
options remain available for running each benchmark directly. These direct
runs share the pipeline defaults of 1,000,000 shots, 100 errors, batches of
10,000, four workers, and seed 0. BP+OSD uses `--decoder bposd` with
`--backend cpu` or `--backend gpu`. The earlier `cpu_bposd` and `gpu_bposd`
spellings are deprecated aliases.

### Inspect a custom memory schedule

Use the lower-level builder when you need to control each operation or
inspect its trace. Evaluate the resulting circuit with the same `Evaluation`
call as above.

```python
from lightstim import Evaluation
from lightstim.ir.builder import CircuitBuilder
from lightstim.ir.qec_system import QECSystem
from lightstim.ir.tracker import SyndromeTracker
from lightstim.qec_code.surface_code.rotated import (
    RotatedSurfaceCode, RotatedSurfaceCodeExtractionBlock,
)
from lightstim.noise import NoiseConfig

# Build circuit
system = QECSystem()
system.add_patch(RotatedSurfaceCode(distance=5), name='main')
tracker = SyndromeTracker(system.num_qubits, expected_num_logicals=system.num_logicals)
builder = CircuitBuilder(tracker, system)
se = RotatedSurfaceCodeExtractionBlock(system)

builder.write_coordinates()
builder.initialize({q: 'Z' for q in system.data_indices}, n=system.num_qubits)
builder.apply_syndrome_extraction(se.circuit, rounds=5)
builder.apply_data_readout({q: 'Z' for q in system.data_indices})

noisy = builder.build_noisy_circuit(
    NoiseConfig(p_1q=1e-3, p_2q=1e-3, p_meas=1e-3, p_reset=1e-3),
    noise_model='circuit_level',
)

result = Evaluation(noisy).run(shots=100_000)
print(result.metrics, result.metrics.ler_interval())
```

For simulation alone, import [SimulationPipeline](docs/api/simulation.md#simulationpipeline)
from `lightstim.simulation`. It supports parallel workers, stopping after a
given error count and running sweeps.

### Inspect the atomic operations

The builder above records which atomic operation produced each gate and
measurement. Its [Atomic Operation Trace](docs/api/atomic_operations.md)
lets you inspect the circuit without running a simulation.

```python
ops = builder.atomic_operations
ops.validate(noisy)  # Compare the schedules after removing noise.
assert ops.count_by_type()["syndrome_extraction"] == 1
assert ops.count_by_type(expand_rounds=True)["syndrome_extraction"] == 5
assert ops[1].gate_counts()["CX"] == 400
```

### Decoder options

PyMatching is the default. Pass a name to change recovery, for example
`Evaluation(circuit, decoder="mle-ilp")`. For solver settings, import
`DecoderConfig` from `lightstim.simulation` and pass
`decoder=config`. Use `decoder=None` on `Evaluation` to count raw flips.

[Combine decoders, confidence and postselection](tutorials/how-to-combine-decoders.ipynb)
walks through one noisy memory experiment. Decide which shots to accept with
an MLE gap, then use PyMatching or an LDPC 3 chain for recovery. To implement
your own solver, follow [Add a decoder to LightStim](tutorials/how-to-add-new-decoders.ipynb).

| Decoder | Config | Notes |
|---|---|---|
| PyMatching (MWPM) | `DecoderConfig('pymatching')` | Default. Surface / LS circuits. |
| Plain BP | `DecoderConfig('ldpc-bp')` | LDPC 3, with per-shot convergence. |
| BP+OSD CPU | `DecoderConfig('bposd')` | LDPC 3, hyperedge circuits. |
| BP+LSD CPU | `DecoderConfig('bplsd')` | LDPC 3, localized post-processing. |
| Vibe | `DecoderConfig('vibe')` | LDPC 3 ensemble with automatic sector selection. |
| MWPF | `DecoderConfig('mwpf')` | Hyperedges (CrossLS, PQRM, color code). |
| Relay-BP | `DecoderConfig('relay-bp')` | LDPC / hyperedge circuits. Requires the `decoders` extra. |
| Tesseract | `DecoderConfig('tesseract', params={'det_beam': 50})` | Beam-search MLE. Requires the `decoders` extra. |
| Exact MLE | `DecoderConfig('mle-ilp')` | Exact reference decoder; unlimited by default. |
| GPU BP+OSD | `DecoderConfig('nv-qldpc-decoder', backend='gpu')` | NVIDIA GPU. Large d or high p. |

Install optional CPU decoders with `python -m pip install "lightstim[decoders]==1.0.0"`.
For [Sinter interoperability](docs/api/simulation.md#sinter-interoperability)
alone, use `python -m pip install "lightstim[sinter]==1.0.0"`. Core simulations,
PyMatching, MLE-ILP and gap selection work without Sinter.
See [migrating CPU decoders to LDPC 3](docs/api/simulation.md#migrating-cpu-decoders-to-ldpc-3)
before comparing with LDPC 2 results.

### Available QEC codes

| Code | Patch class | Notes |
|---|---|---|
| Rotated surface | `RotatedSurfaceCode` | Primary code, most complete |
| Unrotated surface | `UnrotatedSurfaceCode` | Lattice surgery coupler available |
| Toric | `ToricCode` | Periodic boundaries, [in-block logical CZ](#test-a-logical-cz-within-one-toric-block) |
| Color (6.6.6 and 4.8.8) | `ColorCode` | Transversal H and S, triangular and specialized layouts |
| Hypergraph product | `HGPCode` | Binary seed matrices; product-coloration SE |
| Bivariate bicycle | `BBCode` | [[144,12,12]] gross code etc. |
| PQRM | `PQRMPatch` | Transversal T gate; CrossLS protocol |
| Repetition | `RepetitionCode` | Classical benchmark |

All codes are in `lightstim/qec_code/`.

### Test a logical CZ within one toric block

The square toric code encodes two logical qubits. Prepare both in the
logical plus state and apply one CZ to create a two-qubit graph state.
Choose one stabilizer per circuit for destructive readout.

```python
from lightstim.noise.config import NoiseConfig
from lightstim.protocols import ToricInBlockCZExperiment

noise = NoiseConfig(p_1q=1e-4, p_2q=1e-3, p_idle=1e-4, p_meas=1e-3, p_reset=1e-3)
for basis in ("XZ", "ZX"):
    experiment = ToricInBlockCZExperiment(
        distance=5, basis=basis, rounds=2, scheduling="6tick", noise_params=noise
    )
    circuit = experiment.build()
    assert circuit.num_observables == 1
    dem = circuit.detector_error_model()
```

`"XZ"` tests X₀Z₁ and `"ZX"` tests Z₀X₁. Each observable includes the
syndrome-dependent sign. The example runs two extraction rounds before
the gate and two after it. A decoded failure rate covers the whole experiment,
including preparation and readout. Omit `noise_params` for an ideal circuit.
The default `"6tick"` schedule is recommended. The shorter `"4tick"`
schedule can reduce circuit distance for the ZX test.

The gate is also available as `in_block_cz` on `ToricCodeLogicalOpSet`.
It implements [Holmes, Construction 2](https://arxiv.org/pdf/2606.13521#page=12)
for square tori of distance L ≥ 3. It uses L² disjoint physical CZ gates,
potentially nonlocal, and a separate tick with L gates each of S and S†.

### Choose a color-code lattice and layout

`lattice_family` selects the tiling. `layout` selects the embedding and
ancilla arrangement. Omitting both keeps the original 6.6.6 superdense patch.

| `lattice_family` | Supported layouts | Default layout | Triangular data sites at d = 5 |
|---|---|---|---:|
| `"666"` | `superdense`, `raw`, `triangular`, `rectangle` | `superdense` | 19 |
| `"488"` | `triangular`, `rectangle` | `triangular` | 17 |

```python
from lightstim.qec_code.color_code import ColorCode
from lightstim.protocols import MemoryExperiment

# Standard 17-site triangular patch for inspecting checks and logicals.
patch = ColorCode(distance=5, lattice_family="488")
assert patch.num_qubits == 17

# The middle-out circuit uses a different boundary with 21 physical sites.
memory = ColorCode(distance=5, lattice_family="488", layout="rectangle")
circuit = MemoryExperiment(qec_patch=memory, basis="Z", rounds=5).build()
assert circuit.num_qubits == 21 and circuit.num_measurements == 61
```

The triangular 4.8.8 patch supports odd distances starting at 3 and has
no built-in syndrome extraction. For X or Z memory, the rectangular layout
selects `ColorCodeMiddleOutBlock` and follows the CX schedule of
[Gidney and Jones, Fig. 13](https://arxiv.org/pdf/2312.08813#page=16).
At width 5, two extra boundary pairs enable nearest-neighbor folding.
Ten sites are measured and reset in place, alternating their X and Z roles.

For this 4.8.8 memory, `rounds` counts measurement layers as in
[Clorco](https://github.com/quantumlib/chromobius/blob/30fd419025e7e61aa75a54708ec1dc9d8c3e0863/src/clorco/color_code/_midout_planar_color_code_circuits.py).
The last layer reads all sites together. The minimum is two layers.
The distance labels the unfolded code. At width 5 the original schedule has
an undetected two-fault logical error, also covered by the
[reference tests](tests/color_code/data/README.md#488-middle-out).

### Verify Clifford operations and encoded memory

Each experiment builds a Stim circuit with detector and logical observable
annotations. Pass `noise_params` to include physical faults.

```python
from lightstim.protocols import (
    ColorCodeCliffordExperiment, ColorCodeSteaneExperiment,
    PQRMMemoryExperiment, ThreePatchExperiment,
)
from lightstim.protocols.fold_transversal import build_s_oneway_circuit

bell = ColorCodeCliffordExperiment(
    3, "CNOT", rounds=2, schedule="bell_flagging",
    control_init="X", target_init="Z", control_meas="X", target_meas="X",
).build()
steane = ColorCodeSteaneExperiment(3, rounds=2, basis="Y").build()
memory = PQRMMemoryExperiment(m=4, rounds=3, basis="Z").build()
phase = build_s_oneway_circuit(3, rotated=True, gate="S_DAG")
ghz = ThreePatchExperiment(3, protocol="ghz", scheme="ls_zz", basis="X").build()
```

The CNOT example prepares a logical Bell pair and verifies XX. CNOT accepts
independent X/Z inputs and readouts. Five of the 16 choices have no deterministic
logical parity. Check `circuit.num_observables` before estimating a failure rate.
The Steane experiment prepares three encoded blocks for the requested number
of rounds, then uses each ancilla once to extract a syndrome.

For either surface-code layout, `build_s_oneway_circuit` uses a fixed ideal S†
and X readout to distinguish the signs of the two phase gates.
`ThreePatchExperiment` supports GHZ preparation and Bell teleportation with
transversal gates (`tg`) or ZZ surgery (`ls_zz`). Teleportation also supports
XX surgery (`ls_xx`). Set `rotated=False` for unrotated patches.

See the [memory](benchmarks/memory/README.md) and
[logical operations](benchmarks/logical_ops/README.md) benchmarks for sweeps.

### Integrate a logical compiler

The [rotated-surface PPM integration example](examples/integrations/logical_compiler_rotated_surface_ppm/)
maps a small caller-owned logical program to explicit LightStim patch
placements and PPM steps, then emits the physical Stim circuit, detector error
model, lowering summary, and PPM result records. It also includes sequential,
weight-3, and 3x3 mixed-Pauli examples plus a visualization notebook.

### Export a circuit viewer

Generate an offline detector slice viewer from a Stim file and open the HTML
in a modern browser. The viewer plays through the noiseless circuit operations
and detector regions together and includes a download of the original input circuit.
Use **Step** to focus on one tick or **Grid** to compare slices side by side.
Click a grid tile to select its tick, or double-click it to open that tick in Step.
The zoom slider scales the Step diagram or changes how many tiles fit per row
in Grid. **Fit** restores the default view. Drag along the filmstrip to select
a tick range for playback or **Export SVG**. Export Step as a ZIP of individual
SVGs or Grid as one combined SVG.
Select a detector chip or region in Step to trace that detector across ticks.

```bash
python -m lightstim.visualize.detslice_html circuit.stim --output detslice.html
```

In Python, pass a `stim.Circuit` or a path to a `.stim` file. In a trusted
notebook, leave the view as the last expression in a cell to display it inline.

```python
from lightstim.visualize import visualize_detslice

view = visualize_detslice(circuit)
view.save_html("detslice.html")
view
```

To select individual operations that share a tick, pass the trace from
the same build, as in `visualize_detslice(noisy, trace=ops)` for the memory
example above. This keeps the original Stim TICKs. With only a Stim circuit,
the viewer shows physical gates and detector regions without operation labels.

## Interactive web UI (optional)

The Git checkout contains the FastAPI application in `server/`. The
`server` extra installs its dependencies only. Run the application from
the checkout root and pair it with the
[LightStim-front-end](https://github.com/QuTone/LightStim-front-end) React
app (needs Node.js 18+) to inspect circuits in your browser: 3D
detector-error-model viewer, circuit timeline, detslice animator, etc.

```bash
# Terminal 1 — backend in the activated environment
python -m pip install -e ".[server]"
python -m uvicorn server.main:app --port 9999

# Terminal 2 — front-end (separate repo — clone it next to LightStim)
git clone https://github.com/QuTone/LightStim-front-end.git ../LightStim-front-end
cd ../LightStim-front-end
npm install
npm run dev                         # serves http://localhost:8080
```

Open the dev URL that Vite prints (it picks the next free port if 8080 is
taken), choose a protocol from the sidebar, and hit *Build Circuit*. The
front-end calls `http://localhost:9999` by default; override it with
`VITE_API_URL` in `.env.local`. See [`server/README.md`](server/README.md)
for the full endpoint list and `LightStim-front-end`'s README for the UI side.

> **Running on a remote server (not your laptop)?** `localhost` in your
> browser means *your own* machine, so it won't reach a dev server running on
> the remote host. Forward the ports over SSH from your laptop — e.g.
> `ssh -L 8080:localhost:8080 -L 9999:localhost:9999 you@your-server` (use
> whatever port Vite actually printed) — then open `http://localhost:8080`
> locally. Most IDEs (VS Code, Cursor) auto-forward ports: just click the
> link in their *Ports* panel instead of typing the URL by hand.

> The backend has **no UI of its own** — `localhost:9999` returns plain
> JSON. The visual rendering lives entirely in the front-end repo.

## Try it with your AI coding agent

If you use Claude Code, Codex, Cursor, or any AI coding assistant,
paste the prompt below and let it build your first experiment:

> Read `skills/SKILL.md` in this repo first. Then build an unrotated surface code
> ZZ lattice surgery experiment: first patch d=3, second patch d=5 placed at
> offset (0, 10). Prepare the first patch in |+⟩ and the second in |0⟩; measure
> them in Z and X basis respectively. Use circuit-level noise with all error rates
> 1e-3. Choose an appropriate decoder and run a simulation with enough shots to
> get a reliable LER estimate. Print the result.

The skills system routes your AI to the right protocol class, decoder, and
simulation parameters — the same way a collaborator who knows the codebase would.

## Documentation

- [Evaluate a memory and an encoded T state](docs/api/evaluation.md)
- [Release notes and migration](CHANGELOG.md)
- [Maintainer release guide](docs/releasing.md)
- [IR reference](docs/api/ir.md) — `QECPatch`, `QECSystem`, `CircuitBuilder`, `SyndromeTracker`, `LogicalCouplerProtocol`
- [Atomic Operation Trace](docs/api/atomic_operations.md) — gate ownership, detector dependencies, detector slice exports and code structure
- [Simulation](docs/api/simulation.md) — `SimulationPipeline`, `DecoderConfig`, `SimulationStats`, MWPF configuration
- [Getting started](docs/getting_started.md) — installation, quick start, and QEC concepts
- [Design and architecture](docs/vision.md) covers the main abstractions and the LightStim + AI workflow.
- `lightstim/simulation/README.md` — decoder backend architecture
- `skills/` — task-oriented instructions for AI-assisted development

## Testing

After the [development setup](CONTRIBUTING.md#1-development-setup),
run the main test selection from the checkout root.

```bash
python -m pytest tests/ -m "not slow" --timeout=90 -q
```

See [`tests/README.md`](tests/README.md) for the full test structure, and
[`CONTRIBUTING.md`](CONTRIBUTING.md) for development setup, PR conventions,
and how to extend each layer (codes, protocols, decoders, noise models).

## Contact

For collaboration, security disclosures, or anything not suited for a public
issue, email Xiang Fang at <x8fang@ucsd.edu>. For bugs and feature requests,
open a [GitHub issue](https://github.com/QuTone/LightStim/issues).

### Citation

See [CITATION.cff](CITATION.cff) for the preferred citation. Report the
software version and the simulator and decoder versions alongside the results.

```bibtex
@article{fang2026lightstim,
  author       = {Fang, Xiang and Wang, Ming and Wu, Yue and Prabhu, Sharanya and Tullsen, Dean and Miniskar, Narasinga Rao and Mueller, Frank and Humble, Travis and Ding, Yufei},
  title        = {LightStim: A Framework for QEC Protocol Evaluation and Prototyping with Automated DEM Construction},
  year         = {2026},
  eprint       = {2604.21472},
  archivePrefix= {arXiv},
  primaryClass = {quant-ph}
}
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).
