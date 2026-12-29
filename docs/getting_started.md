# LightStim — Getting Started

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Installation & Setup](#2-installation--setup)
3. [Quick Start](#3-quick-start)
4. [Core Concepts](#4-core-concepts)
5. [Going Further](#5-going-further)

---

## 1. Introduction

**LightStim** is a modular Quantum Error Correction (QEC) simulator built on top of
[Stim](https://github.com/quantumlib/Stim), Google's fast stabilizer circuit simulator developed by Craig Gidney.
LightStim provides a high-level framework for constructing, simulating, and analyzing QEC
experiments while Stim handles the low-level circuit simulation.

### What Stim provides

Stim is a high-performance stabilizer circuit simulator that represents quantum circuits as
sequences of Clifford gates, measurements, resets, and noise channels. It can sample detector
outcomes at millions of shots per second and produce detector error models for decoding.

### What LightStim adds

- **Automated detector generation** via Pauli tableau tracking — no manual detector annotation required
- **Multi-patch system management** with automatic local-to-global index mapping and coordinate transforms
- **Pluggable QEC codes**: Rotated Surface Code, Unrotated Surface Code, Toric Code, Repetition Code, BB codes, PQRM code, Kasai codes
- **Protocol library**: Memory, Transversal CNOT, Lattice Surgery, GHZ, State Injection, Distillation, CrossLS
- **Standardized noise injection**: Code-capacity, phenomenological, circuit-level, biased noise models, and configurable noise models
- **Decoding** with PyMatching, MLE-ILP, LDPC 3, MWPF and other solvers, with optional confidence scores and fallback chains

### Architecture

![LightStim workflow](assets/workflow.png)

LightStim separates physics (integer qubit indices, Pauli stabilizer strings) from geometry
(float coordinates for visualization). `QECPatch.qubit_coords` is the single source of truth
for geometry; grid maps are derived from it at runtime.

---

## 2. Installation & Setup

### Install the core package

The release targets CPython 3.11–3.13 on Linux x86-64. The
`manylinux_2_28_x86_64` wheels require glibc 2.28 or newer and include
the native kernels. Start in an empty directory. Once 1.0.0 is on PyPI,
use the following commands. To test a local wheel, replace the package
requirement with its file path.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install "lightstim==1.0.0"
python -m pip check
python -I -c 'from importlib.metadata import version; print(version("lightstim"))'
```

Expect `1.0.0`. The core install includes Stim and the PyMatching decoder.
For changes from earlier Git versions, read the [migration notes](../CHANGELOG.md).

### Optional packages

Choose only the extras you need. Platform support varies by dependency.

| Purpose | Install in the active environment |
| --- | --- |
| Physical T sampling with Clifft 0.15.0 on Python 3.12 | `python -m pip install "lightstim[clifft]==1.0.0"` |
| Sinter export and `sinter.collect` from this checkout | `python -m pip install -e ".[sinter]"` |
| Additional CPU decoders | `python -m pip install "lightstim[decoders]==1.0.0"` |
| Plotting helpers | `python -m pip install "lightstim[plot]==1.0.0"` |
| Jupyter notebooks and development tools | `python -m pip install "lightstim[dev]==1.0.0"` |
| NVIDIA GPU decoder on compatible CUDA 12.x systems | `python -m pip install "lightstim[gpu]==1.0.0"` |

The core package supports sampling, PyMatching, MLE-ILP and complementary
gap selection without Sinter. The `decoders` and `dev` extras include Sinter.
Use the `sinter` extra if you only need Sinter integration alongside the core.

On Python 3.11, the `clifft` extra skips the runtime. To run the optional
example, use a separate Python 3.12 environment with `clifft==0.15.0` and
NumPy. Set `CLIFFT_PYTHON` to its Python executable. Upgrade any existing
0.7.0 worker in that environment. See the [Clifft sampler](api/simulation.md#clifftsampler).

To register the active environment after installing the `dev` extra, run
`python -m ipykernel install --user --name=lightstim --display-name="LightStim"`.

### Source builds and the web server

If a compatible wheel is unavailable, pip can try the source distribution.
It includes the Stim sources needed for optional acceleration. Dependencies
must also be available for your platform. Building the inverse-tableau
kernel requires a C++20 compiler. LightStim can use its reference
implementation when the native extensions are unavailable.

For development or the HTTP application, use a fresh environment and a
Git checkout with the pinned Stim submodule.

```bash
git clone --recurse-submodules https://github.com/QuTone/LightStim.git
cd LightStim
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

The FastAPI application lives in the checkout's [server directory](../server/README.md).
The `server` extra installs its dependencies. From the checkout root, run
`python -m pip install -e ".[server]"` and then
`python -m uvicorn server.main:app --port 9999`.

---

## 3. Quick Start

### Check a noiseless memory

Prepare a distance-3 rotated surface code in the logical +Z state, extract
the syndrome three times and read out Z. Run both Python blocks in the
same session.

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
task = Evaluation(circuit, evaluation_mode="live")
assert task.verify().observable_references == {0: False}
assert task.verify_completeness().covered_rank == 25
assert task.verify_classification(experiment).complete
metrics = task.run(shots=256).metrics
assert metrics.accepted == metrics.scored == 256 and metrics.errors == 0
print(metrics)
```

The 24 detectors and one logical observable span all 25 independent
deterministic parities for this preparation. Logical Z has even reference
parity. All 256 attempts should be accepted and scored, with zero errors.

### Add noise and decode with PyMatching

```python
from lightstim.noise import NoiseConfig, NoiseInjector
from lightstim.simulation.decoder_backend import DecoderConfig, SimulationPipeline

noise = NoiseInjector.from_circuit_level_with_idling(
    NoiseConfig(p_idle=0.01, p_meas=0.01), list(range(circuit.num_qubits))
)
noisy = Evaluation(circuit, noise_injector=noise)
pipeline = SimulationPipeline(
    decoder_config=DecoderConfig("pymatching"),
    max_shots=10_000, max_errors=10_000, batch_size=10_000,
    num_workers=1, seed=817, print_progress=False,
)
stats = pipeline.run(noisy.circuit)
interval = stats.ler_interval()
if interval is None:
    print("No shots scored. The logical error rate is undefined.")
else:
    low, high = interval
    print(f"{stats.errors} errors in {stats.post_selected_shots} scored shots")
    print(f"LER {stats.logical_error_rate:.2%}, 95% Wilson interval [{low:.2%}, {high:.2%}]")
```

Here the number of attempts is fixed and every shot is scored. On Linux
x86-64 with Stim 1.16.0 and PyMatching 2.4.0, one run gave 786 errors in
10,000 attempts. Counts can vary across environments. The Wilson interval
describes sampling uncertainty under the simulated model.

Open [Combine decoders, confidence and postselection](../tutorials/how-to-combine-decoders.ipynb)
to replay this memory experiment in Jupyter. It shows which detector data
can enter a live decision and how to retry unresolved shots. Follow the
[notebook setup](../tutorials/README.md) to run the examples from this checkout.

The [evaluation tutorial](api/evaluation.md) covers the physical cost. It compares this
baseline with a policy that rejects shots before final readout and follows
a second protocol through physical T sampling and state fidelity.

---

## 4. Core Concepts

A brief QEC primer for developers new to quantum error correction.

### QEC Patches

A **QEC patch** is a collection of physical qubits arranged in a 2D layout that together encode
one or more **logical qubits**. Each patch contains:

- **Data qubits**: Store the logical quantum information
- **Syndrome qubits** (ancillae): Measure stabilizers without disturbing the logical state
- **Stabilizers**: Multi-qubit Pauli operators (products of X, Y, Z on subsets of data qubits)
  that define the code space. Measuring them reveals errors without revealing the encoded data.
- **Logical operators**: Pauli operators that act on the encoded logical qubit(s). They commute
  with all stabilizers but are not themselves stabilizers.

### Syndrome Extraction Rounds

Each round of **syndrome extraction** (SE) measures all stabilizers once:

1. Reset syndrome qubits
2. Apply entangling gates (CNOTs) between syndrome and data qubits
3. Measure syndrome qubits

The measurement outcomes form a **syndrome**. Changes in the syndrome between consecutive
rounds signal errors.

### Noise Models

LightStim supports five noise models, each adding errors at different circuit locations:

| Model | Where noise is added |
|-------|---------------------|
| `code_capacity` | Pauli errors on data qubits only (before measurement) |
| `phenomenological` | Data qubit errors + measurement errors |
| `circuit_level` | Gate, measurement, and reset noise; data idle once per tagged SE round |
| `circuit_level_with_idling` | Circuit-level noise plus idle depolarization at every circuit moment |
| `XZ_biased` | Circuit-level with asymmetric X/Z error rates |

### Detectors and Observables

- A **detector** is a parity check on measurement outcomes that should be deterministic in the
  absence of errors. When a detector fires, it signals an error occurred.
- A **logical observable** here is a measurement parity used to check a
  logical outcome. The decoder predicts whether it flipped relative to the
  noiseless reference.

LightStim generates detectors automatically using **Pauli tableau tracking**: as the circuit
evolves, the `SyndromeTracker` maintains a tableau of stabilizers and their measurement records,
emitting `DETECTOR` instructions whenever a stabilizer is re-measured. No manual annotation needed.

### Decoding

A **decoder** takes the syndrome (detector outcomes) and predicts which logical observables
were flipped by errors. For one target, the **logical error rate** (LER) is
the fraction of scored shots where the prediction disagrees with the
observed flip. A run with no scored shots has an undefined rate.

---

## 5. Going Further

| I want to… | Where to look |
|---|---|
| Build a circuit for a custom protocol | [`skills/builder-tracker-api/`](../skills/builder-tracker-api/SKILL.md) |
| Design a new lattice surgery coupler | [`skills/logical-coupler-design/`](../skills/logical-coupler-design/SKILL.md) |
| Run a simulation and get LER | [`skills/simulate-decode/`](../skills/simulate-decode/SKILL.md) |
| Combine a gap rule with a decoder chain | [Composition notebook](../tutorials/how-to-combine-decoders.ipynb) |
| Implement a recovery stage or a sector solver | [Plugin notebook](../tutorials/how-to-add-new-decoders.ipynb) |
| Configure noise models | [`skills/custom-noise/`](../skills/custom-noise/SKILL.md) |
| Add a new QEC code | [`skills/extend-new-code/`](../skills/extend-new-code/SKILL.md) |
| Write or update a protocol notebook | [`skills/notebook-workflow/`](../skills/notebook-workflow/SKILL.md) |
| Debug unexpected detector counts or LER≈50% | [`skills/gotchas/`](../skills/gotchas/SKILL.md) |
| Precise API signatures for every class | [`docs/api/ir.md`](api/ir.md), [`docs/api/simulation.md`](api/simulation.md) |
| Reproduce paper figures | [`paper_artifact/README.md`](../paper_artifact/README.md) |
| Browse demo notebooks | [Notebook index](../notebooks/README.md) |
