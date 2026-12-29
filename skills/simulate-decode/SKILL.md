---
name: simulate-decode
description: >
  Run a LightStim circuit through the simulation pipeline and extract logical
  error rates. Use this skill whenever the user asks to simulate a circuit, get
  LER vs physical error rate, run PyMatching or BPOSD or MWPF decoding, sweep
  noise parameters, benchmark a code's threshold, plot logical error rates,
  configure post-selection (for state injection or distillation), or target
  specific logical observables in a multi-qubit circuit.
user-invocable: true
---

# Simulate and Decode

Run a noisy `stim.Circuit` through `SimulationPipeline`. For a complete
example, see [Combine decoders, confidence and postselection](../../tutorials/how-to-combine-decoders.ipynb).

## Step 0: Get a noisy circuit

```python
# From CircuitBuilder (custom protocol):
noisy = builder.build_noisy_circuit(NoiseConfig(p_2q=1e-3, p_meas=1e-3), "circuit_level")

# If a packaged experiment builds a noiseless circuit, apply your noise model once.
noisy = noise_injector.inject_noise(experiment.build())
```

## `SimulationPipeline` API

```python
from lightstim.simulation.decoder_backend import SimulationPipeline, DecoderConfig

pipeline = SimulationPipeline(
    decoder_config=DecoderConfig("pymatching"),  # see decoder table below
    max_errors=200,      # primary stopping criterion: stop after N logical errors
    max_shots=1_000_000, # hard cap on total shots
    batch_size=10_000,   # shots per batch
    num_workers=1,       # one process for interactive use
    print_progress=False,
)
stats = pipeline.run(noisy)

print(stats.logical_error_rate)    # errors / post_selected_shots
print(stats.ler_error_bar())       # 95% Wilson CI half-width (z=1.96)
print(stats.ler_error_bar(z=1.0))  # 1-sigma half-width
print(stats.shots)                 # total shots attempted
print(stats.pre_decode_shots)      # passed raw filters and optional gap rejection
print(stats.post_selected_shots)   # final scored denominator
```

Use `num_workers=1` in notebooks. For multiple CPU workers, put plugin
classes in importable modules and guard script calls to `run` and `run_batch`
with `if __name__ == "__main__":` for `spawn`.

## Sampling rule of thumb

For reported LER experiments, prefer error-targeted collection: choose a target
number of logical errors and run until that count is reached, with a large
`max_shots` cap. Fixed-shot simulations are useful for smoke tests, but they often
produce long error bars when the LER is small.

Typical settings:

```python
pipeline = SimulationPipeline(
    decoder_config=DecoderConfig("pymatching"),
    max_errors=100,          # collect this many logical errors per point
    max_shots=100_000_000,   # hard safety cap
    batch_size=10_000,
    num_workers=4,
    print_progress=False,
)
```

Use a smaller `max_errors` only for quick local demos; use 100-200+ errors for
figures or comparisons.

## Decoder options

| Name | Backend | When to use |
|---|---|---|
| `"pymatching"` | cpu | Default. MWPM. Always available. Fast for surface codes. |
| `"bposd"` | cpu | BP+OSD via LDPC 3 for codes such as BB and PQRM. |
| `"ldpc-bp"` | cpu | Plain BP with convergence flags. |
| `"bplsd"` | cpu | BP with localized statistics decoding. |
| `"vibe"` | cpu | LDPC 3 ensemble with a circuit-aware partition. |
| `"relay-bp"` | cpu | Relay-BP over the joint error model. |
| `"mle-ilp"` | cpu | SciPy reference for small correlated models. |
| `"mwpf"` | cpu | Hypergraph decoding for circuits such as PQRM and CrossLS. |
| `"nv-qldpc-decoder"` | gpu | GPU BP+OSD via `cudaq_qec`. Use `batch_size ≥ 50_000`, `num_workers=1`. |

**Decoder selection rule:**
- Prefer `pymatching` whenever the detector error model is graphlike / has no
  hyperedges. This includes ordinary surface-code memory and surface-code
  lattice-surgery circuits.
- Use `mwpf` or `bposd` when the circuit has hyperedges or important correlated
  fault mechanisms that should not be decomposed away.
- Install `ldpc>=3,<4` for CPU BP, BP+OSD, BP+LSD and Vibe. Plain BP and CPU
  BP+OSD use fixed `min_sum_normalization=0.875` by default. Record the
  change from LDPC 2 dynamic scaling when comparing historical results.
- Use `bposd` for LDPC codes such as BB/PQRM when BP+OSD is the intended decoder.
- Use `mwpf` for CrossLS/PQRM-style hypergraph decoding, especially when
  high-weight X stabilizers or cross-code surgery create hyperedges.

## Combine a gap rule and recovery

Use `ComplementaryGap` with a solver from `list_sector_solvers()`.
With a live `Evaluation`, pass `detector_indices=task.available_detector_indices`
and check `task.verify_causality(soft_postselection=rule)`. A
`GapRejection` rule chooses which rows reach recovery. A
`DecoderConfig.chain` sends unresolved rows to subsequent decoders.
The final decoder supplies the failure policy.

Sinter is optional for native recovery and gap selection. MWPF and
Tesseract use their Sinter adapters. Keep MWPF 0.2.19's `bp=False` default
with LDPC 3. See [the API example](../../docs/api/simulation.md#combining-selection-and-recovery).

## Post-selection

Use post-selection for state injection (discard shots with injection errors) or
distillation (post-select on magic state purity).

```python
# Option A: Auto-detect from circuit tags (detectors tagged 'post-select')
# The SyndromeTracker inserts this tag when post_select_detector_coords is set.
pipeline = SimulationPipeline(
    decoder_config=DecoderConfig("pymatching"),
    max_errors=200,
    # post_select_detector_indices auto-discovered from circuit tags
)

# Option B: Post-select on decoder-corrected observable (distillation output)
# First, identify which observable index corresponds to the output qubit:
from lightstim.simulation.observable_analysis import (
    build_obs_patch_matrix, identify_distillation_observables
)
matrix, patch_names = build_obs_patch_matrix(circuit, system)
_, target_obs, ps_obs = identify_distillation_observables(
    matrix, patch_names, output_patches=["W4"]
)

pipeline = SimulationPipeline(
    decoder_config=DecoderConfig("bposd"),
    post_select_corrected_observable_indices=ps_obs,  # discard failed distillations
    target_observable_indices=target_obs,             # measure LER on output qubit only
    max_errors=50, num_workers=1,
)
stats = pipeline.run(circuit)
print(f"Post-selection rate: {stats.post_selection_rate:.3f}")
print(f"LER on output qubit: {stats.logical_error_rate:.4e}")
```

## Multi-observable circuits

For circuits with k > 1 logical observables (transversal CNOT, Bell pairs, distillation),
specify which ones count as errors:

```python
pipeline = SimulationPipeline(
    decoder_config=DecoderConfig("pymatching"),
    target_observable_indices=[0],   # only check logical 0 (ZZ observable of CNOT)
    max_errors=200,
)
# Without target_observable_indices, any observable flip counts as an error.
```

## Threshold sweep pattern

```python
import numpy as np
from lightstim.noise.config import NoiseConfig

pipeline = SimulationPipeline(
    decoder_config=DecoderConfig("pymatching"),
    max_errors=100, max_shots=100_000_000, num_workers=1, print_progress=False,
)

results = []
for d in [3, 5, 7]:
    for p in np.logspace(-3, -1, 8):
        circuit = build_circuit(d=d, p=p)   # your build function
        stats = pipeline.run(circuit)
        results.append({
            "d": d, "p": p,
            "ler": stats.logical_error_rate,
            "eb":  stats.ler_error_bar(),
        })
```

## Working examples

- `benchmarks/memory/run_memory.py` — full threshold sweep with checkpointing, argparse, CSV output
- `benchmarks/logical_circuits/run_logical_circuits.py` — multi-experiment runner pattern
