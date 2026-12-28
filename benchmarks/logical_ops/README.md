# Logical Operations Benchmark

Benchmark for logical operations on surface codes and 6.6.6 color codes.
Sweeps gate types × distances × physical error rates, saves results to CSV, and plots LER vs p.

## What this benchmark does

Measures the logical error rate (LER) of logical operations under
circuit-level noise:

| Gate | Protocol | Sub-experiments |
|------|----------|-----------------|
| `H` | Fold-transversal Hadamard | Z→X and X→Z (2) |
| `S_oneway` | Unrotated fold-transversal S | noisy S, noiseless S†+MX (1) |
| `S_roundtrip` | Unrotated fold-transversal S·S† | S_roundtrip (1) |
| `S_rotated` | Rotated-code mid-cycle dynamical S/S† | noisy roundtrip and two gate-only +Y checks (3) |
| `CNOT_trans` | Transversal CNOT | ZZ_ZZ, ZX_ZX, XZ_XX, XZ_ZZ, XX_XX (5) |
| `CNOT_LS_ZZ_XX` | Lattice Surgery CNOT (ZZ-XX protocol) | same 5 sub-experiments |
| `CNOT_LS_XX_ZZ` | Lattice Surgery CNOT (XX-ZZ protocol) | same 5 sub-experiments |
| `TwoPatchLS_unrotated_XX` | Unrotated surface-code joint XX measurement | LS_XX (1) |
| `TwoPatchLS_unrotated_ZZ` | Unrotated surface-code joint ZZ measurement | LS_ZZ (1) |
| `TwoPatchLS_rotated_XX` | Rotated surface-code joint XX measurement | LS_XX (1, rounds=d) |
| `TwoPatchLS_rotated_ZZ` | Rotated surface-code joint ZZ measurement | LS_ZZ (1, rounds=d) |
| `memory` | X- and Z-basis memory baseline (rounds=d) | memory_X and memory_Z (2) |

All results are written to a single combined CSV with per-task checkpointing —
safe to interrupt and resume.

## Color code sweeps

Select color-code gates explicitly. The default sweep still runs the surface
codes above. Each transversal probe runs `--rounds` extraction rounds on
either side of the gate. H verifies +Z → +X. S and S† verify +X → +Y and
+X → −Y. CNOT uses the five preparation and readout pairs listed for
`CNOT_trans`. The CSV records the schedule in `se_circuit` for each point.

```bash
python benchmarks/logical_ops/run_logical_ops.py \
    --gate color_H color_S color_S_DAG color_CNOT \
    --color-se-circuits bell_multiplexing bell_flagging space_multiplexing time_multiplexing \
    --distances 3 5 --rounds 2 --p-values 0.001 --decoder bposd
```

`color_Steane` uses Bell multiplexing for the preparation rounds and runs
one correction cycle per shot. It verifies X, Y and Z separately. The
decoder uses both ancilla readouts and the final data measurement.

```bash
python benchmarks/logical_ops/run_logical_ops.py \
    --gate color_Steane --distances 3 5 --rounds 2 --p-values 0.001 --decoder bposd
```

## How to run

Run the three-patch lattice-surgery CNOT example from the repository root with the [shared experiment-config CLI](../../README.md#run-an-experiment-from-json).

```bash
python benchmarks/logical_ops/run_logical_ops.py --config examples/config/lattice-surgery-cnot.json --quick --output cnot.csv
```

Use the gate options below to run the built-in benchmark sweeps.

```bash
# All gates, default sweep (d=3,5,7; p=5e-4…1e-2):
PYTHONPATH=. venv/bin/python benchmarks/logical_ops/run_logical_ops.py

# Single gate:
PYTHONPATH=. venv/bin/python benchmarks/logical_ops/run_logical_ops.py --gate H

# Rotated two-patch lattice surgery with PyMatching:
PYTHONPATH=. venv/bin/python benchmarks/logical_ops/run_logical_ops.py \
    --gate TwoPatchLS_rotated_XX TwoPatchLS_rotated_ZZ

# Rotated-code logical S, production grid and historical BP+OSD settings:
PYTHONPATH=. venv/bin/python benchmarks/logical_ops/run_logical_ops.py \
    --gate S_rotated --decoder bposd --backend gpu \
    --distances 3 5 7 \
    --p-values 5e-4 1e-3 2e-3 3e-3 5e-3 7e-3 1e-2 \
    --max-shots 1000000000 --max-errors 100 \
    --batch-size 50000 --num-workers 1

# Custom distances and p values:
PYTHONPATH=. venv/bin/python benchmarks/logical_ops/run_logical_ops.py \
    --gate CNOT_trans --distances 3 5 7 9 --p-values 1e-4 1e-3 1e-2

# Quick test (2 distances, 2 p values, 100k shots):
PYTHONPATH=. venv/bin/python benchmarks/logical_ops/run_logical_ops.py --quick

# Custom output path:
PYTHONPATH=. venv/bin/python benchmarks/logical_ops/run_logical_ops.py \
    --output benchmarks/logical_ops/results/my_run.csv
```

### Key options

| Flag | Default | Description |
|------|---------|-------------|
| `--gate` | surface codes | Select color-code gates explicitly. Use `--help` for the complete list. |
| `--distances` | `3 5 7` | Code distances |
| `--p-values` | `5e-4 1e-3 2e-3 5e-3 1e-2` | Physical error rates |
| `--rounds` | `2` | SE rounds for gate benchmarks (memory and rotated two-patch LS use rounds=d) |
| `--decoder` | `pymatching` for memory and surface-code LS; `bposd` for other gates | Decoder |
| `--noise-model` | `circuit_level` | Noise model applied to the gate circuit |
| `--max-shots` | `1000000` | Max shots per task |
| `--max-errors` | `100` | Stop after this many errors |
| `--num-workers` | `4` | Parallel workers |
| `--seed` | `0` | Sampling seed |
| `--batch-size` | `10000` | Sampling batch size |
| `--quick` | off | Fast test mode |

## How to plot results

```bash
# Default (reads results/logical_ops_results.csv):
PYTHONPATH=. venv/bin/python benchmarks/logical_ops/plot_logical_ops.py

# Filter to specific gates:
PYTHONPATH=. venv/bin/python benchmarks/logical_ops/plot_logical_ops.py --gate H S

# Custom input/output:
PYTHONPATH=. venv/bin/python benchmarks/logical_ops/plot_logical_ops.py \
    --input benchmarks/logical_ops/results/my_run.csv \
    --output benchmarks/logical_ops/results/my_plot.png
```

The plot in `results/logical_ops_plot.png` shows LER vs p on log-log axes,
with one curve per distance. Each color-code panel shows one gate, extraction
schedule and input/readout basis pair. This keeps the XX and ZZ Bell probes
and the three Steane verification bases separate.

`S_rotated` is expanded into three panels rather than averaged: the noisy
S→S† full-circuit roundtrip, the gate-only +Y→S†→+X experiment, and the
gate-only +Y→S→−X experiment. The deterministic −X reference removes the need
for a physical logical-Pauli correction. Its single-gate default checkpoint is
`results/rotated_s_results.csv`.

The production sweep uses the existing decoder configuration from
`run_logical_ops.py`: min-sum BP, 1000 iterations, OSD-CS order 10, and dynamic
min-sum scaling (`ms_scaling_factor=0`). The command above uses the seven-point
physical-error grid shared with the unrotated logical-S experiment and stops
after 100 logical errors. `--quick` is only a circuit/pipeline smoke test; its
low-error points are not benchmark data.

## Related benchmarks

### Gross-code Pauli product measurements

The [BB PPM notebook](../../notebooks/LogicalOps/logical_PPM_BB_code.ipynb)
builds the logical `Y1` measurement and shows the recorded full-circuit error
rates. Under the benchmark described below, at `p = 0.001`, `0.002`, `0.003`
and `0.004`, Relay-BP produced 26 failures in 1,500,000 shots, 29 in 40,000,
39 in 3,000 and 67 in 1,000, respectively; 23, 8, 4 and 13 of them are on
shots where Relay-BP did not converge.
The [recorded counts](reference/bb_ppm/y1_bell_reference_20261221/results.csv) and
[run configuration](reference/bb_ppm/y1_bell_reference_20261221/results.manifest.json)
are included in the repository. The decoder was Relay-BP 0.2.2 with the
runner's default settings, `alpha = 1.0`, `gamma0 = 0.125`, `pre_iter = 80`,
`num_sets = 600`, `set_max_iter = 60`, `gamma_dist_interval = (-0.05, 0.70)`
and `stop_nconv = 5`. They are Table 7 of the paper except for
`gamma_dist_interval`, which a search chose on the circuits the code builds
now. [Logical error rate](../../docs/api/bb_ppm.md#logical-error-rate) sets
the rates beside the paper's simulation and gives the reading of Table 7 and
the commands that repeat the sweep.

The benchmark builds `BBPPMReferenceExperiment`: every logical qubit starts in
a Bell pair with an ideal reference qubit. A shot fails if any Bell check is
mispredicted; for a native target these are the 23 checks that commute with
the target plus the reported bit against its reference. The result manifest
also reports, per noise point, how many shots reported the wrong bit
(`outcome_failures`) and, for a native target, how many failed one of the
other 23 checks (`commuting_check_failures`), each also by decoder
convergence; the two classes are exact for converged shots. Nonconverged
failures include errors that Relay-BP with the default parameters does not
decode and BP+OSD does, see
[Logical error rate](../../docs/api/bb_ppm.md#logical-error-rate). The runner
takes a single PPM and needs `--rounds` of at least 3; with fewer rounds the
Relay adapter cannot represent the readout errors that change the reported
bit.

To run a five-shot check using the same target and noise model, install
`relay-bp[stim]==0.2.2` and run the following from the repository root.

```bash
python benchmarks/logical_ops/run_bb_ppm.py --target Y1 --p-values 0.001 --shots 5 --workers 1 \
    --run-dir benchmarks/logical_ops/results/bb_y1_check \
    --output benchmarks/logical_ops/results/bb_y1_check/results.csv
```

`--decoder-params '{"num_sets": 1200}'` overrides default Relay-BP settings
with a JSON object, here the number of relay legs. The runner checkpoints
completed shots. Use a new run directory when changing the target, noise
points, shot budgets, or decoder configuration.

To add shots to a noise point, run it again with another `--seed` and merge the
results, which must have the same circuit, scoring and decoder settings:

```bash
python benchmarks/logical_ops/merge_bb_ppm.py first.csv second.csv --output merged.csv
```

`--checkpoints` selects what a decoded shot leaves in the run directory. A
resumed run does not decode a checkpointed shot again in either mode. Once
decoding has started, a run directory keeps its mode.

| Mode | Per shot | Disk per shot |
|------|----------|---------------|
| `per_shot` (default) | a directory with `running.json`, `correction.npz` and `complete.json` | about 17 kB |
| `compact` | one line in an append-only `shards/rows_NNNN.jsonl`, one file per decoding attempt; `payloads/shot_NNNNNN.npz` holds the correction only if the shot failed or did not converge | about 0.4 kB |

The disk figures were measured in a 96-shot run of `Y1` with ten rounds, on a
file system with 4 kB blocks. Both modes also keep the sampled syndromes,
about 0.4 kB per shot. Extrapolated to the 1.5 million shots of the recorded
sweep, this is about 26 GB with `per_shot` and under 1.5 GB with `compact`.

The circuits follow the protocol of Tour de gross with a schedule of their
own, so an error rate measured here is not the paper's number for the same
instruction. One timestep is one TICK-delimited moment of the built circuit.

| | Built here | Paper |
|---|---|---|
| LPU round | 12 to 15 timesteps by target: 12 for `X1`, `Z1`, `X7`, `Z7`; 13 for `Y1`, `Y7`, `X1 X7`, `Z1 Z7`; 14 for `X1 Z7`, `Z1 X7`; 15 for `X1 Y7`, `Y1 X7`, `Y1 Y7`, `Y1 Z7`, `Z1 Y7` | 12 |
| Check qubits of an LPU round | each reset in the timestep before its first gate and measured in the one after its last; of 959 idle locations per round of `Y1`, 27 lie between two gates | initialized as late and measured as early as possible |
| LPU edge reset | a timestep of its own, through which the 144 data qubits idle | no timestep counted |
| After the LPU edge readout | one noisy BB round of 11 timesteps, then the ideal final round | 120 timesteps = ten cycles of 12 (Table 2, App. A.5), although Sec. 2.3 counts a return cycle of the BB code in the duration; its noise is not stated; the simulated circuit ends with a noise-free cycle (Sec. 2.6) |
| BB round | 11 timesteps, with two layers of 72 Hadamard gates that have gate noise | 8 timesteps, no single-qubit gate |
| Basic shift | 7 + 11 = 18 timesteps, the first a reset of the 144 check qubits | 6 + 8 = 14 |
| Idle noise | on every physical qubit without an operation, also when it is not in use (10,450 of 25,742 idle locations of `Y1`, none with an effect on a detector or observable) | not stated for qubits that are not in use |

For `Y1` with ten rounds the circuit has 462,212 faults of probability `p/15`
that flip a detector or an observable (627,630 in all), 1.155 times the
`N = 400,117` of the paper's Table 6, if `N` counts only faults with an
effect (the paper does not say). If the paper's return cycle is noise-free,
the rows on the LPU round, the edge reset and the edge readout account for
the excess to about 0.2 %: after subtracting estimates of their shares, at
least 399,290 remain, 0.998 `N`. If it is noisy, the share of the edge-readout
row is not subtracted and about 431,000 remain, 1.08 `N`. Details are in
[Schedule and noise compared with the paper](../../docs/api/bb_ppm.md#schedule-and-noise-compared-with-the-paper).

### State injection

For state injection benchmarks (Z/X/Y state injection into the unrotated surface code),
see [`benchmarks/state_injection/`](../state_injection/README.md).

## Paper figures

For the exact paper figures (Figures 1-6), see `paper_artifact/logical_ops/`:

```bash
# Run all paper figures:
PYTHONPATH=. venv/bin/python paper_artifact/logical_ops/run_all.py

# Plot a specific figure:
PYTHONPATH=. venv/bin/python paper_artifact/logical_ops/plot_fig4.py
```

## Output CSV columns

Each row includes the common shot counts, decoder name and backend, and sweep coordinates. Gate-specific columns include the sub-experiment and bases.

```
gate, sub_experiment, init_basis, measure_basis, d, rounds, p,
shots, post_selected_shots, post_selection_rate,
errors, logical_error_rate, seconds, decoder
```
