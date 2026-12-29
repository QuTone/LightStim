# Memory Experiment Benchmark

Run memory experiments across any combination of QEC codes, distances, and error rates.
Results are saved to CSV with automatic checkpointing (safe to interrupt and resume).

## Quick Start

From the repository root, run the JSON memory example through the [shared experiment-config CLI](../../README.md#run-an-experiment-from-json).

```bash
python benchmarks/memory/run_memory.py --config examples/config/rotated-surface-memory.json --quick --output memory-quick.csv
```

For the full memory benchmark, select codes and sweep values directly.

```bash
# Surface code, 3 distances, 5 p-values — finishes in ~5 min on 8 CPU cores
venv/bin/python benchmarks/memory/run_memory.py \
    --codes rotated_sc \
    --distances 3 5 7 \
    --p-values 1e-3 3e-3 5e-3 1e-2 2e-2 \
    --decoder pymatching --num-workers 8

# Plot the result
venv/bin/python benchmarks/memory/plot_memory.py \
    benchmarks/memory/results/rotated_sc_pymatching.csv
```

## Supported Codes

All memory benchmarks use `run_memory.py` and `plot_memory.py`. Add code and
extraction configurations to this interface rather than introducing per-code
or per-comparison runners in this directory.

| Code | `--codes` name | Requires `--distances` |
|------|---------------|----------------------|
| Rotated Surface Code | `rotated_sc` | yes |
| Rotated Surface Code with center data defect | `rotated_sc_defect` | yes |
| Unrotated Surface Code | `unrotated_sc` | yes |
| Toric Code | `toric` | yes |
| Color Code (6-6-6) | `color` | yes |
| XZZX Surface Code | `xzzx_sc` | yes |
| Weight-2 Bacon–Shor | `bacon_shor` | yes |
| Planar subsystem surface code (triangle gauges) | `subsystem_surface` | yes |
| BB [[72,12,6]] | `bb_72_12_6` | no (d=6 fixed) |
| BB [[90,8,10]] | `bb_90_8_10` | no (d=10 fixed) |
| BB [[108,8,10]] | `bb_108_8_10` | no (d=10 fixed) |
| BB [[144,12,12]] | `bb_144_12_12` | no (d=12 fixed) |
| BB [[288,12,18]] | `bb_288_12_18` | no (d=18 fixed) |
| HGP / unrotated SC [[13,1,3]] | `hgp_13_1_3` | no (d=3 fixed) |
| HGP / toric [[18,2,3]] | `hgp_18_2_3` | no (d=3 fixed) |
| HGP [[225,9,4]] | `hgp_225_9_4` | no (d=4 fixed) |
| SHYPS [[49,9,4]] (r=3) | `shyps_49_9_4` | no (d=4 fixed) |
| SHYPS [[225,16,8]] (r=4) | `shyps_225_16_8` | no (d=8 fixed) |
| SHYPS [[961,25,16]] (r=5) | `shyps_961_25_16` | no (d=16 fixed; memory validation pending) |
| H family [[n,n-4,2]] | `h_code` | no (d=2; use `--h-n`, default 6) |

> **Not yet supported**: 4D geometric codes (`FourDGeoCode`) use an L-matrix parameter
> interface incompatible with the `--distances` flag. See `notebooks/Memory/memory_4D_hadamard.ipynb`
> for an interactive example, and `lightstim/qec_code/four_d_geo_code/configs.py` for named configs.

## H-family full-postselection memory

`run_memory.py --codes h_code --mode full_postselection` sweeps the general
H family, including H6. It accepts shots
only when **all detectors are zero, including final data-readout detectors**.
It reports conditional block LER: any of the `n-4` logical observables flipping
counts as failure. No decoder or logical-outcome postselection is applied.
This is the bare-memory baseline; the H6 encoder is not inserted.

```bash
# Small workflow check: n=6,8; X/Z; up to 1000 shots per task.
venv/bin/python benchmarks/memory/run_memory.py \
    --codes h_code --h-n 6 8 --mode full_postselection \
    --basis Z X --p-values 0.004 0.008 --max-shots 1000

# Compare the default dedicated schedule and circuit coloration.
venv/bin/python benchmarks/memory/run_memory.py \
    --codes h_code --h-n 6 8 12 --mode full_postselection \
    --basis Z X --rounds 2 --h-se-circuits dedicated coloration \
    --p-values 0.002 0.004 0.008 0.016 --p-idle 0 \
    --max-errors 200 --max-shots 10000000 \
    --output benchmarks/memory/results/h_code_postselection.csv

venv/bin/python benchmarks/memory/plot_memory.py \
    benchmarks/memory/results/h_code_postselection.csv \
    --title 'H-family memory: all-detector postselection'
```

| Option | Default / meaning |
|---|---|
| `--h-n` | `6`; any even data-qubit count >= 6; code distance stays 2 |
| `--basis` | `Z`; H-code memory supports X/Z |
| `--h-se-circuits` | `dedicated`; also accepts `coloration` |
| `--rounds` | Code distance, hence `2` for H-code |
| `--mode` | `decode`; select `full_postselection` explicitly for this benchmark |
| `--p-idle` | Each swept p; set `0` to reproduce the no-idle baseline |
| `--noise-model` | `circuit_level`, with `circuit_level_with_idling`, `phenomenological`, `code_capacity`, and `XZ_biased` also available |
| `--max-errors`, `--max-shots` | `100`, `1000000` (stopping conditions checked after a batch) |
| `--batch-size`, `--num-workers`, `--seed` | `10000`, `4`, `0` |
| `--output` | `results/h_code_full_postselection.csv` by default in this mode |

Each completed task is appended immediately to CSV and skipped on resumption.
The key includes code size, basis, rounds, schedule, noise settings, acceptance
mode. As with the existing decoded benchmark, resuming skips completed
configurations; use a new output file to change sampling budgets or collect
independent statistics. CSV rows contain `shots`, `accepted`, `rejected`,
`errors`, `acceptance=accepted/shots`, `logical_error_rate=errors/accepted`,
runtime, code dimensions, and the complete task configuration. With no accepted
shots the LER is NaN, not zero. A quick run is a workflow check; zero observed
failures do not establish zero LER or a suppression exponent.

`full_postselection` also works for other codes through the same entry point:

```bash
venv/bin/python benchmarks/memory/run_memory.py \
    --codes rotated_sc --distances 3 5 --mode full_postselection \
    --p-values 0.001 0.002 0.004
```

Omitting `--mode` retains decoding. `--decoder` applies only to decode mode;
full postselection records `decoder_name=none` and retains all detectors,
including both syndrome bases for Bacon–Shor. The plotter keeps code sizes
and evaluation modes in separate curves. Older decoded CSVs are migrated on
resume; unavailable historical acceptance counts remain blank.

The [H-code fault-distance tests](../../tests/test_H_code_fault_distance.py)
check single-fault detection, independent two-fault witnesses, and the
final-readout boundary. Run them through pytest:

```bash
venv/bin/python -m pytest tests/test_H_code_fault_distance.py -m "not slow"
```

## Supported Decoders

`subsystem_surface` uses its dedicated X-then-Z extraction block: four CNOT
layers per basis, eight per complete SE cycle. The default is `rounds=distance`.
Its full automatically generated detector set supports strict graphlike
decomposition for CPU PyMatching; no detector-basis projection is applied.
Use `--p-idle 0 --p-1q 0` for the initial SSC/Bacon–Shor no-idle comparison.
The [memory notebook](../../notebooks/Memory/memory_subsystem_surface.ipynb)
shows a small circuit and CPU-MWPM decoding example.

| `--decoder` | Backend | Best for |
|-------------|---------|---------|
| `pymatching` (default) | CPU | Surface / toric / Bacon–Shor memory |
| `mwpf` | CPU | General QLDPC |
| `bposd` | `--backend cpu` | QLDPC codes, no GPU |
| `bposd` | `--backend gpu` (CUDA) | BB/HGP codes at scale |
| `relay-bp` | CPU | Full-DEM Relay-BP decoding |
| `ldpc-bp` | CPU | Plain BP baseline |
| `bplsd` | CPU | BP with localized statistics decoding |
| `vibe` | CPU | LDPC 3 ensemble decoding with automatic sector selection |
| `tesseract` | CPU | Optional beam-search decoding |
| `mle-ilp` | CPU | Exact reference decoding on small instances |

SHYPS selects `bposd` on CPU by default. Install optional CPU decoders with
`pip install -e '.[decoders]'` and GPU BP+OSD with `pip install -e '.[gpu]'`.

CPU BP and BP+OSD default to double precision and fixed min-sum normalization of `0.875` with LDPC 3.
The benchmark records these defaults in `decoder_params` to distinguish
historical dynamic-scaling runs. Native Relay-BP records its decoder seed
(default `0`) separately from the simulation seed. This keeps checkpoints
from the older prediction-only Sinter adapter separate. Use a fresh output
path when changing library versions.
See the [parameter mappings](../../docs/api/simulation.md#migrating-cpu-decoders-to-ldpc-3).

`mle-ilp` has an unlimited per-shot budget by default. For practical large-DEM
runs, set `--mle-time-limit SECONDS` and choose an explicit
`--on-decode-failure error|discard|ignore` policy. `error` is the conservative
default. A positive MLE time limit is rejected for other decoders.

```bash
venv/bin/python benchmarks/memory/run_memory.py \
    --codes rotated_sc --distances 3 5 --p-values 5e-3 \
    --decoder mle-ilp --mle-time-limit 2 \
    --on-decode-failure discard --num-workers 8
```

## Color Code SE Circuits

`--codes color` selects 6.6.6 and defaults to `space_multiplexing`.
Select one or more circuits with `--color-se-circuits`.

| CLI name | Layout | Extraction block | Bases |
|----------|--------|------------------|-------|
| `space_multiplexing` | `superdense` | `ColorCodeSpaceMultiplexingBlock` | X/Y/Z |
| `bell_multiplexing` | `superdense` | `ColorCodeBellMultiplexingBlock` | X/Y/Z |
| `bell_flagging` | `superdense` | `ColorCodeBellFlaggingBlock` | X/Y/Z |
| `time_multiplexing` | `triangular` | `ColorCodeTimeMultiplexingBlock` | X/Y/Z |
| `middle_out` | `rectangle` | `ColorCodeMiddleOutBlock` | X/Z |

`--codes color_488` selects the rectangular 4.8.8 patch with `middle_out`
and X or Z readout. Here `--distances` specifies the patch width and
`--rounds` counts measurement layers including the final readout (at least
two). The CSV stores the width as `distance` and the layer count as `rounds`.
The actual circuit fault distance can be smaller. Per-round rate columns
stay empty for 4.8.8 because the layer count includes final readout.
Use the block failure probability for this schedule. The two lattices have
distinct `code` values and can share one checkpoint file.

```bash
python benchmarks/memory/run_memory.py \
    --codes color color_488 --color-se-circuits middle_out \
    --distances 3 5 --basis X Z --p-values 0.001 --decoder bposd
```

For example, this runs all five circuits without exceeding the repository's
48-CPU benchmark limit:

```bash
venv/bin/python benchmarks/memory/run_memory.py \
    --codes color --distances 3 5 7 \
    --color-se-circuits \
        space_multiplexing bell_multiplexing bell_flagging \
        time_multiplexing middle_out \
    --basis Z \
    --p-values 1e-4 2e-4 4e-4 7e-4 1e-3 2e-3 4e-3 \
    --decoder mwpf --num-workers 48 \
    --max-shots 10000000 --max-errors 500 \
    --output benchmarks/memory/results/color_all_mwpf.csv
```

Use `--decoder bposd --backend gpu --num-workers 1` for the GPU backend. The runner
always uses exactly one worker for GPU decoding.

## Encoded PQRM memory

`pqrm_1_2_4`, `pqrm_1_3_5`, and `pqrm_1_4_6` select 15, 31, and 63 data qubits
at distance three. The hypercube encoder prepares the chosen logical
eigenstate, followed by Z stabilizer extraction and transversal readout.
The default decode mode retains all samples. Selecting a PQRM instance
defaults the sweep to CPU BP+OSD because its detector error model can
contain correlations that PyMatching cannot represent.

```bash
python benchmarks/memory/run_memory.py \
    --codes pqrm_1_2_4 pqrm_1_3_5 pqrm_1_4_6 \
    --rounds 3 --basis X Y Z --p-values 0.001 --decoder bposd
```

## Common Use Cases

### Bacon–Shor: dedicated SE and CPU MWPM

Use this same runner for Bacon–Shor. The default is the dedicated geometric
X-then-Z schedule (four CNOT layers per full round); `--rounds` defaults to d.
MWPM selects the original pure memory-basis detectors after LightStim builds
the full XZ memory. Gates, noise, measurements and the observable are retained.
The selected undecomposed DEM must be graphlike. This loses complementary
syndrome information; BP+OSD and other decoders receive the full detector set.
The CSV records this distinction as `detector_basis=X`, `Z` or `all`.

As for other codes, all five noise rates default to each swept p. To reproduce
the notebook's no-idle baseline, set the two overrides explicitly:

```bash
venv/bin/python benchmarks/memory/run_memory.py \
    --codes bacon_shor --distances 3 5 7 9 --p-values 0.001 \
    --p-idle 0 --p-1q 0 --basis Z --decoder pymatching \
    --max-shots 1000000 --max-errors 1000001 --num-workers 1 --batch-size 10000
```

This uses native circuit-level CNOT/reset/measurement noise, including noisy
final data readout. The command takes 1M shots per distance (seed 0 in the
single-worker pipeline). Its output is the usual
`results/bacon_shor_pymatching.csv`; no per-code benchmark directory is needed.
For a full-syndrome comparison, choose `--decoder bposd --backend cpu`.

The [memory notebook](../../notebooks/Memory/memory_bacon_shor.ipynb) contains
the memory circuit diagram and live MWPM decoding.

### SHYPS memory

The SHYPS targets use the dedicated cyclic-offset schedule with all cyclic
weight-3 gauges, X then Z. Each basis takes three CNOT layers. LightStim's
Builder/Tracker generates the complete detector set and protected observables.

| Target | r | Data qubits | Logical qubits | Code distance | Offsets |
| --- | --- | --- | --- | --- | --- |
| `shyps_49_9_4` | 3 | 49 | 9 | 4 | 0, 2, 3 |
| `shyps_225_16_8` | 4 | 225 | 16 | 8 | 0, 1, 4 |
| `shyps_961_25_16` | 5 | 961 | 25 | 16 | 0, 2, 5 |

Distance is fixed by the selected target; `--distances` is ignored. `--rounds`
defaults to distance, counting complete XZ cycles. The r=5 patch and SE are
supported, but full memory/DEM validation at that size is still pending due to
Tracker construction cost. Use r=3 for an interactive review.

```bash
python benchmarks/memory/run_memory.py \
    --codes shyps_49_9_4 --basis Z X --p-values 0.001 \
    --decoder bposd --backend cpu --num-workers 1 \
    --max-shots 64 --max-errors 65 --batch-size 64

python benchmarks/memory/run_memory.py \
    --codes shyps_49_9_4 --basis Z X --p-values 0.001 \
    --decoder relay-bp --num-workers 1 \
    --decoder-params '{"pre_iter":20,"num_sets":4,"set_max_iter":20}' \
    --max-shots 64 --max-errors 65 --batch-size 64

CUDA_VISIBLE_DEVICES=0 python benchmarks/memory/run_memory.py \
    --codes shyps_49_9_4 --basis Z X --p-values 0.001 \
    --decoder bposd --backend gpu --num-workers 1 \
    --max-shots 64 --max-errors 65 --batch-size 64
```

SHYPS defaults to `bposd` on CPU if no decoder is selected. `mwpf`, `ldpc-bp`,
`mle-ilp` and the optional `tesseract` interface are also exposed by the shared
runner. Install the selected optional backend first. GPU BP+OSD uses one worker;
`CUDA_VISIBLE_DEVICES` selects the device. The standard noisy SHYPS DEM cannot
be decomposed for PyMatching; the CLI reports this instead of dropping error
mechanisms or detectors.

The CSV goes to `benchmarks/memory/results/` through the same runner as other
codes. Its `decoder_params` column contains effective parameter overrides and
defaults supplied by the runner. These parameters participate in checkpointing
and plot grouping, so different solver settings remain separate. Omitted
backend-internal defaults follow the installed backend version.

All noise rates default to each swept p, including final data readout. Use
`--p-idle 0 --p-1q 0` to match the [memory notebook](../../notebooks/Memory/memory_shyps.ipynb),
which displays two complete cycles. The CLI retains all X/Z detectors and
scores any error among all protected logical observables. The commands above
are small interface checks, not enough shots for a performance comparison.

### Rotated surface code with a center data defect

This target runs `d` pre-defect rounds, measures and disables the center data
qubit, then runs `d` rounds alternating the affected Z and X gauge checks.
Unaffected checks remain active throughout. Both Z- and X-memory experiments
are supported. `--rounds` sets the pre-defect stage length. The CSV reports
the block failure probability for the complete experiment and leaves the
per-round rate and its standard error empty because the extraction schedule
changes at the defect.

```bash
venv/bin/python benchmarks/memory/run_memory.py \
    --codes rotated_sc_defect \
    --distances 3 5 7 \
    --p-values 1e-3 2e-3 5e-3 \
    --basis Z --decoder pymatching --num-workers 8
```

### Surface code family comparison
```bash
venv/bin/python benchmarks/memory/run_memory.py \
    --codes rotated_sc unrotated_sc toric \
    --distances 3 5 7 \
    --p-values 1e-3 2e-3 5e-3 1e-2 \
    --decoder pymatching --num-workers 8
```

### BB codes (CPU, smaller scale)
```bash
venv/bin/python benchmarks/memory/run_memory.py \
    --codes bb_72_12_6 bb_144_12_12 \
    --p-values 1e-3 3e-3 5e-3 1e-2 \
    --decoder bposd --backend cpu --num-workers 4
```

### BB codes (GPU)
```bash
venv/bin/python benchmarks/memory/run_memory.py \
    --codes bb_72_12_6 bb_108_8_10 bb_144_12_12 \
    --p-values 1e-3 2e-3 5e-3 1e-2 \
    --decoder bposd --backend gpu
```

### HGP product-coloration memory (GPU)

```bash
venv/bin/python benchmarks/memory/run_memory.py \
    --codes hgp_13_1_3 hgp_18_2_3 hgp_225_9_4 \
    --p-values 1e-3 2e-3 3e-3 \
    --basis Z X \
    --decoder bposd --backend gpu
```

With `--rounds` omitted, the three instances use their declared distances
`3`, `3`, and `4`. The first two are structural reference anchors: their HGP
patches are exactly the distance-3 unrotated surface code and, up to a
coordinate transpose, the distance-3 toric code. The third is the qLDPC
memory benchmark instance.

The bundled `[[225,9,4]]` seed is a fixed, independently generated
`(3,4)`-biregular instance with the same parameters as the smallest code in
arXiv:2308.08648. It is not the authors' unpublished random matrix. Result
rows identify its SE circuit explicitly as `product_coloration`.

The benchmark CLI intentionally selects complete, reproducible instances by
name instead of parsing parity-check matrices inline. For an arbitrary pair
`H1, H2`, construct `HGPCode(H1, H2, d=...)` programmatically.

### Both Z and X basis
```bash
venv/bin/python benchmarks/memory/run_memory.py \
    --codes rotated_sc --distances 3 5 \
    --p-values 1e-3 5e-3 1e-2 \
    --basis Z X --decoder pymatching
```

### Color Code X/Y/Z memory experiments

```bash
venv/bin/python benchmarks/memory/run_memory.py \
    --codes color --distances 3 5 \
    --color-se-circuits space_multiplexing bell_multiplexing \
        bell_flagging time_multiplexing \
    --p-values 1e-3 2e-3 4e-3 \
    --basis X Y Z --decoder mwpf --num-workers 16
```

`middle_out` is intentionally omitted because its memory interface currently
supports X/Z, not Y.

### Phenomenological noise model
```bash
venv/bin/python benchmarks/memory/run_memory.py \
    --codes rotated_sc --distances 3 5 7 \
    --p-values 1e-3 5e-3 1e-2 \
    --noise-model phenomenological --decoder pymatching
```

### High-accuracy run (for paper-quality data)
```bash
venv/bin/python benchmarks/memory/run_memory.py \
    --codes rotated_sc --distances 3 5 7 \
    --p-values 1e-3 2e-3 5e-3 7e-3 1e-2 1.5e-2 \
    --decoder pymatching \
    --max-shots 10000000 --max-errors 500 \
    --num-workers 32
```

## Plotting

```bash
# Single CSV
venv/bin/python benchmarks/memory/plot_memory.py \
    benchmarks/memory/results/rotated_sc_pymatching.csv

# Merge multiple CSVs (e.g. compare codes)
venv/bin/python benchmarks/memory/plot_memory.py \
    benchmarks/memory/results/rotated_sc_pymatching.csv \
    benchmarks/memory/results/bb_72_12_6_bposd.csv \
    --output results/comparison.png

# Filter and title
venv/bin/python benchmarks/memory/plot_memory.py results/*.csv \
    --codes color --se-circuits bell_flagging time_multiplexing \
    --basis Z --distances 3 5 7 \
    --title "Color Code"
```

## Output Format

Results are saved as CSV with one row per completed configuration. Selected columns include

```
code, distance, h_n, p, basis, rounds, se_circuit, mode, p_idle, p_1q,
p_idle_mode, p_1q_mode, detector_basis,
noise_model, decoder_name, backend, decoder_params, sweep_coordinates,
decoder_time_limit, on_decode_failure, layout, block_class,
shots, errors, accepted, rejected, acceptance, logical_error_rate, seconds,
n_data, n_total, k
```

Default output path: `benchmarks/memory/results/<codes>_<decoder>.csv` for
decoding, or `<codes>_full_postselection.csv` in the same directory for full
postselection. `h_n` is the H-code size (zero for other codes); `mode`
distinguishes the evaluation rules. In decode mode, `rejected` also counts
shots discarded by the configured decoder failure policy.

For repeated memory cycles, `block_failure_probability` is the measured
fraction of accepted shots that failed. With block failure probability
`P` over `R` cycles, `logical_failure_rate_per_round` reports
`1 - (1 - P) ** (1 / R)`. This gives the constant per-cycle failure
probability whose survival probability over `R` cycles equals `1 - P`.
It is a normalization of the block measurement. Inferring a per-cycle
logical bit-flip probability would require a model for cancellation of flips.

The `results/` directory is git-ignored. Benchmark data stays local unless it
is deliberately published elsewhere.

## Checkpointing

The runner automatically skips tasks already present in the output CSV.
Safe to interrupt with Ctrl+C and resume — just re-run the same command.
The SE circuit, H-code size, and evaluation mode are part of the checkpoint
key, so their configurations can safely share one CSV.
Idle/one-qubit noise rates and detector selection
also distinguish checkpoint entries and plot curves. Older CSVs are migrated
with their original uniform-noise and full-detector defaults.

The two noise-mode columns distinguish rates that follow the swept p from
fixed overrides, even where a fixed rate equals one point of the p sweep.
