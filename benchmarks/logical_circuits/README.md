# Logical Circuits Benchmark

Benchmarks for multi-patch logical circuit protocols: Bell-state teleportation,
S-gate teleportation, and magic state distillation (LS and TG 7-to-1).

All experiments share a single runner with per-task checkpointing. Use `--experiment` for the protocols below. Passing `--config FILE` runs the local experiment declared in the file through the [shared experiment-config CLI](../../README.md#run-an-experiment-from-json).

## Experiments

| `--experiment` | Protocol | Output CSV |
|---|---|---|
| `bell_tele` | Bell-state teleportation via TG / ZZ-LS / XX-LS | `results/bell_tele_results.csv` |
| `s_gate_tele` | Logical S-gate teleportation via ZZ-LS / transversal CNOT | `results/s_gate_tele_results.csv` |
| `distill_ls` | LS 7-to-1 \|Y⟩ distillation (Steane protocol) | `results/distill_ls_results.csv` |
| `distill_tg` | TG 7-to-1 \|Y⟩ distillation (PQRM hypercube) | `results/distill_tg_results.csv` |
| `all` | All of the above | all four CSVs |

Protocol implementations:
- Bell teleportation: `lightstim/protocols/bell_teleportation.py`
- S-gate teleportation: `lightstim/protocols/gate_teleport.py`
- LS distillation: `lightstim/protocols/ls_distillation.py`
- TG distillation: `lightstim/protocols/tg_distillation.py`

## How to run

```bash
# Quick smoke test (d=3, 2 p-values):
PYTHONPATH=. venv/bin/python benchmarks/logical_circuits/run_logical_circuits.py --quick

# Bell teleportation sweep:
PYTHONPATH=. venv/bin/python benchmarks/logical_circuits/run_logical_circuits.py \
    --experiment bell_tele \
    --distances 3 5 7 \
    --p-values 5e-4 1e-3 2e-3 5e-3

# S-gate teleportation sweep:
PYTHONPATH=. venv/bin/python benchmarks/logical_circuits/run_logical_circuits.py \
    --experiment s_gate_tele \
    --codes unrotated_sc \
    --s-gate-methods ZZ cnot_trans \
    --state-preps logical_gate \
    --distances 3 5 7 \
    --p-values 5e-4 1e-3 2e-3 5e-3

# LS 7-to-1 distillation, circuit-level noise:
PYTHONPATH=. venv/bin/python benchmarks/logical_circuits/run_logical_circuits.py \
    --experiment distill_ls --noise-mode full \
    --distances 3 5 7 \
    --p-values 1e-3 3e-3 5e-3

# LS distillation, injection-only noise (post-selection overhead analysis):
PYTHONPATH=. venv/bin/python benchmarks/logical_circuits/run_logical_circuits.py \
    --experiment distill_ls \
    --noise-mode injection \
    --p-injected 1e-3 5e-3 2e-2

# TG 7-to-1 distillation (GPU recommended for d=7):
PYTHONPATH=. venv/bin/python benchmarks/logical_circuits/run_logical_circuits.py \
    --experiment distill_tg \
    --distances 3 5 7 \
    --p-values 1e-3 3e-3 5e-3 \
    --decoder bposd --backend gpu --num-workers 1

# All experiments:
PYTHONPATH=. venv/bin/python benchmarks/logical_circuits/run_logical_circuits.py --experiment all
```

### Key CLI options

| Flag | Default | Description |
|---|---|---|
| `--experiment` | `all` | Experiment to run (see table above) |
| `--distances` | `3 5 7` | Code distances |
| `--p-values` | `5e-4 1e-3 2e-3 5e-3` | Physical error rates |
| `--codes` | `unrotated_sc` | Codes for S-gate teleportation |
| `--s-gate-methods` | all | S-gate teleportation methods |
| `--state-preps` | `logical_gate` | S-gate resource-state preparation modes (`logical_gate` or `inject`) |
| `--basis`, `--states` | `X Z` | Bell teleportation input states |
| `--noise-mode` | `injection` | Distillation noise placement (`injection`, `full`, or `both`) |
| `--noise-model` | `circuit_level` | Background noise model |
| `--p-injected` | `0.001 0.005 0.02` | Injection noise for `injection` or `both` |
| `--decoder` | per experiment | `pymatching`, `mwpf`, `bposd`, `nv-qldpc-decoder`, `mle-ilp`, or `ionq-beam-search` |
| `--mle-time-limit` | `0` | Soft seconds-per-shot limit for `mle-ilp`; zero is unlimited |
| `--on-decode-failure` | `error` | Count, discard, or ignore decoder timeout/failure shots |
| `--seed` | `0` | Sampling seed |
| `--num-workers` | `4` | Parallel CPU workers (use 1 for GPU) |
| `--max-shots` | `1000000` | Max shots per task |
| `--max-errors` | `100` | Stop after N logical errors |
| `--batch-size` | `10000` | Simulation batch size |
| `--quick` | off | Smoke test at d=3 and two p values |

The formal S-gate benchmark defaults to `unrotated_sc` with `logical_gate`
resource-state preparation. `inject` is available for explicit comparisons, but
it is a non-FT resource-state preparation path. The rotated experiment
requires `inject`. It verifies logical Y with an ideal dynamical S† round
on the output patch followed by X readout. Physical readout and injection
remain subject to the configured noise model. Use BP+OSD for the rotated
experiment because the detector error model can contain non-graphlike terms.
A single round of ZZ surgery does not protect the joint parity against a
measurement error.

> **Decoder guidance**: Bell teleportation (TG protocol) and TG distillation produce
> hyperedge DEMs. Use `mle-ilp` for an exact small-instance reference, `mwpf`
> (CPU), `--decoder bposd --backend cpu`, or `--decoder bposd --backend gpu`
> (CUDA BP+OSD via `cudaq_qec`) for these.
> LS-based experiments (ZZ-LS, XX-LS, LS distillation) use `pymatching`.
> The runner defaults TG distillation to `bposd` on CPU and LS distillation to
> `pymatching` when `--decoder` is omitted.
> The GPU backend requires a visible NVIDIA GPU (`nvidia-smi -L`).

Exact MLE is unlimited by default. Large DEMs can have long solve tails, so a
bounded benchmark should set both `--mle-time-limit` and an explicit
`--on-decode-failure` policy, for example:

```bash
PYTHONPATH=. venv/bin/python benchmarks/logical_circuits/run_logical_circuits.py \
    --experiment distill_tg --distances 3 --p-values 1e-3 \
    --decoder mle-ilp --mle-time-limit 2 --on-decode-failure discard
```

## Output format

Each CSV contains the common shot counts, decoder name and backend, and sweep coordinates. The following lists show experiment-specific selections.

### bell_tele

```
experiment, protocol, state, routing_mult, d, rounds, p,
decoder, decoder_time_limit, on_decode_failure,
shots, errors, logical_error_rate, seconds
```

### s_gate_tele

```
experiment, code, method, state_prep, d, rounds, p,
decoder, decoder_time_limit, on_decode_failure,
shots, errors, logical_error_rate, seconds
```

### distill_ls / distill_tg

```
experiment, d, rounds, p_injected, noise_mode, p, p_in,
decoder, decoder_time_limit, on_decode_failure,
shots, post_selected_shots, post_selection_rate,
errors, logical_error_rate, seconds
```

Distillation keeps one specified output and three native outer-code acceptance
checks. Use each protocol's `analyze_observables(circuit, system)` helper for
this selection. Additional `OBSERVABLE_INCLUDE[logical-history]` relations stay
in the exported circuit, but are not automatically made into acceptance checks
or output-error targets. The CLI and notebooks use this explicit policy.

In injection-only mode, the TG benchmark injects seven independent physical
corner errors, so its injection probability is the logical input infidelity.
The LS benchmark instead injects errors on each magic-patch data reset and
calibrates the resulting logical input infidelity `p_in`; its physical
`p_injected` is not interchangeable with `p_in`. The ideal seven-input outer
protocol has

```text
P_accept = (1-p_in)^7 + 7*p_in^3*(1-p_in)^4 + 7*p_in^4*(1-p_in)^3 + p_in^7
p_out = [7*p_in^3*(1-p_in)^4 + p_in^7] / P_accept = 7*p_in^3 + O(p_in^4).
```

The denominator counts accepted shots. Tests enumerate all 128 combinations
of the seven preparation faults, separately from physical-noise decoder smoke
tests; a small Monte Carlo run alone cannot establish cubic scaling.

## How to plot

```bash
# Bell teleportation:
PYTHONPATH=. venv/bin/python benchmarks/logical_circuits/bell-teleportation/plot_bell_tele.py

# S-gate teleportation:
PYTHONPATH=. venv/bin/python benchmarks/logical_circuits/s-gate-teleportation/plot_s_gate_tele.py
```

> Distillation plot scripts are not yet implemented. Results CSV can be inspected directly.
