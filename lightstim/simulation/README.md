# Unified Decoder Backend Architecture

## 1. Goal and Pipeline Summary

**Input**: `stim.Circuit` from Experiment (with detectors, logical observables, noise injected)

**Pipeline (4 steps)**:

1. **Sampling** - `circuit.compile_detector_sampler().sample(batch_size, separate_observables=True)`
2. **Post-selection** - Apply raw detector and observable filters, then optional gap rejection
3. **Decoding** - Pass surviving samples to Decoder; compare predictions with logical observables to compute LER
4. **Parallel execution** - Batch tasks across multiple workers (CPU/GPU) to maximize throughput

Both single- and multi-worker runs sample detector events and observable flips
from the supplied noisy circuit. The DEM configures the decoder; its decomposition
or decoder-side preprocessing must not change the distribution being sampled.
Changing `num_workers` does not change this contract, but does not guarantee
identical random samples or stopping counts.

---

## 2. Detector and observable selection

| Mechanism | Implementation |
|-----------|----------------|
| **Detector tag** | Add `tag="post-select"` when appending a `DETECTOR` |
| **Observable tag** | Tag any `OBSERVABLE_INCLUDE` fragment to select its ID's final XOR |
| **Explicit indices** | Supply a list for the corresponding raw filter to replace its tag selection |

`post_select_detector_indices` and `post_select_observable_indices` each
default to `None`, which follows the circuit tags. An empty list disables
the corresponding raw filter. Post-decode filtering on corrected observables
requires explicit indices.

---

## 3. Decoder Abstraction

- A decoder implements `compile(context)` or the existing Sinter interface.
- `DecoderConfig` holds a name, backend, parameters and failure policy.
- Each registry entry maps a name and backend to a recovery factory and
  an optional sector solver. `list_decoders()` lists primary names across
  backends. Use `list_sector_solvers("cpu")` for CPU gap solvers.

**Decoder support**:

| Name | Backend | Package | Notes |
|------|---------|---------|-------|
| `"pymatching"` | `"cpu"` | `pymatching` | MWPM; alias `"mwpm"` |
| `"bposd"` | `"cpu"` | `ldpc` 3 | BP+OSD, alias `"bp_osd"` |
| `"bplsd"` | `"cpu"` | `ldpc` 3 | BP+LSD, alias `"bp_lsd"` |
| `"vibe"` | `"cpu"` | `ldpc` 3 | Ensemble BP with automatic sector selection |
| `"bposd"` / `"nv-qldpc-decoder"` | `"gpu"` | `cudaq_qec` | GPU BP+OSD via NVIDIA cudaq_qec |
| `"mwpf"` | `"cpu"` | `mwpf`, `sinter` | Keep `bp=False` with LDPC 3 and MWPF 0.2.19. |
| `"relay-bp"` | `"cpu"` | `relay_bp` | Relay-BP; aliases `"relay_bp"`, `"relaybp"` |
| `"tesseract"` | `"cpu"` | `tesseract_decoder`, `sinter` | Beam-search MLE with lazy import |
| `"ionq-beam-search"` | `"cpu"` | IonQ extension in a separate LDPC 2 environment | BP-guided beam search. See [build, workload CLI, failure policies, batching](../../docs/decoder/ionq_beam_search.md) |
| `"ldpc-bp"` | `"cpu"` | `ldpc` 3 | Plain BP (no OSD), via `ldpc.BpDecoder`; aliases `"ldpc_bp"`, `"bp"` |
| `"mle-ilp"` | `"cpu"` | `scipy>=1.9` | Exact most-likely-error via ACG-ALP/RPC with MILP fallback; aliases `"mle"`, `"ilp"` |
| `"chain"` | `"cpu"` | *(none — composes other registered decoders)* | Multi-level escalation, e.g. BP → relay-BP → MLE; aliases `"decoder-chain"`, `"multi-level"` — see §11 |

A known name with no matching backend raises `ImportError`. Some adapters
load native dependencies only when used. A registered GPU decoder still
needs a working CUDA environment.

---

## 4. Unified BP+OSD Parameters

The CPU and GPU BP+OSD backends share the following parameter names for
full-matrix decoding. CPU windows default to OSD-0. With sector passing,
LDPC selects the OSD repair internally.

| Unified param | CPU (`ldpc` 3) | GPU (`cudaq_qec`) | Default |
|---|---|---|---|
| `max_iterations` | `max_iterations` | `max_iterations` | `1000` |
| `bp_method` | `check_update` | `1`/`0` (int) | `'min_sum'` |
| `ms_scaling_factor` | `min_sum_normalization` | `scale_factor` | CPU `0.875`, GPU `0` |
| `osd_order` | `osd_order` | `osd_order` | `10` |
| `osd_method` | `OSD_CS` etc. | `3` (int) | `'osd_cs'` |
| `use_osd` | Always enabled | `use_osd` | `True` |

LDPC 3 uses fixed min-sum normalization. A legacy CPU `ms_scaling_factor=0`
emits a warning and selects `0.875`. See the
[LDPC 3 migration guide](../../docs/api/simulation.md#migrating-cpu-decoders-to-ldpc-3)
for the other parameter mappings, model selection and Sinter behavior.

### Exact MLE parameters

`DecoderConfig("mle-ilp")` is exact for supplied priors in `[0, 0.5]` by default and has
no solve deadline. Large detector error models can have long MILP tails; use a
positive `time_limit` together with an explicit `on_decode_failure` policy when
bounded throughput is more important than completing every shot.

| Parameter | Default | Meaning |
|---|---:|---|
| `time_limit` | `0.0` | Soft seconds-per-shot budget; zero is unlimited |
| `max_prior` | `0.5` | Optional cap applied after validation; `c<0.5` maps each positive `p` to `min(p, c)` |
| `max_cut_rounds` | `200` | Maximum forbidden-set cut rounds before MILP fallback |
| `max_rpc_rounds` | `8` | Redundant-parity-check rounds; zero disables RPC generation |
| `max_rpc_pivots` | `64` | Gaussian-elimination pivots per RPC round |
| `max_rpc_weight` | `256` | Skip denser derived checks |
| `max_rpc_memory_mb` | `512` | Packed RPC workspace cap; zero is unlimited |

Supplied priors must be in `[0, 0.5]`; values above `0.5` are rejected rather
than clamped. The default `max_prior=0.5` changes no accepted prior. A smaller
cap intentionally changes accepted priors above that cap. Zero-probability
mechanisms are fixed off, and probability-0.5 mechanisms have exactly zero
objective weight. A timed-out shot is flagged; `"error"`
counts it as wrong, `"discard"` removes it, and `"ignore"` trusts the partial
prediction.

---

## 5. Simulation Pipeline Architecture

**PipelineConfig** (dataclass):
- `max_shots`, `max_errors` — stopping conditions
- `batch_size` — shots per sampling batch (default 10 000)
- `num_workers` — parallel processes. With multiple workers, LightStim uses `spawn`.
  Use a main guard in scripts and define custom decoder classes at module scope.
- `decoder`: DecoderConfig
- `post_select_detector_indices`: Optional[List[int]] — if None, infer from circuit tags
- `post_select_observable_indices`: Optional[List[int]] — if None, infer from circuit tags
- `post_select_corrected_observable_indices`: Optional[List[int]] — discard shots where corrected observable is non-zero (post-decode)
- `target_observable_indices`: Optional[List[int]] — score all declared IDs by default. An explicit list must contain at least one declared ID and no duplicates.
- `allow_gauge_detectors`: permit non-deterministic detectors in the decoder DEM; also enables decomposition and retains undecomposed errors on failure, consistently for all worker counts
- `output_dir`, `output_filename`, `output_format` — optional CSV/JSON/Parquet output
- `progress_enabled`, `progress_output`, `progress_interval_sec`, `progress_min_delta_shots` — unified progress controls
- `progress_file_path` (+ rotating options) — optional file logging sink

### Interpreting `SimulationStats`

- `shots` counts attempts and `pre_decode_shots` counts survivors of the raw filters and optional gap rejection.
- `post_selected_shots` counts shots scored after decoding, corrected-observable filtering and the configured decoder failure policy.
- `post_selection_rate` is `post_selected_shots / shots`. The conditional `logical_error_rate` is `errors / post_selected_shots`. An empty denominator gives `None`.
- `ler_interval(z=1.96)` gives the Wilson score endpoints and `ler_error_bar(z=1.96)` gives half their difference. Both return `None` when no shots were scored. The default interval is nominally 95% for independent Bernoulli trials with fixed sample size. Error-based stopping can change its coverage.

To audit acceptance against available records, use
`Evaluation.run(..., evaluation_mode="live")`. Its acceptance rate is
`accepted / shots`, and its logical error rate is `errors / scored`.
A subsequent decoder discard increases `unscored` while preserving the
acceptance decision, so `scored = accepted - unscored`.

---

## 6. Worker Model

- **CPU/GPU, with or without post-selection**: unified custom loop; each worker performs sample → post-select → decode
- **Single-process**: one process executes the full loop
- Multiple workers use `spawn`. Guard script entry points and put plugin
  factories in importable modules. Use one worker in notebooks.
- A worker process failure raises `RuntimeError` instead of returning partial or zero-shot results as a successful simulation
- Progress reports the current counts, error rate, Wilson endpoints when defined, elapsed time and ETA.

---

## 7. Native and Sinter decoders

Run the [composition tutorial](../../tutorials/how-to-combine-decoders.ipynb)
to trace a batch from acceptance through recovery. The [plugin tutorial](../../tutorials/how-to-add-new-decoders.ipynb)
shows how to add each capability to the registry.

The pipeline owns sampling, progress, selection and counting. Each worker
builds a `DecoderContext` from its circuit and calls `compile_decoder` once.
The compiled solver consumes unpacked detector batches and returns
`DecodeResult`. The same result type carries predictions and any available
convergence mask, corrections, iteration counts and stage attempts.
Pass `confidence=ComplementaryGap(decoder="mle-ilp")` to `compile_decoder`
to attach scores without filtering. Use `GapRejection` for selection before
recovery. [Inspect both sector costs](../../docs/api/simulation.md#confidence-and-logical-sectors)
or call `list_sector_solvers()` to discover installed backends.

The Sinter adapter supports existing `compile_decoder_for_dem` plugins and
exports native solvers via `as_sinter_decoder`. Bit packing uses little-endian
order. See [the worked example](../../docs/api/simulation.md#compiling-a-decoder-outside-the-pipeline).

---

## 8. Module Layout

```
simulation/
├── __init__.py            # SimulationPipeline and DecoderConfig
├── confidence.py          # detector-only scores and threshold decisions
├── complementary_gap/     # requests, gap results and rejection policy
├── decoder_backend/
│   ├── __init__.py        # public exports: SimulationPipeline, DecoderConfig, SimulationStats, ExperimentTask, dem_to_check_matrices, ...
│   ├── config.py          # DecoderConfig, PipelineConfig, SimulationStats
│   ├── core.py            # model context, native protocols and batch results
│   ├── sinter_adapter.py  # packed compatibility in both directions
│   ├── registry.py        # backend-keyed decoder registry
│   ├── sector.py          # projection, sector bounds and solver interface
│   ├── decoders/
│   │   ├── __init__.py    # soft-imports all decoders; safe if package missing
│   │   ├── pymatching.py  # PyMatchingDecoder (CPU)
│   │   ├── ldpc.py        # BP, BP+OSD, BP+LSD, Vibe and parameter translation
│   │   ├── _matrix.py     # binary prior normalization and offsets
│   │   ├── cudaqx.py      # CudaQxDecoder + CudaQxCompiledDecoder (GPU)
│   │   ├── mwpf.py        # MWPF decoder (CPU)
│   │   ├── relay_bp.py    # Relay-BP decoder (native CPU batches)
│   │   ├── tesseract.py   # Tesseract beam-search MLE (CPU, lazy import)
│   │   ├── ionq_beam_search.py # IonQ BP-guided beam search (CPU, external build)
│   │   ├── mle_ilp.py     # Exact most-likely-error decoder (CPU, SciPy MILP)
│   │   └── chain.py       # Multi-level decoder chain (CPU, composes other decoders)
│   ├── pipeline.py        # SimulationPipeline, ExperimentTask
│   ├── post_select.py     # apply_post_selection, get_post_select_detector_indices
│   ├── progress.py        # ProgressReporter, ProgressSnapshot
│   ├── pcm.py             # dem_to_check_matrices (DEM → sparse PCM + priors)
│   └── worker.py          # _decode_worker_cpu (multiprocessing)
```

---

## 9. Dependencies

- `stim` — circuit representation and sampling
- `sinter` — optional export, file decoding and `sinter.collect` via `pip install "lightstim[sinter]"`
- `pymatching` — MWPM decoder: `pip install pymatching`
- `ldpc` — CPU BP, BP+OSD, BP+LSD and Vibe via `pip install "ldpc>=3,<4"`
- `mwpf` — MWPF decoder: `pip install "mwpf[stim]" "lightstim[sinter]"`
- `relay_bp` — Relay-BP via `pip install "relay-bp>=0.3"`
- `tesseract_decoder` — Tesseract beam-search MLE with `pip install tesseract-decoder "lightstim[sinter]"` (a prebuilt wheel may not match every CPU; build from source if it fails to import)
- IonQ BeamSearchDecoder — optional BP-guided beam search; build its C++ extension separately and follow [the setup guide](../../docs/decoder/ionq_beam_search.md)
- `scipy>=1.9` — exact MLE (`scipy.optimize.milp`)
- `cudaq_qec` — GPU BP+OSD: `pip install cudaq_qec` (NVIDIA GPU required)

---

## 10. Usage

```python
from lightstim.simulation import DecoderConfig, SimulationPipeline
from lightstim.simulation.decoder_backend import ExperimentTask

# CPU PyMatching
pipeline = SimulationPipeline(
    decoder_config=DecoderConfig("pymatching"),
    max_shots=1_000_000,
    max_errors=100,
    num_workers=4,
    progress_output="print",
    progress_interval_sec=10.0,
)
# Multi-worker calls use spawn. Guard script entry points.
if __name__ == "__main__":
    stats = pipeline.run(circuit, json_metadata={"d": 3, "p": 0.001})

# Exact MLE: unlimited by default.
mle_pipeline = SimulationPipeline(
    decoder_config=DecoderConfig("mle-ilp"),
    max_shots=2_000,
    num_workers=4,
)

# A practical bounded run. Timeout shots are explicitly discarded.
bounded_mle_pipeline = SimulationPipeline(
    decoder_config=DecoderConfig(
        "mle-ilp",
        params={"time_limit": 2.0},
        on_decode_failure="discard",
    ),
)

# GPU BP+OSD (cudaq_qec nv-qldpc-decoder)
pipeline = SimulationPipeline(
    decoder_config=DecoderConfig("bposd", backend="gpu", params={
        "max_iterations": 1000,
        "osd_order": 10,
        "osd_method": "osd_cs",
    }),
    max_shots=1_000_000,
    max_errors=100,
    num_workers=1,
    print_progress=True,
)

# Batch mode
tasks = [ExperimentTask(circuit, json_metadata={"p": p}) for p in p_list]
df = pipeline.run_batch(tasks)
```

---

## 11. Multi-Level Decoder Chain

Hierarchical decoding — a fast decoder handles most shots, and only the ones
it fails on escalate to a slower/more powerful decoder — is exposed as the
`"chain"` decoder (`lightstim/simulation/decoder_backend/decoders/chain.py`).
Stage *k+1* receives only rows where `DecodeResult.converged` is false.
`stage_attempts` reports how many rows reached each stage. Use decoders
without a convergence report only as a final stage. The Sinter export
keeps `last_flags` and `last_stage_attempts` for existing callers. The
chain-level failure policy applies after the last stage.

Use the same chain configuration with `Evaluation.run(decoder=chain)`
or a pipeline. A plain list of configurations passed to the pipeline is
shorthand for `DecoderConfig.chain(stages)`.

```python
from lightstim.simulation import DecoderConfig, SimulationPipeline

stages = [
    DecoderConfig("ldpc-bp", params={"max_iterations": 200}),
    DecoderConfig("relay-bp", params={"num_sets": 300}, on_decode_failure="discard"),
]
chain = DecoderConfig.chain(stages)
pipeline = SimulationPipeline(decoder_config=chain, num_workers=1)
```

An unresolved shot advances to the next stage. Only the last stage supplies
the failure policy for the chain. The pipeline validates names in the parent
process before starting any workers.
