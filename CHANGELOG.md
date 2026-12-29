# LightStim release notes

## 1.0.0

Released on December 29, 2026. [LightStim 1.0.0](https://github.com/QuTone/LightStim/releases/tag/v1.0.0)
is the first release on [PyPI](https://pypi.org/project/lightstim/1.0.0/).
Install it with `python -m pip install "lightstim==1.0.0"`. The earlier
`v0.1.0` and `v0.1.1` Git tags remain available. Record the software version
with your results and use [CITATION.cff](CITATION.cff) for the paper citation.

If you are comparing published results, check the [decoder and selection changes](#simulation-and-decoding),
[Clifft seeding changes](#physical-t-experiments) and [migration checklist](#migrate-existing-experiments)
before deciding which runs to repeat.

### What you can run

- [Evaluate a surface code memory](docs/api/evaluation.md) from an installed
  package. Check the detector and observable annotations, restrict acceptance
  to available records, then measure the conditional error rate and expected
  qubit-time cost with and without selection.
- Use `Evaluation` on an annotated Stim circuit or file. Inspect records,
  check fixed-input parity coverage, compare spaces and check roles against a
  rebuildable experiment. Live mode enforces record availability for acceptance.
  Final recovery can still use the full syndrome.
- Use `LogicalIntent` with corrected logical Pauli expectations to check a
  declared state. The optional [encoded T example](examples/evaluation/true_t.py)
  samples a physical rotation with Clifft. Its frame and checks are specific
  to that protocol. The example tests sampled trajectories and makes no
  general claim about non-Clifford decoding or fault distance.
- Inspect [atomic operations](docs/api/atomic_operations.md) and detector
  slices, run local JSON experiments and try additional surface, toric,
  color and PQRM code protocols. See [Getting Started](docs/getting_started.md).

### Verification and staged decisions

- Read `result.verification.causality.status` for the combined deadline
  check, including early decisions and gap inputs. Use
  [DecisionStage](docs/api/evaluation.md#name-decisions-and-detector-groups)
  to measure conditional pass rates. A stage with zero entrants has no rate.
- Use `task.estimate_resources(result=result)` for either single or staged
  live acceptance. Recovery can leave an accepted delivery unscored.
- [Check physical faults](docs/api/evaluation.md#distinguish-a-decoding-failure-from-a-silent-logical-flip)
  with `fault_distance` for silent raw flips and `verify_fault_tolerance`
  for accepted errors after recovery. Repeat earlier verification runs
  that used a positive MLE `time_limit` with `time_limit=0`. Wall-clock
  deadlines can change the verdict and now give `inconclusive`.
- Verify the ideal state on accepted samples using
  [DeliveryContext and LogicalIntent](docs/api/evaluation.md#verify-the-delivered-state).
  Annotation comparisons now distinguish tagged rotation placeholders
  from literal Clifford gates. A match between two proxies applies only
  to those schedules.

### Physical T experiments

- Declare T and T_DAG in a unitary block and export the physical program
  with `CircuitBuilder.to_clifft_text()`. The tracker follows tagged
  Clifford proxies. [Verify the delivered state](docs/api/evaluation.md#verify-a-physical-t-delivery)
  in Steane T teleportation, transversal T on the 15-qubit PQRM code and
  distance-three color-code cultivation up to the double-check. The PQRM
  example isolates the phase layer with direct transversal X or Y readout.
- [Estimate logical state infidelity](docs/api/evaluation.md#measure-logical-target-errors-in-the-three-t-examples)
  for a fixed input with `result.metrics.logical_infidelity` after ideal
  recovery on live acceptances. Use `result.metrics.in_code_infidelity`
  for full postselection. Each has its own counts and confidence interval.
  The original result fields remain available.
  Import `evaluate_magic_state` and its return type `MagicStateResult`
  from `lightstim.evaluation`. The previous `lightstim.protocols.magic_state`
  import still works. The cultivation benchmark includes idle depolarization.
- `evaluate_magic_state` and `verify_logical_intent` now mix each run seed
  before Clifft assigns consecutive batch seeds. Rerun pooled experiments that used adjacent
  seeds for multiple batches of the same circuit, as they could repeat
  entire batches. Fixed seeds produce different draws after this change.
- [Compile a feedback table](docs/api/simulation.md#compile-a-feedback-table)
  from a stateless decoder for a small, fixed decision model. The Steane
  example applies the predicted flip to the raw measurement parity in Clifft.
- Fix PQRM hypercube encoding and transversal phase operations on patches
  whose global data indices differ from the original hypercube labels.

### Simulation and decoding

- Import `SimulationPipeline` and `DecoderConfig` from `lightstim.simulation`
  to simulate a circuit directly. The original `decoder_backend` imports
  remain available.
- Sinter is optional for core simulation, MLE-ILP and PyMatching. Use
  `lightstim[sinter]` for Sinter export and file-based decoding.
  The `decoders` and `dev` extras continue to install Sinter.
- The decoder registry supports optional sector solvers. PyMatching, MWPF
  and MLE-ILP share [complementary gap scoring](docs/api/simulation.md#confidence-and-logical-sectors).
  Native callers can request independent confidence scores in `DecodeResult`.
- Decoder plugins can compile once per `DecoderContext` and return unpacked
  predictions and per-shot diagnostics in `DecodeResult`. Existing Sinter
  plugins and packed callers remain supported. Use `as_sinter_decoder` to
  export native plugins.
- The optional CPU decoder extra now uses LDPC 3 for `ldpc-bp`, `bposd`,
  `bplsd` and `vibe`. Relay-BP uses its matrix API. A legacy CPU
  `ms_scaling_factor=0` warns and selects fixed normalization `0.875`.
  [Review the migration notes](docs/api/simulation.md#migrating-cpu-decoders-to-ldpc-3)
  before comparing experiments with LDPC 2.
- CPU BP+OSD and Relay-BP now expose convergence to LightStim failure policies
  and decoder chains. The Sinter interface still scores packed predictions.
- Repeat pipeline runs that used a NumPy array containing only index 0
  for raw or corrected observable selection. That filter could be skipped.
  Array and list selections now agree.
- In 7-to-1 distillation, LS now checks every requested output and TG
  honors tagged detector filters even after an observable basis change.
  Recheck runs using multiple LS targets or transformed TG observables
  with tagged filters. The analysis helpers also handle Boolean parity
  matrices and NumPy exclusions containing only index 0.
- Passing an invalid `decoder_config` such as `False`, `""` or `{}`
  raises `TypeError`. Use `None` for the pipeline default. A conflicting
  pair of CUDA-Q scaling aliases raises `ValueError`. A manual probability
  vector and the unused `save_resume_filepath` option now issue warnings.

### Installation and compatibility

- Python 3.11 or newer is required. The release wheel targets are CPython
  3.11–3.13 on Linux x86-64 (`manylinux_2_27` and `manylinux_2_28`). The source distribution
  supports a reference implementation when optional native kernels cannot
  be built. Other platforms depend on available build tools and dependencies.
- The core package requires PyMatching 2.3.1 or newer. For physical T
  sampling use `lightstim[clifft]==1.0.0` with Python 3.12. If you set
  `CLIFFT_PYTHON`, upgrade Clifft in that worker from 0.7.0 to 0.15.0.
  Installing the extra on Python 3.11 skips Clifft.
- The `server` extra supplies FastAPI and Uvicorn. The application,
  benchmark runners and notebooks require a Git checkout. For links to
  notebooks, figures and guides outside the source distribution, see
  the [versioned repository](https://github.com/QuTone/LightStim/tree/v1.0.0).

### Public API scope

| Scope | Entry points |
| --- | --- |
| Recommended | `from lightstim import Evaluation`, then [verify and run](docs/api/evaluation.md#choose-the-task-settings). Import experiment classes from `lightstim.protocols`. Existing submodule paths remain available. |
| Stable specialized APIs | Documented patch, builder and noise APIs, verification reports, staged selection, resource estimates, [SimulationPipeline, DecoderConfig and decoder plugins](docs/api/simulation.md), and Stim sampling in `lightstim.simulation.simulator_backend`. |
| Compatibility | `Evaluation.from_stim`, per-call mode and decoder arguments, `audit_acceptance`, legacy `simulation.clifft_backend` imports and both `ExperimentTask` imports remain available. `QECSimulator` remains deprecated. |
| Experimental | Clifft integration, physical T export and feedback tables, protocol-specific T examples, their noisy recovery model and extended-text Born evaluation. The Clifford schedule alone cannot validate a physical rotation. |
| Internal | Underscore-prefixed modules and implementation details of individual solver adapters. |

### Migrate existing experiments

- Recheck custom circuits that passed a Stim `REPEAT` block to
  `apply_unitary_block(..., noiseless=True)`. Earlier versions could drop
  those gates from the emitted circuit while the tracker applied them.
- Recheck sweeps that reused one injector and enabled idle noise after
  starting at zero, or switched between biased and depolarizing idle
  channels. The built-in injectors now read those settings at injection.
  Create a new `Evaluation` for each point to capture the resulting circuit.
- Use integer simulation limits. `SimulationPipeline` accepts zero shots
  or zero allowed errors as an immediate stop. Batch size and worker
  count must be positive integers.

- Use nonnegative integer round counts for `MemoryExperiment` and
  `CircuitBuilder.apply_syndrome_extraction`. Negative
  or fractional counts could produce an unintended schedule. At injection,
  invalid standard noise probabilities now raise an error. Check earlier
  sweeps for negative or NaN rates that could silently disable channels.

- [PR #162](https://github.com/QuTone/LightStim/pull/162) removed
  `YMemoryExperiment`. For new Y injection experiments, import
  `StateInjectionExperiment` from `lightstim.protocols.state_injection` and
  use `StateInjectionExperiment(inject_state="Y")`. This protocol uses a
  different schedule. To reproduce the historical Y storage comparison,
  use [commit dacf2eebdc29](https://github.com/QuTone/LightStim/commit/dacf2eebdc292db2d7980cdcec77a255b5b93565).
- Measuring a logical error rate requires at least one declared observable. In
  `SimulationPipeline`, `target_observable_indices=None` selects all
  declared IDs. Explicit targets must be distinct declared nonnegative
  integer IDs. If the only declared ID is 3, use `[3]` or `None`.
  Selecting `[]`, `[3, 3]` or `[0]` raises an error. For a retained
  state with no readout, check its logical expectations separately.
- Guard against missing denominators before formatting or averaging rates.
  `SimulationStats.logical_error_rate` returns `None` when no shots are
  scored. With no attempts, `post_selection_rate` is also `None`.
  `sample_full_postselection` uses `NaN` for an undefined rate. Missing
  batch values can appear as `NaN` in tables, blank cells in CSV or
  `null` in JSON. Zero errors among scored shots still yields a measured zero.
- In live evaluation, use `accepted / shots` for acceptance and
  `errors / scored` for conditional logical error rate. A decoder discard
  leaves an accepted shot unscored. The lower-level pipeline now includes
  `pre_decode_shots` in batch output alongside `post_selected_shots`.
  Rename any `run_batch` metadata keys that collide with result columns
  before running a sweep. Such collisions now raise an error.
- Use `stats.ler_interval()` for the two Wilson score endpoints.
  `stats.ler_error_bar()` now returns half the Wilson width. The endpoints
  can be asymmetric around the estimate. Both methods return `None`
  when no shots are scored. For a fixed number of independent attempts,
  set `max_errors` equal to `max_shots`. Stopping early on the error
  count can change interval coverage.
