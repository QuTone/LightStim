# LightStim release notes

## Unreleased

- Declare T and T_DAG in a unitary block and export the physical program
  with `CircuitBuilder.to_clifft_text()`. The tracker follows tagged
  Clifford proxies. [Verify the delivered state](docs/api/evaluation.md#verify-a-physical-t-delivery)
  in Steane T teleportation, transversal T on the 15-qubit PQRM code and
  distance-three color-code cultivation up to the double-check. The PQRM
  example isolates the phase layer with direct transversal X or Y readout.
- [Measure a noisy logical target error](docs/api/evaluation.md#measure-logical-target-errors-in-the-three-t-examples)
  on each example with a specified ideal terminal recovery. Live acceptance
  and full postselection have separate counts and confidence intervals.
  The cultivation benchmark includes idle depolarization.
- [Compile a feedback table](docs/api/simulation.md#compile-a-feedback-table)
  from a stateless decoder for a small, fixed decision model. The Steane
  example applies the predicted flip to the raw measurement parity in Clifft.
- Fix PQRM hypercube encoding and transversal phase operations on patches
  whose global data indices differ from the original hypercube labels.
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

## 1.0.0

This is the first LightStim release prepared for PyPI. The earlier
`v0.1.0` and `v0.1.1` Git tags remain available. Once published, install
the release with `python -m pip install "lightstim==1.0.0"`. Record the
software version with your results and use [CITATION.cff](CITATION.cff)
for the paper citation.

### What you can run

- [Evaluate a surface code memory](docs/api/evaluation.md) from an installed
  package. Check the detector and observable annotations, restrict acceptance
  to available records, then measure the conditional error rate and expected
  qubit-time cost with and without selection.
- Use `Evaluation` on an annotated Stim circuit or file. Inspect records,
  check fixed-input parity coverage, compare spaces and check roles against a
  rebuildable experiment. Live mode enforces record availability for acceptance.
  Final recovery can still use the full syndrome.
- Use `LogicalIntent` with corrected logical Pauli expectations to score a
  declared state. The optional [encoded T example](examples/evaluation/true_t.py)
  samples a physical rotation with Clifft. Its frame and checks are specific
  to that protocol. The example tests sampled trajectories and makes no
  general claim about non-Clifford decoding or fault distance.
- Inspect [atomic operations](docs/api/atomic_operations.md) and detector
  slices, run local JSON experiments and try additional surface, toric,
  color and PQRM code protocols. See [Getting Started](docs/getting_started.md).

### Installation and compatibility

- Python 3.11 or newer is required. The release wheel targets are CPython
  3.11–3.13 on Linux x86-64 (`manylinux_2_28`). The source distribution
  supports a reference implementation when optional native kernels cannot
  be built. Other platforms depend on available build tools and dependencies.
- The core package requires PyMatching 2.3.1 or newer. For physical T
  sampling use `lightstim[clifft]==1.0.0` with Python 3.12. If you set
  `CLIFFT_PYTHON`, upgrade Clifft in that worker from 0.7.0 to 0.15.0.
  Installing the extra on Python 3.11 skips Clifft.
- The `server` extra supplies FastAPI and Uvicorn. The application,
  benchmark runners and notebooks require a Git checkout.
- Use the documented imports in the [evaluation](docs/api/evaluation.md)
  and [simulation](docs/api/simulation.md) guides. Treat the optional
  Clifft integration and protocol-specific examples as experimental.
  Underscore-prefixed modules are internal.

### Migrate existing experiments

- [PR #162](https://github.com/QuTone/LightStim/pull/162) removed
  `YMemoryExperiment`. For new Y injection experiments, import
  `StateInjectionExperiment` from `lightstim.protocols.state_injection` and
  use `StateInjectionExperiment(inject_state="Y")`. This protocol uses a
  different schedule. To reproduce the historical Y storage comparison,
  use [commit dacf2eebdc29](https://github.com/QuTone/LightStim/commit/dacf2eebdc292db2d7980cdcec77a255b5b93565).
- Logical error scoring requires at least one declared observable. In
  `SimulationPipeline`, `target_observable_indices=None` selects all
  declared IDs. Explicit targets must be distinct declared nonnegative
  integer IDs. If the only declared ID is 3, use `[3]` or `None`.
  Selecting `[]`, `[3, 3]` or `[0]` raises an error. For a retained
  state with no readout, score its logical expectations separately.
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
