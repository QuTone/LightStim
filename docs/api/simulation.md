# LightStim Simulation API Reference

Start with an annotated Stim circuit or file. For example, use the
`circuit` built in the [memory tutorial](evaluation.md#1-decide-before-readout-recover-after-readout).

```python
from lightstim import Evaluation

task = Evaluation(circuit)
result = task.run(shots=256, seed=817)
print(result.metrics)
```

`run` checks the annotations before sampling. Use
`Evaluation(circuit, evaluation_mode="live")` to enforce the record
deadline on acceptance. Recovery can still read the full syndrome.
For custom settings, pass a [DecoderConfig](#decoderconfig) as
`Evaluation(circuit, decoder=config)`. A `run(decoder=...)` override
applies to that call only.

| Task | Entry point | Result |
|---|---|---|
| Evaluate a fixed number of shots | `Evaluation.run` | Verification report and metrics including acceptance and scored counts |
| Run simulation alone, stop on errors or use multiple workers | [SimulationPipeline](#simulationpipeline) | `SimulationStats` per circuit or a batch table |
| Sample detector and logical flips relative to Stim's reference | `lightstim.simulation.simulator_backend.compile_sampler` | Two unpacked boolean arrays |
| Sample a physical Clifford+T program with probes | [ClifftSampler](#clifftsampler) | Records, raw parities and expectations |
| Decode previously sampled rows | [compile_decoder](#compiling-a-decoder-outside-the-pipeline) | Logical flip predictions and optional diagnostics |

For executable examples, [combine a gap rule with a decoder chain](../../tutorials/how-to-combine-decoders.ipynb)
or [implement a native plugin](../../tutorials/how-to-add-new-decoders.ipynb).

## `SimulationPipeline`

Pass a built `stim.Circuit` directly to `pipeline.run(circuit)`. The
pipeline samples and compares target flips without an `Evaluation` task.
It skips `Evaluation.verify()` and live decision checks.
When passing `task.circuit`, only the circuit carries over. Pass any
explicit targets, filters and decoder settings separately.

Set integer limits for `max_shots` and `max_errors`. Zero for either
limit requests zero attempts. Use positive integers for `num_workers`
and `batch_size`. For a fixed number of attempts with automatic
verification, use `Evaluation.run(shots=...)`.

```python
from lightstim.simulation import SimulationPipeline

pipeline = SimulationPipeline(max_shots=1_000_000, max_errors=200, num_workers=4)
if __name__ == "__main__":
    stats = pipeline.run(circuit)
    print(stats.shots, stats.post_selected_shots, stats.logical_error_rate)
```

Pass an `ExperimentTask` or a `(circuit, metadata)` pair per item to
`run_batch`. All items use the pipeline seed. For independent repetitions
of an identical circuit use distinct run seeds.

Both paths use PyMatching by default. Here `decoder_config=None` preserves
that default. To count raw logical flips without recovery use
`Evaluation(circuit, decoder=None)`. To change pipeline recovery pass
`decoder_config=config` with a `DecoderConfig`. The pipeline stops
scheduling batches once either limit is reached. In-flight batches can
take the final error count above `max_errors`.

With `num_workers > 1`, the pipeline uses a local `spawn` context so each
worker starts with its own native thread pools. Put calls to `run` and
`run_batch` under the main guard in scripts. Decoder classes and parameters
must be picklable. Define custom decoders at module scope in an importable
file. Runtime registrations, including those used by chain stages, are
forwarded to workers. Use `num_workers=1` for a decoder defined inside a
function or an interactive session without an importable main module.

### Enumerate physical faults

Use the same pipeline to enumerate faults through a fixed number of independent
physical locations. The pipeline applies its detector, observable, target and
decoder settings. Each section of the report contains the probability of
exactly that fault order, including the probability that all other locations
were quiet.

```python
report = pipeline.enumerate_faults(circuit, max_order=2)
for row in report.per_order:
    print(row.order, row.configurations, row.accepted_mass, row.loss_mass)
print(report.conditional_loss, report.omitted_probability, report.full_loss_bounds)
```

`conditional_loss` conditions on **both** acceptance and the enumerated
orders. With enumerated accepted mass A, accepted loss mass E and omitted
probability R, `acceptance_bounds` gives [A, A + R] and
`full_loss_bounds` gives [E / (A + R), (E + R) / (A + R)] for losses
between zero and one. These bounds account for omitted orders only.
Floating-point rounding and underflow can affect the masses. A zero
computed mass alone cannot exclude a fault witness. A conditional
quantity with zero possible acceptance is `None`. Each two-qubit depolarizing
channel is one location with 15 mutually exclusive alternatives. Measurement
faults flip the reported result, including its use in feedback, while preserving
the quantum state after measurement. The catalogue supports independent
`X/Y/Z_ERROR`, `DEPOLARIZE1/2`, `PAULI_CHANNEL_1/2` and noisy single-qubit,
paired, and Pauli-product readouts. Each `MXX`, `MYY` or `MZZ` pair must
address two distinct qubits, including when a target is inverted. Correlated-error
chains, heralded noise, and noisy `MPAD` raise an error.

#### Count locations separately from Pauli weight

One location is one positive-rate noise channel on one target group in the
expanded physical circuit. Order counts the distinct locations that fire.
Each contributes one mutually exclusive outcome. The configured noise model
determines how many locations follow a gate. Both enumeration backends use
the same catalogue.

| Noise after a CNOT on 0 and 1 | Locations | How XX occurs | Order | Probability of that choice |
| --- | ---: | --- | ---: | ---: |
| `DEPOLARIZE2(p) 0 1` | 1 | Choose XX on the pair | 1 | p/15 |
| `X_ERROR(p) 0 1` | 2 | Choose X on each qubit independently | 2 | p² |

The first row is the standard circuit-level model with `p_2q=p`. Six of
the 15 nonidentity outcomes have weight one and nine have weight two.
Their total probabilities are 2p/5 and 3p/5 respectively. The quiet
outcome has probability 1 − p. A batched instruction such as
`DEPOLARIZE2(p) 0 1 2 3` contributes two independent pairs.

For an exact configuration, multiply the chosen outcome probabilities
and the quiet probabilities at all other locations. The resulting order in
a small parameter p agrees with the location count when every chosen
outcome scales linearly in p and the quiet probabilities stay nonzero
in the limit. The enumerator does not infer these scalings from a rate.
For example, a channel with rate p² still contributes one location.

#### Evaluate physical branches

Both `FaultEnumerator` and `SimulationPipeline.enumerate_faults` default
to `backend="auto"`. For ordinary Stim circuits this uses deterministic
Clifford detector and observable flip signatures relative to the noiseless
reference. Extended text containing `T`, `T_DAG` or `EXP_VAL` selects
`"born"`. Forcing `"clifford"` on this text raises an error. Use physical
instructions since a Clifford drawing substitute cannot restore a missing
rotation. The Born evaluator applies gates
to sparse complex amplitudes and integrates the supported measurement, reset,
and feedback branches for each **joint** fault set. Arithmetic is floating
point. Ordinary Clifford input can also request `backend="born"` to use this
calculation with Stim's reference parities. Extended inputs use raw record
parities with zero reference by default. Supply `detector_reference` and
`observable_reference` when the expected parities differ.

```python
import math
from lightstim.simulation import SimulationPipeline

# A single T prepares (|0> + exp(i*pi/4)|1>)/sqrt(2) from |+>.
# EXP_VAL returns the conditional Pauli expectations in declaration order.
physical = "H 0\nX_ERROR(0.02) 0\nT 0\nX_ERROR(0.02) 0\nEXP_VAL X0 Y0"

def magic_state_infidelity(corrected_target_bits, expectations):
    x, y = expectations
    return (1 - (x + y) / math.sqrt(2)) / 2

report = SimulationPipeline().enumerate_faults(physical, max_order=2, loss=magic_state_infidelity)
assert math.isclose(report.conditional_loss, 0.01)
```

Use the same physical experiment to check the first accepted failure order.

```python
from lightstim.analysis.faults import FaultEnumerator
from lightstim.evaluation import verify_fault_tolerance

experiment = FaultEnumerator(physical, loss=magic_state_infidelity)
check = verify_fault_tolerance(experiment, max_order=2)
assert check.minimum_order == 1
assert check.first_failure.faults == ((1, 0),)
assert math.isclose(experiment.evaluate(check.first_failure.faults).accepted_loss, 0.5)
```

The first X location leaves the input |+⟩ unchanged. An X after T
reverses the Y component, giving infidelity 1/2. Each witness lists
zero-based (location, alternative) pairs. Each order counts distinct
configurations with positive acceptance in `accepted_configurations` and
the subset with conditional loss above `loss_tolerance` in
`harmful_configurations`. This check precedes physical probability weighting.
`first_failure` survives even with `witness_limit=0`. The tolerance is zero
for Clifford signatures and defaults to 1e-12 for numerical Born branches.
If a Born projection removed at the roundoff threshold could change the
first failure order after postselection, verification returns
`inconclusive`. The enumerator records the earliest ambiguous order in
`first_unresolved_order`. This guard covers dropped projection mass,
and does not provide a bound on all floating-point errors.
Probability masses include smaller losses too. This test is specific to
the supplied branch loss. See [the memory example](evaluation.md#distinguish-a-decoding-failure-from-a-silent-logical-flip)
for the separate all-detectors-quiet distance.

The standalone report includes the decoder settings and resolved target
IDs, even for an inconclusive check. With a custom branch loss,
`observable_failure_mode` is `None`. Keep the physical input, selection
rules, references, custom loss and any explicit decoder model with the
report to replay the experiment.

With a decoder, pass `decoder_model=...` for extended physical text containing
detectors or observable frame bits. The caller is responsible for matching
detector order, logical labels and references to that model. The enumerator
caches each observed syndrome's prediction and success flag, so the decoder
must return the same decision and flag for repeated inputs. Use the default
`time_limit=0` for MLE-ILP, including in a chain. With a positive deadline
the prediction can depend on runtime conditions. Timed enumeration gives an
estimate and `verify_fault_tolerance` returns `inconclusive`. Check that
custom plugins are deterministic before using them for verification.

The optional `loss(corrected_target_bits,
expectations)` receives corrected bits in target-index order and returns
a loss in [0, 1]. The default loss uses the configured observable failure
mode and skips undeclared padding columns. An explicit empty target list
requires a custom loss. An `EXP_VAL` probe also requires an explicit loss.
Without observables, enumeration can still report acceptance and decoder
failures. A zero loss in that case gives no evidence of logical fidelity.
For a deterministic Clifford circuit the pipeline builds its usual decoder
model automatically. An explicit model also works for channels whose exact
physical enumeration is supported but whose DEM Stim cannot directly produce
for the configured decoder.

For identity recovery, or to replay individual witnesses, use the standalone
analyzer. `FaultEnumerator(decoder_config=None)` disables recovery.
`SimulationPipeline(decoder_config=None)` uses its default PyMatching decoder.
Pass the same decoder configuration, detector selection and reference
bits to reproduce a decoded pipeline experiment.

```python
from lightstim.analysis.faults import FaultEnumerator

audit = FaultEnumerator(circuit)
report = audit.enumerate(max_order=2)
for witness in report.witnesses:
    for site, alternative in witness.faults:
        location = report.locations[site]
        print(location.instruction_index, location.target_start, location.alternatives[alternative])
    assert audit.evaluate(witness.faults) == witness.response
```

Witness indices refer to this flattened circuit's positive-rate physical
catalogue. Witnesses include up to `witness_limit` harmful configurations per
order. Born witnesses must have conditional loss above
`QuantumLimits.roundoff_tolerance`. The report retains the computed numeric losses.
`max_configurations` bounds the number of physical configurations through
`max_order`. `QuantumLimits` bounds circuit expansion, live state sizes,
branches and work for each fixed-fault propagation. The generic Born backend is
intended for small circuits and bounded witnesses. An exceeded limit raises
an exception. Enumeration works with the core LightStim dependencies.

### Sampling source

The sampler draws from the supplied noisy circuit. The detector error model
(DEM) configures the decoder separately. With `sampler_backend="stim"` (the
default), each worker uses `circuit.compile_detector_sampler()`.

For Clifford circuits whose instructions Clifft supports, choose
`sampler_backend="clifft"` to draw the measurement records with Clifft.
Install Clifft in the Python 3.12+ environment running LightStim. The sampler
uses that environment by default. The [installation instructions](#clifftsampler)
also cover running Clifft in a separate environment.
The pipeline converts those records to detector events and observable flips
relative to Stim's noiseless reference. Both backends then use the same
post-selection, decoder, and error accounting.

```python
pipeline = SimulationPipeline(sampler_backend="clifft", num_workers=2)
if __name__ == "__main__":
    stats = pipeline.run(clifford_circuit)
```

Samples follow the same model across worker counts. Work scheduling can change
the exact draws. A failed worker raises `RuntimeError`. The Clifft pipeline requires
measurement record targets in `OBSERVABLE_INCLUDE`. Unsupported instructions
raise a compilation error. For extended Clifford+T circuit text and `EXP_VAL`,
use the standalone sampler below.

### Post-selection modes

| Parameter | What it filters | Typical use |
|---|---|---|
| `post_select_detector_indices` | Shots with any detection event at raw index *i* | State injection ancilla |
| `post_select_observable_indices` | Shots with a raw (pre-decode) observable flip | Rarely used |
| `soft_postselection` | Shots with invalid or insufficient confidence under a `GapRejection` rule | [Combine a gap with recovery](#combining-selection-and-recovery) |
| `post_select_corrected_observable_indices` | Shots where decoder-corrected observable is 1 | Magic state distillation — post-select on output qubits |

The two raw filters are independent. For each, `None` follows that kind of
`post-select` tag. An explicit list replaces the tags, and `[]` disables that
filter. A tag on any fragment of an observable selects the final XOR of all
its fragments. Corrected-observable filtering requires explicit indices.
All explicit filters require distinct, declared detector or observable IDs.
Optional gap rejection runs after the raw filters and before final recovery.

`SimulationPipeline.run` needs at least one target observable. The default
`target_observable_indices=None` uses all declared observables. An explicit
list must contain distinct declared IDs. An empty list raises `ValueError`.
Use `observable_failure_mode="any"` to count any residual flip as an error
or `"parity"` to count an odd number of residual flips.

Set `evaluation_mode="live"` when constructing an `Evaluation` task.
Before sampling, `run()` checks that the records used for acceptance,
including the gap inputs, are available at the declared boundary.
Final decoding can use the full syndrome.

### `allow_gauge_detectors`

Set `True` only for circuits where some detectors are intentionally non-deterministic
(e.g. intentionally retained gauge measurements). The default `False` rejects
non-deterministic detectors during DEM construction.

For compatibility, `True` also enables DEM decomposition with
`ignore_decomposition_failures=True`. Stim retains any undecomposed hyperedges;
the chosen decoder must support them. These settings apply to both single- and
multi-worker execution and do not change the circuit used for sampling. The
pipeline emits a warning when this option is enabled.

---

## Compile a feedback table

For a small, fixed decision model, tabulate the existing decoder before
running the quantum circuit. Here each of two checks predicts a different
logical flip. Only the first logical measurement needs a correction.

```python
import stim
from lightstim.simulation.decoder_backend import (
    DecoderContext, compile_feedback_table, get_decoder,
)

model = stim.DetectorErrorModel("error(0.1) D0 L0\nerror(0.2) D1 L1")
table = compile_feedback_table(
    get_decoder("pymatching"), DecoderContext(dem=model), target_observables=(0,),
)
assert table.entries == (0, 0, 1, 1)
print(table.to_clifft("flips", rec_offsets=(-2, -1)))
```

Supply one record per detector, in order, with its reference bit already
removed. These records must be available at the decision point. Detector 0
is the most significant index bit. The emitted `MCONTROL` appends one
predicted flip per target in request order. XOR a prediction with the raw
logical parity once to obtain the control bit. The [Steane notebook](../../notebooks/LogicalOps/steane_t_teleportation.ipynb)
shows each record and compares the resulting branches.

This requires a deterministic, stateless decoder defined on all input
patterns. One table accepts 1 to 16 inputs and 1 to 32 targets. Preparation
cost grows as `2**n` for n checks. Clifft can run this table without a host
callback. A changing model or unbounded history needs a different approach.

## `ClifftSampler`

`lightstim.simulation.simulator_backend.ClifftSampler` samples physical Clifford+T
circuit text in batches. In a Python 3.12+ environment, install the Clifft
extra for LightStim 1.0.0.

```bash
python -m pip install 'lightstim[clifft]==1.0.0'
```

```python
from lightstim.simulation.simulator_backend import ClifftSampler

circuit = "RX 0\nT 0\nEXP_VAL X0\nEXP_VAL Y0\nMX 0\n"
with ClifftSampler(circuit, seed=42) as sampler:
    batch = sampler.sample_batch(1024)

print(batch.expectations.mean(axis=0))  # [1/sqrt(2), 1/sqrt(2)]
```

The former `lightstim.simulation.clifft_backend` import remains available.

On Python 3.11 the extra skips Clifft. Install `clifft==0.15.0` in a separate
Python 3.12+ environment and set `CLIFFT_PYTHON` to that environment's Python
executable before running LightStim. Upgrade any older 0.7.0 worker as well.
This setting applies to both the sampler and the
pipeline. Standalone sampler callers can also specify `python_executable`
directly if they need a per-instance override. `sampler.clifft_version` reports
the version loaded by the worker.

The sampler compiles once per instance. Each `ClifftBatch` array has one row per
attempted shot and zero columns if that output is absent from the circuit.

| Field | Meaning |
| --- | --- |
| `measurements` | Classical measurement records in circuit order |
| `detectors` | Raw XOR parities of the declared detector records |
| `observables` | Raw XOR parities at the declared observable indices |
| `expectations` | Values of the explicitly supplied `EXP_VAL` probes, in circuit order |

Raw parities can be nonzero on ideal circuits. An ideal true-T circuit can also
have intrinsically random logical readout. Interpret results using the
experiment's reference, acceptance policy, and metric. This low-level sampler
leaves that interpretation to the caller, independently of the Stim LER pipeline.
The sampler removes ordinary Stim tags and preserves Clifft's named control
tables. `MPARITY` and `MCONTROL[name]` append computed bits to the measurement
record. Count these bits when addressing subsequent `rec` targets.

The sampler passes `runtime_frame="auto"` to Clifft by default. This allows
record-controlled gates such as `CS rec[-1] 0`. Set `runtime_frame=False` to
disable runtime frames or `True` to try them even on narrower circuits.
The returned `EXP_VAL` columns already reflect the gates executed before
each probe.

The `threads` option defaults to one worker thread. `max_peak_rank` limits the
peak active width of Clifft's full-output sampling plan (default `24`).
`timeout` limits each compile or sample request in seconds (default `300`).
On a failed request the sampler
closes its worker. Use the same seed, batch sizes, thread count, and runtime to
replay a run. Each direct `ClifftSampler` call to `sample_batch` uses
`(seed + batch_index) % 2**64`. Allocate disjoint seed ranges for independent
runs. The Clifft paths in `SimulationPipeline`, `evaluate_magic_state`
and `verify_logical_intent` mix the run seed before allocating batch seeds.

---

## `DecoderConfig`

```python
from lightstim.simulation import DecoderConfig

config = DecoderConfig("mle-ilp", params={"time_limit": 1.0})
```

Use a [registered name and backend](#available-decoders). CPU is the
default. For unresolved predictions, `on_decode_failure="error"` counts an
error, `"discard"` excludes the shot from the error rate and `"ignore"` uses the
prediction. A discarded prediction after live acceptance still counts
towards acceptance. Without failure flags the policy has no effect.

### Combining selection and recovery

Choose a solver for the **acceptance decision** independently of the decoder
for **logical recovery**. Start with an `Evaluation` named `selected` as in
[the live memory example](evaluation.md#restrict-the-inputs-to-acceptance).
The first two objects determine which shots reach the decoder. Changing the
recovery configuration leaves that decision intact.

```python
from lightstim.evaluation import ComplementaryGap, GapRejection
from lightstim.simulation import DecoderConfig

metric = ComplementaryGap(
    decoder="mle-ilp", observable=0,
    detector_indices=selected.available_detector_indices,
)
rule = GapRejection(2, gap=metric, require_exact=True)
recovery = DecoderConfig("pymatching")
assert selected.verify_causality(soft_postselection=rule).status == "ok"

report = selected.run(
    shots=128, seed=817, batch_size=128,
    soft_postselection=rule, decoder=recovery,
)
print(report.metrics)
```

With LDPC 3 installed, replace just `recovery` and repeat the run.

```python
recovery = DecoderConfig.chain([
    DecoderConfig("ldpc-bp", params={"max_iterations": 1}),
    DecoderConfig("bplsd", on_decode_failure="error"),
])
```

| Goal | Where to configure it |
|---|---|
| Keep only shots with a sufficient gap | `soft_postselection=rule` in `Evaluation.run` or `SimulationPipeline` |
| Inspect confidence for every decoded row | `confidence=metric` in `compile_decoder` |
| Retry a failed prediction | `DecoderConfig.chain` with explicit convergence flags before the last stage |
| Handle unresolved predictions | `on_decode_failure` on the last decoder configuration |

The [composition notebook](../../tutorials/how-to-combine-decoders.ipynb)
checks these choices against the same sampled rows. It also shows how
to inspect `stage_attempts` and export recovery alone to Sinter.

### Compiling a decoder outside the pipeline

Use the same API for a LightStim plugin and a Sinter decoder. A context
holds the original circuit and builds the DEM and sparse matrices on demand.
Each stage can use the full model or request `context.graphlike`. When you
pass `DecoderContext(dem=model)` the supplied model is authoritative. Supply
a decomposed DEM for a decoder that requires one.

```python
from lightstim.simulation.decoder_backend import (
    DecoderContext, as_sinter_decoder, compile_decoder, get_decoder,
)

context = DecoderContext(circuit)
model = compile_decoder(get_decoder("pymatching"), context)
det, obs = circuit.compile_detector_sampler(seed=7).sample(256, separate_observables=True)
result = model.decode_batch(det)
failed = (result.predictions != obs).any(axis=1)
```

Native plugins implement `compile(context)` and return a solver with
`decode_batch(syndromes) -> DecodeResult`. Input and predictions are unpacked
binary arrays, one row per shot, with all detector or observable columns in
their original order. A solver sees only detector data. The pipeline applies
selection, failure policy and the target error criterion separately. A result may also
contain corrections, iteration counts and per-stage attempt counts.

### Sinter interoperability

For `sinter.collect`, `as_sinter_decoder` and Sinter's file interface,
run `python -m pip install -e ".[sinter]"` in a development checkout.
For a built distribution, install the wheel with the `[sinter]` extra.
The `decoders` and `dev` extras include this dependency. MWPF and Tesseract
use upstream Sinter adapters. PyMatching, MLE-ILP and the native LDPC 3
and Relay-BP paths work without Sinter when their own libraries are present.

The registry accepts Sinter implementations of `compile_decoder_for_dem`.
`compile_decoder` handles the little-endian conversion. Use
`as_sinter_decoder(native_decoder)` to export a native plugin for
`sinter.collect`. Pass `circuit=` to include reference circuit structure.
Sinter's packed output contains predictions only. Run the LightStim pipeline
when you need `on_decode_failure`, live acceptance or gap rejection.

### Confidence and logical sectors

A sector solver minimizes the model cost twice for each detector row, once
with the chosen logical bit fixed to 0 and once with it fixed to 1. The
complementary gap measures how strongly the lower-cost sector wins. Its unit
is the natural logarithm of the odds. It compares individual minimum-cost
explanations and does not sum the probabilities in each logical class.

| Name | Cost model | Meaning of a reported gap |
|---|---|---|
| `pymatching` or `mwpm` | Independent graphlike components | Exact for the discretized matching graph, rounded to nine decimal places |
| `mwpf` | Correlated hyperedges | Exact or a certified lower bound within solver precision |
| `mle-ilp`, `mle` or `ilp` | Correlated hyperedges with one extra parity constraint | Exact minimum under the compiled model when both solves finish |

```python
import numpy as np
import stim

from lightstim.evaluation import ComplementaryGap, GapRejection
from lightstim.simulation.complementary_gap import compute_gap
from lightstim.simulation.decoder_backend import (
    DecoderContext, compile_decoder, get_decoder, list_sector_solvers,
)

dem = stim.DetectorErrorModel("error(0.2) D0 L0\nerror(0.1) D0")
context = DecoderContext(dem=dem)
rows = np.array([[0], [1]], dtype=np.uint8)
assert "mle-ilp" in list_sector_solvers()
metric = ComplementaryGap(observable=0, decoder="mle-ilp")

# Inspect both sectors and try multiple thresholds without solving again.
costs = metric.compile(context).solve_sectors(rows)
info = compute_gap(costs)
np.testing.assert_allclose(info.gap, np.log([36, 9 / 4]))
assert info.preferred_sector.tolist() == [0, 1]
assert GapRejection(2, gap=metric).keep(info).tolist() == [True, False]

# Alternatively request scores alongside an independent recovery.
decoder = compile_decoder(get_decoder("mwpm"), context, confidence=metric)
result = decoder.decode_batch(rows)
np.testing.assert_allclose(result.confidence.values, info.gap)
```

Omit `confidence` to skip the extra solves. A score in `DecodeResult`
never filters rows or changes recovery. Use
[soft postselection](evaluation.md#choosing-a-gap-solver) to decide which
shots to keep **before** recovery. Both interfaces accept the original,
unpacked detector order. Only the projected columns go to the sector solver.

`SectorResult.lower`, `upper`, `feasible` and `exact` have shape
`(shots, 2)`. A false feasibility flag means no verified interval is
available. For intervals `[L0, U0]` and `[L1, U1]`, the guaranteed
separation is `max(0, L1 - U0, L0 - U1)`. Overlapping or touching inexact
intervals do not identify a winner. A missing sector also invalidates the
gap. An exact tie is valid, has gap zero and favors sector 0. Always check
`valid` before interpreting `preferred_sector`.

With `mle-ilp`, both sectors share the per-shot `time_limit` including
LP, redundant checks and MILP fallback. The default of zero permits
unlimited time. If either optimum is unavailable, the gap is invalid even
at threshold zero. Unlimited solves reuse identical projected rows within
a batch. The sector solver complements projected priors above one half and
restores the original cost offset. A non-default `max_prior` caps residual
priors. The ordinary MLE decoder retains its original prior checks.

#### Registering a sector solver

Pass `sector_solver=YourSectorSolver` to `register_decoder`. Its factory
receives `(context, config)`. The projected context has only a DEM, with
visible detectors renumbered in the requested order and the target mapped
to `L0`. Hidden outcomes remain unknown. Logical-only errors survive.
Declare `decompose_errors = True` on the factory for graphlike components.
By default each fault remains a joint event. The solver implements
`solve_sectors(rows) -> SectorResult`. Use `SectorResult.from_costs`
for exact costs and `+inf` for unavailable sectors. Register the factory
at module scope for multiple workers. Aliases share its capabilities.
The [plugin notebook](../../tutorials/how-to-add-new-decoders.ipynb)
builds a two-fault solver and checks its costs against an analytic answer.

A different confidence metric can implement the `Confidence` protocol in
`lightstim.simulation.confidence`. Its `compile(context)` method returns
an object with `compute(detectors)` that produces one score (`values`) and
boolean `valid` and `exact` flags per shot. Live selection continues to
use the audited `GapRejection` interface.

### Available decoders

| `name` | Backend | Notes |
|---|---|---|
| `"pymatching"` | cpu | MWPM. Always available. Use `decompose_errors=True` internally. |
| `"bposd"` | cpu | BP+OSD via `ldpc.BpOsdDecoder`. Alias `bp_osd`. |
| `"bplsd"` | cpu | BP with localized statistics decoding via `ldpc.BpLsdDecoder`. Alias `bp_lsd`. |
| `"vibe"` | cpu | Ensemble decoding via `ldpc.Vibe`, with automatic sector selection. |
| `"mwpf"` | cpu | Minimum-Weight Parity Factor. Handles hyperedges natively, including PQRM and CrossLS. |
| `"mle-ilp"` | cpu | Exact most-likely-error reference using SciPy. Aliases `mle` and `ilp`. |
| `"nv-qldpc-decoder"` | gpu | GPU BP+OSD via `cudaq_qec`. Use large `batch_size` (≥50 000). |
| `"ldpc-bp"` | cpu | Plain BP via `ldpc.BpDecoder`. Aliases `bp` and `ldpc_bp`. |
| `"relay-bp"` | cpu | Relay-BP via `relay_bp`. Reports per-shot convergence. |
| `"tesseract"` | cpu | Beam-search MLE via `tesseract_decoder`. Lazy import — a mismatched prebuilt wheel only affects this decoder. |
| `"ionq-beam-search"` | cpu | The pinned IonQ extension needs a [separate LDPC 2 environment](../decoder/ionq_beam_search.md#install-the-upstream-extension). |
| `"chain"` | cpu | Multi-level escalation over other registered decoders (see below). |

### Migrating CPU decoders to LDPC 3

Use a fresh Python 3.11+ environment and `python -m pip install -e '.[decoders]'`
from the checkout. The extra now requests `ldpc>=3,<4` and `relay-bp>=0.3`.
The CPU adapters call native batch APIs directly. The old `stimbposd` and
`relay-bp[stim]` integrations can pull in LDPC 2 code. Keep the old environment
if you need to reproduce earlier experiments. CUDA-Q still handles GPU BP+OSD.

| Existing CPU option | LDPC 3 option and behavior |
|---|---|
| `max_iter` or `max_bp_iters` | `max_iterations`. A zero in either legacy option uses the matrix width. Native `max_iterations=0` skips BP. |
| `bp_method="min_sum"` or `"minimum_sum"` | `check_update="MinSum"` |
| `bp_method="product_sum"` or `"sum_product"` | `check_update="ProductSum"`, defaulting to `precision="f64"` |
| `schedule="serial"` or `"parallel"` | `SerialVerticalBitwise` or `SingleScanFlooding` |
| `ms_scaling_factor` | `min_sum_normalization`. A positive value sets a fixed factor. A legacy zero warns and selects `0.875`. |
| `omp_thread_count` | `num_threads`, default `1` per LightStim worker |

The former zero selected dynamic scaling in LDPC 2. **Fixed scaling changes
decoding behavior.** Retune against the same shots and record the dependency
version and parameters before comparing error rates. Use one spelling per
option. Plain BP and CPU BP+OSD retain double precision (`precision="f64"`).
Set `precision="f32"` to opt into single precision. Plain BP defaults
to 100 iterations and a serial schedule. CPU BP+OSD defaults to 1000
iterations and `llr_history="final"`. The precision, iteration limits and
min-sum normalization (`0.875`) carry over to windows and sector passing.

| CPU BP+OSD mode | Default schedule | OSD repair |
|---|---|---|
| Full matrix | `SingleScanFlooding` | `OSD_CS`, order 10 |
| Sliding window | `SingleScanFlooding` | `OSD_0` |
| Sector passing, with or without a window | `SerialHorizontalCheckwise` | Managed by LDPC |

LDPC 3 sector passing partitions the decoding problem internally. The
two logical hypotheses used for a complementary gap are a separate feature.
Call `list_sector_solvers()` for solvers that can compute those costs.

A `partition` selects `method="sector_passing"` for BP, BP+OSD and BP+LSD.
For sector passing, omit whole-matrix options such as `check_update`,
`osd_order` and `osd_method`. BP+LSD and Vibe use upstream algorithm defaults.

```python
from lightstim.simulation import DecoderConfig, SimulationPipeline

recovery = DecoderConfig.chain([
    DecoderConfig("ldpc-bp", params={"max_iterations": 10}),
    DecoderConfig("bplsd"),
])
pipeline = SimulationPipeline(decoder_config=recovery, num_workers=1)
```

The LDPC 3 and Relay-BP adapters keep each `^`-separated Stim fault correlated
by default. `context.correlated` caches this representation alongside the
original task DEM. Set `decomposed_hyperedges=True` for Relay-BP if you need
independent graph edges. When Vibe receives a circuit it can use the gates to
identify X and Z checks. With Sinter, use
`as_sinter_decoder(get_decoder("vibe"), circuit=circuit)` for that structure.
An explicit task DEM always supplies the noise. A DEM alone may lead to a
different automatic partition.

To try sliding-window decoding on a circuit with time coordinates, pass
`params={"window": 3, "commit": 1}`. For a segmented Sinter task the adapter
reads detector rounds from the third DEM coordinate. You can supply
`detector_rounds` explicitly when the circuit uses a different convention.
For Vibe windows on a DEM without a sector split, also set `method="full"`.

For matrix and sliding-window decoding, a fault with `p > 0.5` contributes
a fixed detector and logical flip plus a residual fault of probability `1 - p`.
Sector decoders handle these probabilities directly.

### Multi-level decoder chain (hierarchical decoding)

Escalate non-converged shots from a fast decoder to a slower/more accurate
one — e.g. plain BP → relay-BP → MLE — via the `"chain"` decoder. Stage
*k+1* only re-decodes the shots stage *k* flagged as failed.
Only the final stage can omit convergence information. A decoder that
returns `converged=None` in an intermediate stage raises an error. An
explicit all-true mask means every prediction was resolved. Convergence
says nothing about whether a logical prediction was correct.

```python
recovery = DecoderConfig.chain([
    DecoderConfig("ldpc-bp"),
    DecoderConfig("relay-bp", on_decode_failure="error"),
])
pipeline = SimulationPipeline(decoder_config=recovery)
```

`DecoderConfig.chain` uses the last stage's failure policy after all retries.
Passing the list directly as `decoder_config` still works. The explicit
`DecoderConfig("chain", params={"stages": stages}, on_decode_failure=...)`
form takes its policy from the outer config. In both cases, intermediate
failures trigger the next stage.

---

## `SimulationStats`

Returned by `pipeline.run(circuit)`.

```python
stats.shots                  # int — total shots attempted
stats.pre_decode_shots       # int — passed raw filters and optional gap rejection
stats.post_selected_shots    # int — scored after recovery and decoder policy
stats.errors                 # int — logical errors observed
stats.seconds                # float — wall-clock time

stats.logical_error_rate     # errors / post_selected_shots, or None
stats.post_selection_rate    # post_selected_shots / shots, or None

stats.ler_interval(z=1.96)   # Wilson score endpoints (low, high), or None
stats.ler_error_bar(z=1.96)  # half the interval width, or None

stats.decoder                # str — decoder name used
stats.json_metadata          # Dict — from ExperimentTask.json_metadata
```

With zero attempts the scored fraction is undefined. With zero scored shots
the conditional logical error rate and its interval are undefined. Python
returns `None` in each case. Batch tables can show missing values as `NaN`.
If 100 shots were scored and none failed, the observed rate is zero and
the Wilson interval is approximately `[0, 0.037]`.

Use the two endpoints when reporting results. The interval is generally
asymmetric about the observed rate. The default `z=1.96` gives a nominal
95% interval for a fixed sample of independent Bernoulli trials. Stopping
at `max_errors` or in response to interim results can change coverage.

In live `Evaluation`, `accepted` counts shots at the decision boundary.
If a decoder discards a later failure, that shot stays in `accepted` and
increments `unscored`. Report acceptance as `accepted / shots` and the
conditional error rate as `errors / scored`, where
`scored = accepted - unscored`. Diagnostic mode counts the final retained
shots as accepted. The pipeline's `post_selection_rate` always uses the
final scored count.

---

## `ExperimentTask`

Use this wrapper to pass metadata with a circuit in `run_batch`. The older
`lightstim.simulation.simulator.ExperimentTask` also works with the pipeline.
Existing CPU calls to the deprecated `QECSimulator` forward to the pipeline.

```python
from lightstim.simulation.decoder_backend import ExperimentTask

task = ExperimentTask(circuit, json_metadata={"d": 5, "p": 1e-3, "code": "rotated_sc"})
if __name__ == "__main__":
    table = pipeline.run_batch([task])
```

`pipeline.run_batch([task])` adds each metadata item as a column. Before
sampling, it raises `ValueError` if any metadata key matches a reserved
statistics column (`shots`, `pre_decode_shots`, `post_selected_shots`,
`post_selection_rate`, `errors`, `logical_error_rate`, `seconds` or
`decoder`). The result exporter also reserves `accepted`, `rejected` and
`acceptance` for counts and rates derived from the run. Give custom labels
distinct names such as `decoder_label`.

Use `output_dir` to save the batch table. The legacy `save_resume_filepath`
argument warns and starts a fresh run. The pipeline does not save or resume
checkpoints.

---

## Common usage patterns

### Threshold sweep

```python
import numpy as np
from lightstim.simulation import SimulationPipeline, DecoderConfig

pipeline = SimulationPipeline(
    decoder_config=DecoderConfig("pymatching"),
    max_errors=200,
    max_shots=500_000,
    print_progress=False,
)

results = []
for d in [3, 5, 7]:
    for p in np.logspace(-3, -1, 10):
        circuit = build_memory_circuit(d=d, p=p)  # your build function
        stats = pipeline.run(circuit)
        results.append({"d": d, "p": p, "ler": stats.logical_error_rate,
                        "wilson": stats.ler_interval()})
```

### Distillation with post-selection on output

The 7-to-1 protocols use different filters. LS checks corrected observables
after decoding. TG checks raw observables before decoding. Use the protocol
analysis helpers to exclude logical history from both the acceptance checks
and the output targets.

This LS example checks that the observable transformation is the identity
before passing the original circuit to the pipeline.

```python
import numpy as np
from lightstim.protocols import ls_distillation as ls
from lightstim.simulation import SimulationPipeline

circuit, _, system = ls.build_distillation_circuit(d=3, rounds=3)
T, targets, checks, _, _ = ls.analyze_observables(circuit, system)
assert np.array_equal(T, np.eye(circuit.num_observables))
noisy = ls.inject_noise(circuit, set(), p=0.002, p_injected=0, mode="full")
stats = SimulationPipeline(
    max_shots=512, max_errors=512, batch_size=512, num_workers=1,
    post_select_corrected_observable_indices=checks,
    target_observable_indices=targets,
).run(noisy)
print(stats.post_selected_shots, stats.logical_error_rate)
```

With a nonidentity transformation the indices refer to transformed rows.
In TG, pass the matrix and indices from `tg_distillation.analyze_observables`
to `tg_distillation.run_simulation`. That path uses one worker, transforms
both observations and predictions, and respects tagged detector filters.
A corrected filter on the target itself can discard every observed target
error. Keep the output and acceptance checks separate.

### GPU decoding

CUDA-Q receives unpacked batches directly through `compile(context)`.
The Sinter adapter handles bit packing for `compile_decoder_for_dem`.
Specify only one of `ms_scaling_factor` and `scale_factor`. LightStim
derives `error_rate_vec` after accounting for high-probability faults and
removing impossible ones. An explicit vector still overrides these residual
probabilities with a warning. Its entries can be misaligned if you supply
the original priors. For custom priors, compile the decoder with
`DecoderContext(dem=model)` so the matrix and probability vector agree.

```python
pipeline = SimulationPipeline(
    decoder_config=DecoderConfig("nv-qldpc-decoder", backend="gpu"),
    batch_size=100_000,   # Large batches amortize GPU launch overhead
    num_workers=1,        # GPU decoder uses one process
    max_errors=200,
)
# Use a Python environment with cudaq_qec and check nvidia-smi before launching.
```

---

## `NoiseConfig` quick reference

**Module:** `lightstim.noise.config`

```python
from lightstim.noise.config import NoiseConfig

noise = NoiseConfig(
    p_1q=1e-3,    # Depolarizing after single-qubit gates (H, S, ...)
    p_2q=1e-3,    # Depolarizing after two-qubit gates (CX, CZ, ...)
    p_meas=1e-3,  # Measurement bit-flip probability
    p_reset=1e-3, # State-preparation bit-flip probability
    p_idle=0,     # Idle placement depends on the selected noise model
    custom_params={},  # Arbitrary extra rates for custom NoiseInjector rules
)
```

Pass to `builder.build_noisy_circuit(noise, noise_model)` where `noise_model` is one of:
`'circuit_level'`, `'circuit_level_with_idling'`, `'phenomenological'`,
`'code_capacity'`, `'XZ_biased'`.

`circuit_level` preserves LightStim's historical convention: `p_idle` is
applied to active data qubits at each `TICK[SE_start]`. Use
`circuit_level_with_idling` when every `TICK`-delimited moment should apply
`p_idle` to the complement of that moment's operated qubits. Empty, reset-only,
and measurement-only moments count; a non-empty final moment without a trailing
`TICK` also counts. Moments whose physical operations are all tagged
`noiseless` do not. `TICK[noiseless]` suppresses an otherwise empty moment;
it does not hide untagged physical operations in a mixed moment.

The five error rates remain independently configurable. To use the common
paper convention with one physical error probability, explicitly
set `p_1q = p_2q = p_meas = p_reset = p_idle = p`. Gate and SPAM placement
otherwise remains the same as LightStim's existing `circuit_level` model.

Tick-aligned `REPEAT` blocks remain compressed. To preserve exact moment
semantics, other repeat layouts (including nested or iteration-spanning
moments) are expanded during injection; normalize very large repeat bodies
with explicit `TICK` boundaries to avoid a large expansion.

---

## MWPF Decoder Configuration

MWPF (Minimum-Weight Parity Factor, arXiv:2508.04969) handles hyperedges
natively. It is one option for circuits with fold-transversal gates,
transversal CNOT, TG distillation, CrossLS or color codes. For graphlike
surface-code memory, start with `pymatching`.

> **LDPC 3 compatibility** — Keep `bp=False` (the default) with MWPF 0.2.19.
> Its optional BP preprocessor (`bp=True`) imports `ldpc.ckt_noise` from
> LDPC 2 and fails during compilation with LDPC 3. Regular MWPF decoding
> works with LDPC 3 installed.

### Key parameter: `cluster_node_limit` (c)

Controls the maximum number of dual variables per cluster. The most important tuning knob.

| `c` | Behavior | When to use |
|-----|----------|-------------|
| `0` | Unlimited (full HyperBlossom) | Highest accuracy, slowest. Code-capacity benchmarks. |
| `50` | Good tradeoff | **Surface code circuit-level** (default) |
| `200` | More aggressive | **Color codes, BB/qLDPC codes** — complex hypergraph structures |

### Recommended per code family

| Code | `c` | BP pre-processing | Notes |
|------|-----|-------------------|-------|
| Rotated/Unrotated Surface Code | 50 | No | PyMatching faster for no-hyperedge circuits |
| Toric Code | 50 | No | Same as surface |
| Color Code (6-6-6) | **200** | No | Preserve correlated hyperedges |
| BB Code (qLDPC) | **200** | No | Use standard MWPF with LDPC 3 |

### Configuration examples

```python
from lightstim.simulation import DecoderConfig

# Surface code — use defaults (c=50, SolverSerialJointSingleHair)
config = DecoderConfig(name="mwpf")

# Color code or BB code — larger clusters
config = DecoderConfig(name="mwpf", params={"cluster_node_limit": 200})

# Fast mode (Hypergraph Union-Find — lowest accuracy, fastest)
config = DecoderConfig(name="mwpf", params={
    "decoder_type": "SolverSerialUnionFind",
    "cluster_node_limit": 0,
})
```

Use the undecomposed detector error model for MWPF recovery so the solver
sees joint faults. LightStim requests this by default. When supplying a DEM
directly, preserve the hyperedges in that model.

**Version requirement**: `mwpf >= 0.2.8`. Import via
`from mwpf import SinterMWPFDecoder`. Install `lightstim[decoders]` for the
complete CPU decoder set, or `lightstim[sinter]` and `mwpf[stim]` for MWPF.
