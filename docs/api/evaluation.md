# Evaluate a memory, an encoded T state and a staged protocol

Which measurements can you use to accept a block **before** final readout?
How much does rejecting uncertain shots cost? Start with the
[rotated surface code memory](../../examples/evaluation/memory.py). Then try
the optional [color code injection](../../examples/evaluation/true_t.py) to
see how all detectors can stay quiet while the delivered state is orthogonal
to its target.

For conditional pass rates, serial retries and changes to the allocated
patch, see [Account for stages and occupied qubits](#3-account-for-stages-and-occupied-qubits).

## Run from a clean environment

Save the first two examples as `memory.py` and `true_t.py` in an empty
directory. Use the files from the same release as the installed library.
You can also copy them from `examples/evaluation/` in the source distribution.
The scripts run independently, outside any checkout. Notebook links
refer to the [release checkout](https://github.com/QuTone/LightStim/tree/v1.0.0).

The commands below use Python 3.12 on Linux. The memory example also works
on Python 3.11. For a local build, replace the first package requirement
with the path to the matching wheel.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'lightstim==1.0.0'
python -m pip check
python -I memory.py
```

Both scripts check their results and print JSON. Save the output along with
`python -m pip freeze`, your Python version and your platform. The tables
below use Linux x86-64, Python 3.12, Stim 1.16.0 and PyMatching 2.4.0.
Random counts can change with the simulator version, hardware or batch size.

## Choose the task settings

For a measured logical observable, start with `from lightstim import Evaluation`.
Pass a [Stim circuit or file](#bring-an-annotated-stim-circuit) or the
circuit built by [MemoryExperiment](#1-decide-before-readout-recover-after-readout).
For the three physical T protocols, use the experimental
[`evaluate_magic_state`](#measure-logical-target-errors-in-the-three-t-examples)
to estimate logical state infidelity on a fixed input with ideal terminal
recovery. Both paths expose `result.metrics`. Read `logical_error_rate` for
measured observables and `logical_infidelity` for a retained magic state.

| What you want | Where to set it | What to read |
| --- | --- | --- |
| Evaluate a fixed number of attempts | `task = Evaluation(circuit)`, then `result = task.run(shots=256)` | `result.metrics`, `result.verification`, or `result.report()` for a nested summary |
| Decide before readout | Set `evaluation_mode="live"` on the task with a known boundary | `result.verification.causality.status` includes stages and gap inputs |
| Reject on detector events | Set `postselect_detectors` or ordered `stages` on the task | `result.stages` gives counts for explicit stages |
| Reject uncertain survivors | Pass `soft_postselection=rule` to `run` | The [gap rule](#restrict-the-inputs-to-acceptance) owns its own solver and visible detector set |
| Change recovery | Set `decoder` to a name, `DecoderConfig` or `None` for raw flips | `result.decoder` records the effective recovery |
| Add noise once | Pass a configured `noise_injector` with a clean source | `task.circuit` returns a copy of the resulting circuit |
| Run simulation alone, use parallel workers or set stopping criteria | [SimulationPipeline](simulation.md#simulationpipeline) | `SimulationStats` or a batch table |

The default mode is diagnostic. A call to `run` or `verify` can supply a
mode when the task leaves it unspecified. Conflicting explicit modes
raise an error. A call to `run` or `verify_fault_tolerance` can override
the task's decoder once. Omitting it inherits the task setting. Both
entry points default to PyMatching. Explicit
`decoder=None` on an evaluation counts raw flips, while
`SimulationPipeline(decoder_config=None)` selects PyMatching.

### What verification covers

`run` calls `verify` automatically. Both check ideal annotation determinism
and the requested selection inputs. A deterministic reference can have
either sign. Compare `observable_references` with your prediction.
Additional checks run only when requested.

Use `result.verification.causality.status` in Python. The corresponding
field in `result.report()["details"]["verification"]` and the CLI verification
output is `causality_status`. It accounts for individual deadlines and gap
inputs even when the final hard selection has every record it needs.

If you supplied `logical_intent`, the summary retains the declaration as
`declared_logical_intent` and labels the state check `logical_intent_status="not_checked"`.
The delivery deadline still constrains live selection. Check the state with
`verify_logical_intent(delivery, intent)` and keep that result separately.

| Question | Call | Scope |
| --- | --- | --- |
| Which records does a decision need? | `task.verify_causality(soft_postselection=rule)` | Checks deadlines without sampling. Omit the argument for hard selection alone. `unknown` means availability was unspecified. |
| Do the annotations span all predictable parities? | `task.verify_completeness()` | Fixed ideal input and schedule |
| Do DET and OBS have the right roles? | `task.verify_classification(experiment)` | Requires a trusted rebuild from a `MemoryExperiment` or a `QECExperiment` subclass. `task.compare_spaces(other)` compares two aligned annotation sets without a trusted reference. |
| Does the retained output match a declared state? | [`verify_logical_intent(context, intent)`](#verify-the-delivered-state) | Sampled accepted trajectories and a supplied encoding. A missing intent gives `skipped`. Check `detail` for an inconclusive test. |
| What is the first silent raw flip? | `task.fault_distance(max_order=k)` | All detectors quiet, independent of selection and recovery |
| What is the first accepted failure under this policy? | [`task.verify_fault_tolerance(max_order=k)`](#distinguish-a-decoding-failure-from-a-silent-logical-flip) | Bounded physical fault search with the selected recovery |

`Evaluation.from_stim(source, **settings)` remains equivalent to
`Evaluation(source, **settings)`. The older `audit_acceptance()` checks
direct filters at the last decision only. For a compiled
`FaultEnumerator`, the standalone `lightstim.evaluation.verify_fault_tolerance`
accepts that enumerator directly.

## Bring an annotated Stim circuit

For an annotated file with at least one measured logical observable,
run the following in the directory containing your file.

```python
from lightstim import Evaluation

task = Evaluation("memory.stim")
result = task.run(shots=256)
print(result.verification.observable_references)
print(result.metrics)
```

Pass a `stim.Circuit` or a file path to `Evaluation`. For text, construct
`stim.Circuit(text)` first. Use `inspect()` to see absolute, zero-based record
indices. For each of `postselect_detectors` and `postselect_observables`,
omitting the argument, passing `None` or passing `"tagged"` reads the
corresponding `DETECTOR[post-select]` or `OBSERVABLE_INCLUDE[post-select]`
tags. The default detector selection includes all named groups such as
`DETECTOR[post-select:prep]`. Use `postselect_detectors="prep"` or
`--postselect-detectors prep` to select just that group in one decision.
Without matching tags the default selection is empty. An explicit list
replaces that kind of selection and `[]` clears it. In the CLI, the
string `none` means `[]`. For a file without a marker, supply
`available_measurements` when you know the number of records available at
decision time. The CLI accepts `--available-measurements N` or
`--available-records 15,23` (use `none` for an empty set).
Run `python -m lightstim.evaluation --help` for file-based
verification, space comparison, sampling and resource estimates.

## 1. Decide before readout, recover after readout

The memory stores logical `+Z` for three rounds of syndrome extraction.
LightStim builds the circuit, including detectors and the logical observable.
The marker `TICK[live-boundary]` immediately precedes data readout.

```python
from lightstim import Evaluation
from lightstim.protocols import MemoryExperiment
from lightstim.qec_code.surface_code.rotated import (
    RotatedSurfaceCode, RotatedSurfaceCodeExtractionBlock,
)

experiment = MemoryExperiment(
    qec_patch=RotatedSurfaceCode(distance=3),
    extraction_block_class=RotatedSurfaceCodeExtractionBlock,
    basis="Z", rounds=3, live_boundary=True,
)
circuit = experiment.build()
clean = Evaluation(circuit, evaluation_mode="live")
print(clean.verify().observable_references)
print(clean.verify_completeness().covered_rank)
print(clean.verify_classification(experiment).status)
```

Expect `{0: False}`, `25` and `correct_and_complete`. To inspect the operations
and detector slices together, display `circuit.diagram("detslice-with-ops-svg")`
in a notebook.

### Check the ideal predictions

- **Signs.** Logical Z is the parity of the first three data readouts,
  records 24, 25 and 26. Preparing logical `+Z` predicts even parity.
  The script checks the reference signs of all annotations as well as
  zero failures in 256 noiseless attempts. A sampler reports flips relative
  to its reference, so zero flips alone cannot establish the intended sign.
- **Coverage.** Four Z checks are fixed after initialization. Each of the next
  two rounds adds eight comparisons. Four final Z comparisons give 24 detector
  directions. Logical Z adds one independent direction. The script compares
  this prediction with the joint rank and Stim's count of determined
  measurements. Completeness concerns fixed-input noiseless parity relations.
- **Roles.** Classification compares detector and observable spaces against a
  fresh build of the supplied experiment. A shared tracker error could affect
  both builds. Check the sign and logical support independently, as above.

### Restrict the inputs to acceptance

The script injects idle depolarization and measurement flips at 1% each,
with all other noise rates zero. It uses the same noisy circuit for two runs.
The first accepts every attempt. The second requires D19 to be quiet and a
complementary gap of at least 2 in natural log units.

The first 24 measurement bits are available at the marker. Detector D19
depends on records 15 and 23. D20 also needs data readout, starting at record
24. The default gap uses every detector, so the script first checks that
live verification rejects this choice. It then supplies only D0 through D19.

```python
from lightstim.evaluation import ComplementaryGap, GapRejection
from lightstim.noise import NoiseConfig, NoiseInjector

noise = NoiseInjector.from_circuit_level_with_idling(
    NoiseConfig(p_idle=0.01, p_meas=0.01), list(range(circuit.num_qubits))
)
baseline = Evaluation(circuit, evaluation_mode="live", noise_injector=noise)
selected = Evaluation(baseline.circuit, evaluation_mode="live", postselect_detectors=[19])
gap = ComplementaryGap(observable=0, detector_indices=selected.available_detector_indices)
rule = GapRejection(2, gap=gap)
result = selected.run(shots=10_000, seed=817, soft_postselection=rule)
print(result.metrics)
print(selected.estimate_resources(result=result, until="live-boundary", active_qubits=17).per_output)
```

Call `selected.run(shots=10_000, seed=817)` for the D19 veto alone.
Compare with `baseline.run(shots=10_000, seed=817)` to keep every attempt.
For a different final decoder, set `decoder="mle-ilp"` on the task or
override it on one call. No circuit rebuild is needed.

PyMatching compares the costs of two logical hypotheses in a graph model.
A larger gap means the model favors one hypothesis more strongly. The gap
uses the visible detector outcomes and retains readout noise in its model.
It does not consume the observed logical bit. Final recovery can use **all**
24 detectors to predict logical flips on retained shots. The script replays the same Stim
batch and checks the selection mask and error counts with a separate
PyMatching decode.

### Choosing a gap solver

The [composition notebook](../../tutorials/how-to-combine-decoders.ipynb)
uses the same D19 veto. It changes the gap solver while holding recovery
fixed, then keeps the gap rule and switches to a BP → BP+LSD chain.

The confidence model and final recovery can use different decoders. For a
small reference experiment, compute exact minimum-error sector costs with
SciPy and run matching only on the selected shots.

```python
from lightstim.evaluation import ComplementaryGap, GapRejection
from lightstim.simulation import DecoderConfig

gap = ComplementaryGap(
    decoder=DecoderConfig("mle-ilp", params={"time_limit": 1.0}),
    detector_indices=selected.available_detector_indices,
)
result = selected.run(
    shots=32, seed=817,
    soft_postselection=GapRejection(2, gap=gap, require_exact=True),
)
```

The MLE time budget covers both sectors of each shot. If either solve
times out without a certified optimum, selection rejects the shot.
With MWPF, `require_exact=False` also accepts certified lower bounds
meeting the inclusive threshold. A verified tie passes a threshold of
zero. Inconclusive rows always fail. See
[confidence and logical sectors](simulation.md#confidence-and-logical-sectors)
for raw cost intervals and offline threshold scans.

### Read the trade-off

| Policy | Accepted / attempted | Errors / scored | Conditional logical error rate | Qubit-ticks per acceptance |
| --- | ---: | ---: | ---: | ---: |
| Accept all | 10,000 / 10,000 | 786 / 10,000 | 7.86% | 408 |
| D19 and gap | 6,742 / 10,000 | 243 / 6,742 | 3.60% | 605.16 |

The second policy discarded about one attempt in three. Its lower conditional
error rate came with a higher expected cost per accepted block. The cost
assumes 17 allocated qubits for 24 ticks per attempt and independent retries.
`estimate_resources(until="live-boundary", ...)` divides 408 qubit-ticks by
the estimated acceptance probability. This excludes the diagnostic readout
and any extra time for classical processing.

In live mode, acceptance is `accepted / shots`. A decoder configured to discard
failures can leave some accepted shots unscored. The conditional error rate
is `errors / scored`, where `scored = accepted - unscored`. With zero scored
shots the rate is `None`. The default `diagnostic` mode reports final retention
and can warn about late inputs. Use `live` for an acceptance claim at a known
boundary. This audit checks record availability only. Hardware latency needs
a separate timing model.

### Audit the acceptance decision

Use `verify_causality()` to trace the selected detector and raw observable
parities to their measurement records after XOR cancellation. For a built-in
gap rule, pass `soft_postselection=rule` to include its detector inputs.
The gap's logical label is a model hypothesis. The final decoder may still
use every detector after the decision.

```python
from lightstim.evaluation import LogicalIntent

early = Evaluation(circuit, postselect_detectors=[19],
                   logical_intent=LogicalIntent("+Z", delivery_tick=15))
audit = early.verify_causality()
assert audit.status == "violation"
assert (audit.delivery_measurements, audit.live_boundary) == (16, 24)
assert audit.direct_postselection.violations[0].measurement == 23
```

Here D19 uses records 15 and 23. Record 23 arrives before final readout,
but after the earlier delivery. A delivery tick caps the usable prefix,
even when the live marker is later. Without a marker or other constraint,
all records before the specified delivery tick are assumed available.
The report gives the effective prefix length in `available_measurements`.
For results that arrive out of order, pass `available_records=[15, 23]`
instead of a count to specify the exact visible set. All IDs must precede
any declared deadline. An empty list means no visible records. When no
availability information is supplied, the status is `unknown`.

The audit reports what the decision reads. Set `evaluation_mode` on the
`Evaluation` task to specify the acceptance requirement once. The same
requirement applies to `verify()`, `run()` and `verify_fault_tolerance()`.
A rule that passes the audit can still be used in an offline analysis.

| `verify_causality().status` | `evaluation_mode="diagnostic"` (default) | `evaluation_mode="live"` |
| --- | --- | --- |
| `ok` | Continue | Continue |
| `violation` | Warn and keep the requested selection | Raise before sampling |
| `unknown` | Continue with availability unresolved | Require an explicit boundary or visible set |

Even with no selection, an explicit live claim requires known availability.
For compatibility, `verify()` and `run()` still accept a per-call mode when
the task leaves it unspecified. This choice applies to that call only.
A conflicting mode on a task with an explicit setting raises `ValueError`.
The mode also determines how to count decoder discards, as described above.
To replay an early delivery, retain the original marker and delivery tick.
The effective prefix can be shorter than the marker.

For example, the following two rules use the same memory. D19 is available
at the marker. D20 also needs the final data readout. A gap can therefore
require late records even when the hard selection uses only D19.

```python
from lightstim.evaluation import ComplementaryGap, GapRejection

decision = Evaluation(circuit, postselect_detectors=[19])
full = decision.verify_causality(soft_postselection=GapRejection(2))
assert full.direct_postselection.status == "ok"
assert full.gap_inputs.violations[0].index == 20
visible = ComplementaryGap(detector_indices=decision.available_detector_indices)
assert decision.verify_causality(soft_postselection=GapRejection(2, gap=visible)).status == "ok"
```

### Choose the evaluation target

Set `target_observables` to the logical IDs to protect. The default includes
all declared observables. With `observable_failure_mode="any"`, a flip on
any target is a failure. With `"parity"`, only an odd number of target flips
is a failure. A raw observable filter instead determines which shots to keep.
For a state target, the standalone fault enumerator can use a custom
[`loss` function](simulation.md#evaluate-physical-branches).

### Distinguish a decoding failure from a silent logical flip

Consider the same memory with independent measurement faults only. Each
of 33 locations costs one fault. The following search includes the ideal
case and all 6,017 configurations of orders one through three.

```python
from lightstim.noise import NoiseConfig

memory = MemoryExperiment(
    qec_patch=RotatedSurfaceCode(distance=3),
    extraction_block_class=RotatedSurfaceCodeExtractionBlock,
    basis="Z", rounds=3, live_boundary=True,
    noise_model="circuit_level", noise_params=NoiseConfig(p_meas=0.01),
).build()
task = Evaluation(
    memory, postselect_detectors=range(20), evaluation_mode="live",
    decoder="pymatching", required_fault_distance=3,
)
policy = task.verify_fault_tolerance(max_order=3)
bound = task.fault_distance(max_order=2)
silent = task.fault_distance(max_order=3)
assert bound.minimum_order is None and bound.lower_bound == 3
assert bound.distance_verdict == silent.distance_verdict == "met"
assert policy.minimum_order == 2 and silent.minimum_order == 3
print(policy.first_failure.faults, silent.first_failure.faults)
print(policy.enumeration.acceptance_bounds, policy.enumeration.full_loss_bounds)
```

| Order | Configurations | Accepted live | Accepted and decoded incorrectly | All detectors quiet | Quiet with raw L0 flip |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 1 | 0 | 1 | 0 |
| 1 | 33 | 9 | 0 | 0 | 0 |
| 2 | 528 | 36 | 18 | 2 | 0 |
| 3 | 5456 | 88 | 56 | 12 | 8 |

The **first accepted failure order** is the smallest number of distinct
faulty locations with positive acceptance and harmful conditional loss
under the chosen selection and recovery. Here D0 through D19 decide
acceptance. PyMatching uses all 24 detectors for final recovery. Flipping
readouts 24 and 27 produces the same D22 syndrome as flipping readout 30
alone, with the opposite logical parity. The decoder favors the single fault.

Set `decoder` on the task to share one recovery between
`verify_fault_tolerance()` and `run()`. The default is PyMatching. An
explicit decoder on either method overrides the task for that call.
Pass `decoder=None` to count raw flips. The report records the effective
decoder. The separate distance search always uses raw flips.

`verify_fault_tolerance()` checks the task's acceptance requirement
before enumeration. This can reject a late decision, but it never changes
the fault locations, weights or decoder inputs. The same valid hard rule
with the same recovery yields the same first failure order in either mode.

The **fault distance** here is the minimum number of faulty locations
that leave **all declared detectors** quiet and flip the protected raw
observable predicate relative to the ideal reference. The search ignores
postselection tags and decoder settings and takes no evaluation mode.
The triple (24, 27, 30) is one
witness. Both checks honor the target IDs and the `any` or `parity` predicate.
Adding gate noise changes the fault model and requires a new search.
Neither result establishes correctability of an arbitrary encoded output.

Both searches accept `backend="auto"` (default), `"clifford"` or `"born"`.
An `Evaluation` task reads a Stim circuit or file, so automatic selection
uses Clifford signatures. For a small supported circuit, pass
`backend="born"` to cross-check the same target using measurement branches.
Inspect `report.enumeration.backend` when enumeration succeeds.
The backend selects the propagation method. The decoder independently
selects recovery for the accepted-loss check. For physical T gates use
[extended text with FaultEnumerator](simulation.md#evaluate-physical-branches).

| Search | Found a witness | Ruled out failures through the checked order |
| --- | --- | --- |
| `verify_fault_tolerance()` | `counterexample` | `passed_through_order` |
| `fault_distance()` | `exact` | `lower_bound` |

With a witness, `minimum_order` is the exact first failure order. Without
one, a completed search gives a lower bound of `checked_through + 1` and
leaves `minimum_order` unset. An `inconclusive` search gives a reason in
`detail` and no bound.
Examples include a missing loss or fault model, no accepted ideal branch,
an exhausted enumeration budget, a decoder discard policy or gap rejection.
For verification, use deterministic recovery. A positive wall-clock
`time_limit` on the built-in MLE decoder, including a chain stage,
makes the policy check inconclusive. Use the default `time_limit=0`
to remove that deadline. For other solvers, ensure the same syndrome
always gives the same prediction and convergence flag.
The distance check also rejects a target in the detector span, such
as two identical observables combined by XOR. Constant `MPAD` records
can change a reference sign but cannot make a flip independent of the
detectors. Noisy padding is unsupported. This check uses at most
32,768 measurement columns. Use classification to check logical roles.
Invalid inputs and unsupported physical instructions can raise errors.

The live conditional loss over the enumerated orders is about 0.17304%.
Orders above three carry probability 0.00032453. Allowing any outcome on
those orders bounds the full conditional logical error rate between
0.17297% and 0.21427% (rounded outwards). See the
[simulation API](simulation.md#enumerate-physical-faults) for the
probability accounting, witness replay and a physical T example.

### Check a distance requirement before searching for the exact value

Set `required_fault_distance=D` to ask whether the silent flip distance
is at least D in the declared physical model. A witness below D gives
`distance_verdict="below_target"`. Excluding all orders below D gives
`"met"`, including when the finite model is exhausted. A shorter search
without enough evidence gives `"inconclusive"`. Without a requirement,
or for an accepted-loss check, the verdict is `None`.

The same nominal distance-three patch can give different answers after
changing the CNOT schedule. Try a three-round X memory with gate, reset
and measurement noise.

```python
for schedule in ("parallel", "perpendicular"):
    memory_x = MemoryExperiment(
        qec_patch=RotatedSurfaceCode(distance=3), rounds=3, basis="X",
        extraction_block_class=RotatedSurfaceCodeExtractionBlock,
        se_block_kwargs={"scheduling": schedule}, noise_model="circuit_level",
        noise_params=NoiseConfig(p_1q=.001, p_2q=.001, p_reset=.001, p_meas=.001),
    ).build()
    report = Evaluation(memory_x, required_fault_distance=3).fault_distance(max_order=2)
    print(schedule, report.status, report.lower_bound, report.distance_verdict)
```

| Schedule | Search evidence | Verdict for D = 3 |
| --- | --- | --- |
| `parallel` | `exact`, two faults flip L0 silently | `below_target` |
| `perpendicular` | `lower_bound`, no silent flip through order two | `met` |

The second search alone leaves the exact distance open. The
[replay test](../../tests/test_evaluation_fault_memory.py) also flips a
row of three final X readouts and checks the resulting silent L0 flip,
establishing the matching upper bound for this example. Choose the
requirement for the protected logical task. A circuit alone can lack
patch metadata, and the smallest patch can be an auxiliary block.

### Choose between fault enumeration and Monte Carlo

Use enumeration to rule out failures through a specified order or recover
a physical counterexample. For a rate estimate, compare the cost of covering
the important fault orders with the cost of observing enough failures.

**Count alternatives before enumerating.** In a deterministic Clifford
circuit the enumerator compiles each one-fault DET and OBS flip pattern
once. Multiple independent faults combine by XOR. A decoder's response
to that combined syndrome still needs to be evaluated. Two different
fault sets can have the same syndrome and opposite logical flips.

For the same number of qubits and rounds, adding gate and reset faults
changes the search size dramatically. Count the configurations through
order three without generating the triples. Each site contributes either
no fault or one of its alternatives. Updating the counts in descending
order prevents taking two alternatives from the same site.

```python
from lightstim.analysis.faults import FaultEnumerator

def counts_by_order(locations, k):
    counts = [1] + [0] * k
    for site in locations:
        for order in range(k, 0, -1):
            counts[order] += counts[order - 1] * len(site.alternatives)
    return counts

noisy = MemoryExperiment(
    qec_patch=RotatedSurfaceCode(distance=3), rounds=3, basis="Z",
    extraction_block_class=RotatedSurfaceCodeExtractionBlock,
    live_boundary=True, noise_model="circuit_level",
    noise_params=NoiseConfig(p_1q=.001, p_2q=.001, p_meas=.001, p_reset=.001, p_idle=0),
).build()
quiet = FaultEnumerator(
    noisy, post_select_detector_indices=range(noisy.num_detectors),
    post_select_observable_indices=[], decoder_config=None,
)
counts = counts_by_order(quiet.locations, 3)
assert counts[:3] == [1, 1218, 733521]
assert sum(counts) == 291_933_812
pairs = quiet.enumerate(max_order=2).per_order[2]
assert pairs.accepted_configurations == 11_961
```

| Rotated Z memory | Qubits | Noise locations | Through order 2 | Through order 3 |
| --- | ---: | ---: | ---: | ---: |
| d = 3, three rounds, measurement only | 17 | 33 | 562 | 6,018 |
| d = 3, three rounds, circuit noise above | 17 | 162 | 734,740 | 291,933,812 |
| d = 5, five rounds, same circuit noise | 49 | 810 | 22,072,216 | 48,731,988,976 |

The totals include order zero and count combinations before filtering.
The default `max_configurations` is 5,000,000. At order two the Clifford
backend groups alternatives by their selected detector flips. Only two
distinct sites with matching patterns pass the detector veto. In the d = 3
example just 11,961 of 733,521 pairs need further evaluation. Removing
the detector veto sends every pair through. Orders three and above use
general combination enumeration. Reuse a `FaultEnumerator` to reuse
compiled signatures. Each high-level check constructs a new enumerator.

**Check the precision.** If `full_loss_bounds` is narrow enough for the
question, stop. If the interval is wide, try another order only after
checking its cost. A zero truncated loss can hide failures at higher
orders. In the measurement-only example, 18 accepted pairs fail with
PyMatching and the ideal circuit always passes. With independent equal
readout rates p and the same low-noise recovery decisions, the conditional
logical error rate starts at 18p². At p = 0.0001 the three-order interval
is approximately [1.799300, 1.799341] × 10⁻⁷.

**Time a sampling pilot.** Include the actual decoder and postselection.
For independent attempts, let a be the fraction contributing to the
logical error rate and r the anticipated conditional error rate. About
`(1 - r) / (a * r * e**2)` attempts give relative standard error e.
For 10% relative standard error plan for about 100 observed failures.
At r = 10⁻⁸ and a = 1 this means about 10 billion attempts, or 2.8 hours
at a million attempts per second. At a = 0.1 the time grows tenfold at
the same throughput. These are planning estimates. Sampling alone cannot
certify that no low-order failure exists.

## 2. Check the delivered state after a physical T gate

Use the same environment with the optional Clifft package. The extra
installs Clifft 0.15.0 on supported Python 3.12+ environments.

```bash
python -m pip install 'lightstim[clifft]==1.0.0'
python -m pip check
python -I true_t.py
```

With a local wheel, install `clifft==0.15.0` alongside it. If LightStim runs
on Python 3.11, install Clifft and NumPy in a separate Python 3.12 environment
and set `CLIFFT_PYTHON` to that environment's Python executable. Upgrade any
older worker there. The JSON reports the version loaded by the Clifft worker.

### Verify the delivered state

Call `lightstim.evaluation.verify_logical_intent(context, intent)` to check
the ideal state on sampled accepted trajectories. Provide a
`DeliveryContext` with the prefix, data qubits, code checks, ordered logical
X/Z pairs and acceptance conditions. `DeliveryContext.from_stim` cuts
before an existing zero-based TICK or unique TICK tag. A
`FramedPauli` supplies a signed physical representative and the absolute
zero-based record indices whose XOR flips its sign. Use `()` after executed
feedback and `None` for an unknown correction. Each `postselect` entry
requires the parity of its indices to match the supplied bit. Use `()` to
accept all shots. The verifier relies on the supplied encoding and rules.

For example, the Steane protocol names its output `("data", 0)`.
Use `LogicalIntent("T", outputs=[("data", 0)])` to address that output.
An already truncated physical program ends at delivery. For a full Stim
schedule, specify `delivery_tick` in `DeliveryContext.from_stim` and
match it if you also specify a tick on the intent. A tick on an
`Evaluation` task constrains acceptance only.

This checks the declared state on the accepted ideal trajectories actually
sampled. Other branches and the action on an arbitrary input remain open.
No accepted sample, missing frame information or a known physical rotation
placeholder can give an `inconclusive` report. Run `Evaluation.verify()`
separately to validate detector and observable determinism. The delivery
check treats M/MX/MY as retiring a data qubit until reset. A Pauli product
measurement (even a single-factor MPP) can be a nondestructive projection.
Declare only outputs that survive in the intended physical schedule.

### Verify a physical T delivery

These three experimental protocols prepare a retained output. Start with
`build_delivery()` for the physical program and its signed logical axes.
Use the [injection example](#follow-the-records-through-the-rotation) below
when you want to compute the expectations and frame corrections yourself.

Install `lightstim[clifft]` on Python 3.12+ or set `CLIFFT_PYTHON` to a
separate Python with Clifft 0.15.0. A string passed as the prefix of
`DeliveryContext` holds literal, noiseless Clifft instructions up to
delivery. The verifier appends physical Pauli probes. It reads each
expectation and the corresponding measurement record from the same
trajectory, including any conditional gate already executed.

```python
from lightstim.evaluation import LogicalIntent, verify_logical_intent
from lightstim.protocols import (
    ColorCodeCultivationExperiment, PQRMTransversalTExperiment, SteaneTTeleportationExperiment,
)

for protocol, target in (
    (SteaneTTeleportationExperiment(), "T"),
    (PQRMTransversalTExperiment(), "T"),
    (ColorCodeCultivationExperiment(), "T_DAG"),
    (ColorCodeCultivationExperiment(gate="T"), "T"),
):
    delivery = protocol.build_delivery()
    result = verify_logical_intent(delivery, LogicalIntent(target), shots=32, seed=19)
    assert result.status == "consistent" and result.accepted == 32
```

The [Steane example](../../notebooks/LogicalOps/steane_t_teleportation.ipynb)
compares parity and [decoded feed-forward](simulation.md#compile-a-feedback-table). The
[PQRM example](../../notebooks/LogicalOps/pqrm_transversal_t.ipynb)
uses an ideal hypercube encoder and a single transversal phase layer,
without intermediate extraction rounds. Both use a fixed logical plus
input by default. The [cultivation example](../../notebooks/LogicalOps/color_code_cultivation.ipynb)
stops after the distance-three double-check, before escape. In the patch's
positive X and Z convention, the original schedule delivers T†|+⟩. Select
`gate="T"` to conjugate every physical T and T† gate and prepare T|+⟩.
The logical axes stay fixed. Neither variant needs a pending correction.

To inspect the tracked schedule use
`protocol.build_proxy().diagram("detslice-with-ops-svg")`. The diagram
uses tagged Clifford placeholders. Execute the physical program in
`delivery.prefix` with Clifft for the actual protocol. A retained output
can have zero terminal observables. Its state check is separate from
`Evaluation.run()`, which counts failures on measured target observables.
These noiseless trajectory checks apply to the declared inputs. They do
not establish a fault distance, logical error rate or a general channel
equivalence.

For direct PQRM readout, call `PQRMTransversalTExperiment().build_readout("X", p=0.001)`
and use a separate copy for `"Y"`. These Clifft programs apply independent
depolarization of probability `p` after each physical phase. All 15 data
qubits are then read out ideally. Each of the four check rows has weight
eight. Flip the total parity for any nonzero syndrome to correct one bit.
Negate the Y product for logical Y. Even with perfect gates a magic state
can give a negative measurement. The notebook estimates the corrected
means and uses a simulation-only expectation probe to count axis flips.

### Measure logical target errors in the three T examples

Pass an experiment instance directly to `evaluate_magic_state`. It builds
the physical circuit, adds the specified noise and runs Clifft. The
`target` selects the state to test independently of the gates used to prepare
it. Start with a short PQRM run that only adds noise to the phase layer.

```python
from lightstim.evaluation import MagicStateResult, evaluate_magic_state
from lightstim.noise import NoiseConfig
from lightstim.protocols import PQRMTransversalTExperiment

result: MagicStateResult = evaluate_magic_state(
    PQRMTransversalTExperiment(), target="T",
    noise=NoiseConfig(p_1q=0.01), shots=8192, seed=17,
)
m = result.metrics
assert m.accepted == m.shots
print(m.errors, m.accepted, m.logical_infidelity)
print(m.in_code_errors, m.in_code, m.in_code_infidelity)
```

Both lines estimate **logical state infidelity**. For a fixed pure target
$|\psi_L\rangle$ and recovered logical state $\rho_L$, the probability of
failing the target projection is $1-\langle\psi_L|\rho_L|\psi_L\rangle$.
The two lines condition on different sets of shots.

| Metric | Estimate | Shots included |
| --- | --- | --- |
| `m.logical_infidelity` | `m.errors / m.accepted` | Every live acceptance, after the specified ideal recovery |
| `m.in_code_infidelity` | `m.in_code_errors / m.in_code` | Live acceptances with silent terminal checks, for which recovery is the identity |

`m.acceptance_rate` is the live fraction `m.accepted / m.shots`. The
fully postselected fraction is `m.in_code / m.shots`. Neither infidelity
estimates an average gate infidelity over arbitrary inputs.

For example, disable feedback in noiseless Steane teleportation with
`SteaneTTeleportationExperiment(feedback="none")`. Half the shots prepare
$T|+\rangle$ and half prepare $T^\dagger|+\rangle$. The second state has
squared overlap $1/2$ with the first. With `target="T"`, the expected
infidelity is therefore $1/4$ even though half the shots miss the correction.

Use `result.details` and `result.provenance` to inspect the run, or
`result.report()` for a nested summary. The report records the requested
target separately from the protocol settings, noise rates, Clifft version
and digest of the full sampled program. The helper mixes the supplied run
seed before Clifft allocates consecutive batch seeds. Reuse the seed and
batch size to replay the same experiment with the same software versions.
The noisy diagnostic runs on its own, so `result.verification` is `None`.
Check the noiseless delivery separately with `verify_logical_intent`.

For compatibility, `MagicStateResult` still exposes its original fields
directly. Here `m.logical_error_rate` and `result.logical_error_rate`
both return the same projection failure fraction as `m.logical_infidelity`.

For a longer run, this example measures the original cultivation schedule. Compare its fully postselected
result with the [true-T benchmark](https://arxiv.org/html/2609.18922v1#S1.E4).
At this noise strength the fully postselected infidelity is about nine in ten million.
The small example below can easily observe zero errors.

```python
from lightstim.evaluation import evaluate_magic_state
from lightstim.noise import NoiseConfig
from lightstim.protocols import ColorCodeCultivationExperiment

p = 0.001
result = evaluate_magic_state(
    ColorCodeCultivationExperiment(), target="T_DAG",
    noise=NoiseConfig(p_1q=p, p_2q=p, p_reset=p, p_meas=p, p_idle=p),
    shots=5_000_000, seed=711201, batch_size=262144,
)
m = result.metrics
print(m.in_code_errors, m.in_code, m.in_code_infidelity, m.in_code_interval())
print(m.accepted, m.errors, m.logical_infidelity, m.infidelity_interval())
```

In cultivation and Steane, one- and two-qubit gates receive depolarizing
noise, including the physical phases. Reset and readout can flip. Only
cultivation supports idle noise here. For Steane use `NoiseConfig(p_meas=0.01)`
to isolate the seven measurements in the
[Clifft tutorial](https://github.com/unitaryfoundation/clifft/blob/v0.15.0/docs/guide/t-gate-teleportation.md#comparing-failure-rates-under-independent-readout-noise).
In that model a wrong decision fails the target projection with probability
one half. If `p_1q` is set, it affects both branches of the Steane correction
slot. Classical control is ideal. For PQRM only `p_1q` on the phase layer
is supported. These examples do not support custom channels.

1. **Live acceptance A.** Cultivation requires both groups of checks to
   pass. Steane uses its three checks for feedback. PQRM retains every
   output. In the latter two examples acceptance is one by construction.
2. **Ideal terminal checks C.** A separate diagnostic copy uses an ancilla
   to measure every output stabilizer. `in_code` counts A and C together.
   These later outcomes cannot affect A or the live feed-forward.
3. **Ideal final recovery.** Correct X and Z independently using the
   lightest data-qubit pattern consistent with each terminal syndrome.
   Break ties lexicographically in data order. This fixed recovery ignores
   earlier syndrome history.
4. **Binary measurement.** Undo the requested logical phase and measure
   logical X. A negative result counts as a failed target projection.
   `m.infidelity_interval()` and `m.in_code_interval()` give Wilson intervals
   using the respective denominators. An empty subset yields `None` for its
   estimate and interval. With a nonempty subset, even zero observed failures
   give a positive upper confidence bound.

The diagnostic consumes a copy of the live output. Its ideal gates and
measurements are excluded from protocol cost. For Steane, `reference=True`
remains a separate joint verification test.

### Follow the records through the rotation

With the default Y readout, running the Stim circuit from
`ColorRZZInjectionExperiment` evaluates a Clifford reference. To evaluate
a physical rotation, use the unmeasured output and explicitly replace the
stand-in as shown below. Selecting a sampler does not choose an angle.

1. `ColorRZZInjectionExperiment` builds a flagged distance-3 color code with
   two growth rounds, `injection="unitary"` and `readout="none"`. The Stim
   circuit contains a **Clifford S placeholder**. The script checks its
   detector rank and signs and saves all ten detector supports.
2. `to_clifft_text(proxy, math.pi / 4)` replaces the tagged gate with
   **physical `R_Z(0.25) 4`**, equivalent to T up to a global phase. Conversion
   drops annotations. The script uses `ClifftSampler` to sample the physical
   program and rebuilds the ten detector parities from 13 measurement columns.
   It accepts a trajectory if every parity is zero.
3. The state remains encoded, with zero terminal observables. The script uses
   `EXP_VAL` to get conditional Pauli expectations on each trajectory.
   `Evaluation.run()` needs a target observable to count logical flips.
   This example evaluates the state directly with `LogicalIntent.fidelity()`.

### Apply the frame before evaluating the target state

For each accepted trajectory, multiply each measured check expectation by
`(-1)^b`, using the corresponding frame bit below. Every corrected check
must equal +1. Record indices start at zero and ⊕ denotes XOR.

| Face qubits | X check frame bit | Z check frame bit |
| --- | --- | --- |
| 0, 1, 2, 4 | m7 | m10 ⊕ m11 |
| 1, 2, 3, 5 | m8 | m10 |
| 2, 4, 5, 6 | m9 | 0 |

In this schedule the chosen logical representatives need no additional
sign correction. They are `X1 X2 X6`, `Z2 Z3 Z4` and their product
`Y_L = i X_L Z_L = X1 Y2 Z3 Z4 X6`. For the ideal T state the expected
logical means in X, Y, Z order are `(1/√2, 1/√2, 0)`.

The target is T applied to logical `+`. Compute its squared overlap from
the means on the accepted ensemble as
`F_T = (1 + (⟨X_L⟩ + ⟨Y_L⟩) / √2) / 2`.
`LogicalIntent("T").required_paulis()` returns `("X", "Y")`. Missing a required
mean leaves fidelity undefined. Changing the target to `T_DAG` on the same
ideal records gives 0.5. The script separately tests changing the physical
rotation while keeping the target fixed.

### Compare two fault locations

| Physical program | Detectors triggered | Accepted / attempted | Conditional T fidelity |
| --- | --- | ---: | ---: |
| Ideal T | None | 256 / 256 | 1 |
| Inverse rotation | None | 256 / 256 | 0.5 |
| Z on qubit 4 immediately after T | None | 256 / 256 | 0 |
| Z on qubit 4 between rounds | D4, D6 | 0 / 256 | Undefined |
| Independent Z faults at 1% and 2% respectively | D4, D6 | 8,031 / 8,192 | 0.98954 |

The first Z flips the phase before encoding and produces the orthogonal
logical state. It passes all the checks. The second Z changes two X checks
between rounds and always causes rejection. With the two independent faults
and everything else ideal, the predicted acceptance is 0.98 and the
conditional fidelity is 0.99. The script allows sampling variation. JSON
`null` marks the empty accepted ensemble. Values within floating-point
roundoff of 0 or 1 can fall slightly outside that interval.

This example checks the sampled trajectories for a fixed schedule and two
specified fault locations. A different schedule needs its own record mapping,
frame and logical representatives. The example performs no proxy decoding
and establishes neither a general non-Clifford verification procedure nor a
fault-distance bound.

## 3. Account for stages and occupied qubits

Save [stages.py](../../examples/evaluation/stages.py) alongside the other
examples and run `python -I stages.py` with the core installation. It
prints JSON for a memory, two changes of patch size and a distillation
circuit.

### Name decisions and detector groups

Give each round a deadline and a detector group. Here the two names
match, so `DecisionStage("round-1")` checks the detectors tagged
`DETECTOR[post-select:round-1]` at `TICK[round-1]`. This memory uses
independent 1% readout flips.

```python
from lightstim import Evaluation
from lightstim.evaluation import DecisionStage
from lightstim.noise import NoiseConfig
from lightstim.protocols import MemoryExperiment
from lightstim.qec_code.surface_code.rotated import (
    RotatedSurfaceCode, RotatedSurfaceCodeExtractionBlock,
)

names = ("round-1", "round-2", "live-boundary")
staged = MemoryExperiment(
    qec_patch=RotatedSurfaceCode(distance=3),
    extraction_block_class=RotatedSurfaceCodeExtractionBlock,
    basis="Z", rounds=3, live_boundary=True,
    round_end_tags=names, postselect_groups=names,
    noise_model="circuit_level", noise_params=NoiseConfig(p_meas=0.01),
).build()
task = Evaluation(staged, evaluation_mode="live",
                  stages=[DecisionStage(name) for name in names])
index = task.inspect()
print(index.boundaries, index.detector_groups)
result = task.run(shots=100_000, seed=817, batch_size=100_000)
for row in result.stages:
    print(row.decision_tick, row.entered, row.passed, row.conditional_rate)
print(result.report()["metrics"])
```

`index.boundaries` lists named TICKs in execution order. Each `BoundaryInfo`
has a `tag`, zero-based `tick` and the number of measurements produced by
then (`available_measurements`). For example, `index.resolve_boundary("round-2")`
finds TICK index 15, which closes layer 16 (`end_tick`). The tag must
be unique after expanding REPEAT. A numeric index also works for
untagged or repeated separators. Use `index.detector_groups` to find
the detector IDs in each named group.

With a native builder, `mark_boundary("prep")` labels an existing trailing
TICK. `mark_live_boundary()` still names it `"live-boundary"`. Standard
`apply_syndrome_extraction` calls also accept `end_tag` and
`postselect_group`. Keep the existing separators when annotating a
Stim file. Adding an empty TICK can add an idle noise layer.

The builder reserves `end`, `delivery` and `live_boundary` for resource
selectors and `=` for the decision syntax. Avoid `all`, `tagged`, `none`
and integer lists as detector group names. For an imported circuit with
such names, pass the tick index from `index.resolve_boundary(tag).tick`
and the detector IDs from `index.detector_groups[name]` explicitly.

Use `DecisionStage("prepared", postselect_detectors="checks")` if the
two names differ. For an ungrouped selection supply explicit IDs to the
stage. Include every tagged detector, use each detector at most once
and list stages in increasing time order. Leave the task-level
`postselect_detectors` unset. Raw observable filters and optional gap
rejection apply at the last decision. Each row records `hard_passed`
before gap rejection and `passed` after it.
In live mode each decision must occur by the live marker and the declared
logical delivery tick, when present, even if all its records arrived earlier.

For an annotated file, repeat `--decision-stage` with `verify` or `run`
in circuit order. For this example use `--decision-stage round-1
--decision-stage round-2 --decision-stage live-boundary`. Use
`--decision-stage prepared=checks` for different names.

### When can a rejected attempt stop?

For this schedule the groups resolve to D0–D3, D4–D11 and D12–D19.
Live verification checks each group against the records available at
its decision. D19 would be late at `round-2`. D20–D23 use the final
readout and are available for recovery after delivery.

One run with Stim 1.16.0, PyMatching 2.4.0 and seed 817 produced these
counts. Exact sample counts can vary across machines and versions.

| Decision | Completed layers | Entered | Passed | Passed / entered | Passed / attempts |
| --- | ---: | ---: | ---: | ---: | ---: |
| round-1 | 8 | 100,000 | 96,161 | 96.16% | 96.16% |
| round-2 | 16 | 96,161 | 85,249 | 88.65% | 85.25% |
| live-boundary | 24 | 85,249 | 78,613 | 92.22% | 78.61% |

The last group alone passed on 85.22% of all attempts. Its conditional
pass rate was 92.22% among attempts still in the protocol. Earlier
checks share measurement records with later ones. Multiplying the
**conditional** rates gives the final acceptance without assuming
independent checks. A stage with no entrants has an undefined pass rate.

There were 134 logical errors among 78,613 deliveries with a final
prediction. This gives a conditional logical error rate of 0.1705%
with a nominal 95% Wilson interval of 0.1440% to 0.2018% for independent
attempts and fixed sample size. `result.report()` combines metrics,
`result.details` (stage counts and verification) and `result.provenance`
(input digest, sampler, decoder and run settings) from the existing run.
If some delivered outputs have no prediction, report the number missing
and divide by the number with a logical outcome.

The sampler completes every shot. Compare two resource models using
the same staged live result. The default `stop_on_rejection="end"`
charges the whole path to the cutoff on every attempt. `"immediate"`
assumes a controller can stop at any failed decision and start afresh.

```python
schedule = dict(until="live-boundary", active_qubits=17, result=result)
late = task.estimate_resources(**schedule)
early = task.estimate_resources(**schedule, stop_on_rejection="immediate")
print(early.per_output, late.per_output)
```

Count every stage that starts, even when it fails. With eight ticks per
stage the mean cost per delivery with immediate rejection is
`8 × (100000 + 96161 + 85249) / 78613 = 28.64` ticks. Waiting until
the last decision costs `24 × 100000 / 78613 = 30.53` ticks.
Both estimates exclude diagnostic readout, controller delay and reset
overhead between attempts. If work continues while a decision is
pending, charge it until the resources can actually be released.

For a stage i costing Cᵢ with conditional pass probability pᵢ, its
contribution per delivery is Cᵢ divided by the product of pᵢ and all
**later** pass probabilities. Equivalently, weight each stage cost by
its probability of being reached and divide the sum by total acceptance.
This applies to a single serial path with full restart. A buffered
factory or a retry that preserves intermediate states needs its own
accounting of consumed inputs, waiting and retries.

`until` defaults to the end of the circuit. It also accepts a unique
TICK tag, a zero-based TICK index or `"delivery"` to use a declared
logical delivery tick. The alias `"live_boundary"` requires a
`TICK[live-boundary]` marker. For manual estimates without a result,
supply `acceptance_rate` or `stage_acceptance` pairs of **cumulative
completed layers** and **conditional pass probabilities** through the
cutoff. With `python -m lightstim.evaluation resources` use `--until TAG`
or `--until-tick INDEX`, `--active-qubits` and optionally
`--acceptance-rate` or repeated `--stage-acceptance END=RATE`.

### How many qubits were occupied?

The rotated surface code examples grow from distance 3 to 5 and shrink
from 5 to 3. Each runs two extraction rounds at the source distance and
two at the target distance. Growth includes the projection in the first
target round. In these schedules 32 TICK separators and a final readout layer
cost 33 ticks. Assume the larger patch stays allocated through the
transition layer, with the output patch held through readout.

| Schedule | Occupied qubit-ticks | Peak reserved for the full run |
| --- | ---: | ---: |
| Grow | 17 × 16 + 49 × 17 = 1,105 | 49 × 33 = 1,617 |
| Shrink | 49 × 17 + 17 × 16 = 1,105 | 49 × 33 = 1,617 |

Supply `active_qubits` as the number of allocated qubits in each layer,
including idle data and reserved ancillas. A gate count misses idle
allocations. The largest qubit ID cannot determine a lifetime. Use the
peak throughout only if those qubits stay reserved for the full run.
The estimates use ticks and qubit-ticks. Physical durations require a
separate hardware model or compiler that accounts for movement, parallel
operations and feedback. Recheck the decision boundaries, allocations
and noise model if compilation changes the schedule.

### Which failures survive distillation?

The transversal 7-to-1 Y-state example uses seven independent injection
sites, each with Z fault probability p, no other noise and no recovery.
It checks the observable basis, selects raw L1–L3 and tests L0. All
detectors can stay quiet while one fault flips L0. The outer checks
reject all single and double faults, so the first **accepted** error
requires three. Enumerating all 128 configurations gives, with q = 1 − p,

- acceptance probability q⁷ + 7p³q⁴ + 7p⁴q³ + p⁷,
- probability of acceptance and error 7p³q⁴ + p⁷,
- conditional error probability equal to the second divided by the first.

At p = 0.01 the conditional error probability is about 7.21 × 10⁻⁶.
These results apply to the injection-only model and this diagnostic
selection. The lattice-surgery variant checks corrected observables.
Changing a test from raw to corrected can change which shots survive.
Before claiming live yield, audit when the records **and** any predictions
needed for that test are available.
