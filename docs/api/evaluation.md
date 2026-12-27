# Evaluate a memory and an encoded T state

Which measurements can you use to accept a block **before** final readout?
How much does rejecting uncertain shots cost? Start with the
[rotated surface code memory](../../examples/evaluation/memory.py). Then try
the optional [color code injection](../../examples/evaluation/true_t.py) to
see how all detectors can stay quiet while the delivered state is orthogonal
to its target.

## Run from a clean environment

Save the two linked Python files as `memory.py` and `true_t.py` in an empty
directory. Use the files from the same release as the installed library.
You can also copy them from `examples/evaluation/` in the source distribution.
The scripts run independently, outside any checkout.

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

## 1. Decide before readout, score after readout

The memory stores logical `+Z` for three rounds of syndrome extraction.
LightStim builds the circuit, including detectors and the logical observable.
The marker `TICK[live-boundary]` immediately precedes data readout.

```python
from lightstim import Evaluation
from lightstim.protocols.memory import MemoryExperiment
from lightstim.qec_code.surface_code.rotated import (
    RotatedSurfaceCode, RotatedSurfaceCodeExtractionBlock,
)

experiment = MemoryExperiment(
    qec_patch=RotatedSurfaceCode(distance=3),
    extraction_block_class=RotatedSurfaceCodeExtractionBlock,
    basis="Z", rounds=3, live_boundary=True,
)
circuit = experiment.build()
clean = Evaluation(circuit)
print(clean.verify(evaluation_mode="live").observable_references)
print(clean.verify_completeness().covered_rank)
print(clean.verify_classification(experiment).status)
```

Expect `{0: False}`, `25` and `correct_and_complete`. To inspect the operations
and detector slices together, display `circuit.diagram("detslice-with-ops-svg")`
in a notebook.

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

This checks the declared state on the accepted ideal trajectories actually
sampled. Other branches and the action on an arbitrary input remain open.
No accepted sample, missing frame information or a known physical rotation
placeholder can give an `inconclusive` report. Run `Evaluation.verify()`
separately to validate detector and observable determinism. The delivery
check treats M/MX/MY as retiring a data qubit until reset. A Pauli product
measurement (even a single-factor MPP) can be a nondestructive projection.
Declare only outputs that survive in the intended physical schedule.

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
selected = Evaluation(circuit, noise_injector=noise, postselect_detectors=[19])
gap = ComplementaryGap(observable=0, detector_indices=selected.available_detector_indices)
result = selected.run(
    shots=10_000, seed=817, batch_size=10_000, decoder="pymatching",
    evaluation_mode="live", soft_postselection=GapRejection(2, gap=gap),
)
print(result.metrics)
```

PyMatching compares the costs of two logical hypotheses in a graph model.
A larger gap means the model favors one hypothesis more strongly. The gap
uses the visible detector outcomes and retains readout noise in its model.
It does not consume the observed logical bit. Final recovery can use **all**
24 detectors to score the retained shots. The script replays the same Stim
batch and checks the selection mask and error counts with a separate
PyMatching decode.

### Read the trade-off

| Policy | Accepted / attempted | Errors / scored | Conditional logical error rate | Qubit-ticks per acceptance |
| --- | ---: | ---: | ---: | ---: |
| Accept all | 10,000 / 10,000 | 786 / 10,000 | 7.86% | 408 |
| D19 and gap | 6,742 / 10,000 | 243 / 6,742 | 3.60% | 605.16 |

The second policy discarded about one attempt in three. Its lower conditional
error rate came with a higher expected cost per accepted block. The cost
assumes 17 allocated qubits for 24 ticks per attempt and independent retries.
`estimate_resources(until="live_boundary", ...)` divides 408 qubit-ticks by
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

The audit reports what the decision reads. The caller chooses which claim
to enforce when calling `verify()` or `run()`. For example, a rule that
passes the audit can still be used in an offline analysis.

| `verify_causality().status` | `evaluation_mode="diagnostic"` (default) | `evaluation_mode="live"` |
| --- | --- | --- |
| `ok` | Continue | Continue |
| `violation` | Warn and keep the requested selection | Raise before sampling |
| `unknown` | Continue with availability unresolved | Require an explicit boundary or visible set |

Even with no selection, an explicit live claim requires known availability.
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

### Bring an annotated Stim circuit

Pass a `stim.Circuit` or a file path to `Evaluation`. For text, construct
`stim.Circuit(text)` first. Use `inspect()` to see absolute, zero-based record
indices. Explicit selections replace the corresponding `post-select` tags,
and an empty list clears them. For a file without a marker, supply
`available_measurements` when you know the number of records available at
decision time. The CLI accepts `--available-measurements N` or
`--available-records 15,23` (use `none` for an empty set).
Run `python -m lightstim.evaluation --help` for file-based
verification, space comparison, sampling and resource estimates.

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

### Follow the records through the rotation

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
   `Evaluation.run()` needs a target observable for flip scoring. This
   example scores a state directly with `LogicalIntent.fidelity()`.

### Apply the frame before scoring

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
