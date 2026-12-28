# Gross-code Pauli product measurements

`BBPPMExperiment` builds a Stim circuit for an ordered sequence of logical
Pauli product measurements on one `[[144, 12, 12]]` gross-code module. Logical
indices run from 1 through 12 in the basis used by [Tour de gross](https://arxiv.org/abs/2506.03094).

## Build and use a circuit

```python
from lightstim.protocols.bb_ppm import BBPPMExperiment, BBPPMStep
from lightstim.qec_code.BB_code.ppm import build_tour_de_gross_code

experiment = BBPPMExperiment(
    build_tour_de_gross_code(),
    [BBPPMStep(((1, "Y"),))],
    rounds=10,
    initial_states="X",
    final_measure_states="X",
)
circuit = experiment.build()
records = circuit.compile_sampler(seed=0).sample(shots=32)
y1_outcomes = experiment.ppm_outcomes[0].evaluate(records)
```

Each `BBPPMStep` requests one joint measurement. For example,
`BBPPMStep(((2, "X"), (7, "Z"), (12, "X")))` measures the product
`X2 Z7 X12`. Each logical index may occur once per step. Steps execute in the
order supplied and may measure noncommuting products. Native measurements
can act on logical qubit 1. General measurement synthesis uses qubit 1 as a
disposable pivot and qubits 2 through 12 as data.

`initial_states` and `final_measure_states` specify uniform physical-data
preparation and readout in the X or Z basis. The initial basis defaults to Z
and the final basis defaults to the initial basis. `rounds` sets the number
of extraction rounds for each native measurement. The initial and final QEC
boundaries are noiseless by default.

After `build()`, `ppm_outcomes[i].evaluate(records)` returns the record
parity of step `i`, including its classical Pauli frame. A zero bit means
eigenvalue +1 and a one bit means −1. This bit is the measurement result only
for a noiseless circuit. It is the raw parity of one extraction round: with
noise, every error on those records enters it, and in a ten-round `Y1` at
`p = 1e-3` it differs from the ideal result in about half of the shots. Under
noise the result is the record parity of the outcome observables, corrected by
the decoder's prediction for them (see
[Score the reported outcome](#score-the-reported-outcome)).

Use `experiment.build_noisy_circuit(noise_params)` with a LightStim
`NoiseConfig` to apply noise to the built circuit, including idle locations.
This is the only way to add noise. `experiment.builder.build_noisy_circuit`,
the call of other LightStim experiments, raises an error: the builder holds a
construction buffer in which the readout of an LPU round is not yet in its
physical form, with one more timestep per round for a native measurement
with a Bell pair.
The noise model is `circuit_level_with_idling`, in which every qubit without
an operation in a timestep idles. The other LightStim
models (`circuit_level`, `phenomenological`, `code_capacity`, `XZ_biased`) can
be selected as well, with `noise_model` at construction or in
`build_noisy_circuit`. They place idle noise at the tagged start of an
extraction round, on the data qubits that the injector counts as active. In
these circuits that noise also enters the ideal boundary rounds, and it no
longer reaches the data qubits after a logical shift, which measures them and
uses them again without a reset. The benchmark and all results given here use
`circuit_level_with_idling`.

A measurement error reports the wrong outcome with probability `p_meas`.
LightStim writes it as a Pauli flip before the measurement, which is the same
fault when the measured qubit is reset or discarded next. One readout is
followed by neither. A basic shift moves the data in two rounds of swaps and
reads the 144 vacated qubits after each; after the first round these are the
data qubits, and the second round moves data onto them again without a
reset. A flip before that readout would be a real flip of a qubit that stays
in use. Its error is therefore Stim's `M(p_meas)`, a wrong record of an
unchanged state, as in the noise model of the paper. Every other noise
instruction is that of `circuit_level_with_idling`, and a circuit without a
logical shift is exactly what that model gives. The benchmark runner injects
noise through the same function, `inject_noise` of
`lightstim.qec_code.BB_code.ppm.experiment`. It takes a circuit as `build()`
returns it and refuses one with noise instructions or REPEAT blocks, and one
that fails the timestep check of `build()`, in which every readout whose
qubit is used again without a reset counts as declared (see
[Schedule and noise compared with the paper](#schedule-and-noise-compared-with-the-paper)).
So it refuses the construction buffer of a native measurement with a Bell
pair as well.

## Score the reported outcome

A PPM that anticommutes with the prepared state has a random outcome, and
`BBPPMExperiment` has no observable for it. A readout error repeated in
every extraction round then changes the reported bit without a detection
event. `BBPPMReferenceExperiment` takes the same arguments for a single PPM
and adds twelve ideal reference qubits after the physical ones. Each logical
qubit starts in a Bell pair with one of them, and the reference partner of the
target is measured before the noisy protocol:

```python
from lightstim.protocols.bb_ppm import BBPPMReferenceExperiment

experiment = BBPPMReferenceExperiment(
    build_tour_de_gross_code(),
    [BBPPMStep(((1, "Y"),))],
    rounds=10,
    initial_states="X",
)
circuit = experiment.build()
records = circuit.compile_sampler(seed=0).sample(shots=32)
reported = experiment.ppm_outcomes[0].evaluate(records)
reference = experiment.reference_outcomes[0].evaluate(records)
assert (reported == reference).all()  # without noise
```

The Bell checks become automatic observables: this `Y1` circuit has 24
independent ones, against 11 in the plain experiment.
`experiment.logical_checks["outcome_observables"]` lists the observables
whose XOR equals the reported bit XOR the reference bit up to detectors: one
for a native measurement, possibly several for a compiled plan, whose result
can combine native outcomes. A shot in which the decoder mispredicts their
parity reported the wrong result. For a plan with one native measurement,
`logical_checks["outcome_mask"]` marks the observables that flip when one LPU
vertex readout is wrong in every round; it is `None` for a compiled plan.
`vertex_check_qubits()` lists the check qubits with those readouts.
`build()` raises if these relations do not hold.

The reference qubits, the entangling gates, the reference measurement and
both boundaries are noiseless, and no idle noise is placed on a reference
qubit, so the noise is that of `BBPPMExperiment`. The experiment requires
noiseless boundaries and readout in the preparation basis.

## Logical error rate

The [worked example](../../notebooks/LogicalOps/logical_PPM_BB_code.ipynb)
draws ticks 12 to 14 of the `Y1` circuit, in which the LPU edge qubits and
the check qubits of the first gate layer are reset and that layer prepares
the Bell pair, checks the noiseless detectors and
observables, and shows the recorded error rates of `Y1` at four noise
points. Its diagram cell holds the diagram of ticks 0 to 165, about 54 MB, as
a commented-out line. The notebook runs no noisy sampling and no decoding. It
shows the recorded results after checking that they belong to the
circuit it builds. To sample a measurement, use `run_bb_ppm.py` (see the
[benchmark instructions](../../benchmarks/logical_ops/README.md#gross-code-pauli-product-measurements)).

The benchmark sets the one-qubit, two-qubit, measurement, reset, and idle
error probabilities to the same value `p` in LightStim's
`circuit_level_with_idling` model. A shot fails if any logical observable
predicted by Relay-BP differs from the sampled observable. The reported rate
is the failure count divided by all shots. A decoder correction that fails
the syndrome check is also counted under nonconvergence. Intervals are
exact two-sided 95% Clopper–Pearson intervals.

The benchmark, `bell_reference`, builds `BBPPMReferenceExperiment`. For a
native target its 24 observables are the 23 Bell checks that commute with the
target, as in the Choi-style test of the native measurements, plus the check
of the reported bit against its reference. A shot that reports the wrong
result is therefore a logical failure. The result manifest also counts two
classes in its `scoring` block: `outcome_failures`, where the reported bit is
wrong, and `commuting_check_failures`, where one of the other 23 checks is
wrong once the reported-bit factor is removed. A shot in both classes, for
example after a logical error that flips the result before the measurement,
counts once in the headline. The classes are exact for a shot on which the
decoder converged. If its correction misses the syndrome, they depend, like
the headline, on the records that represent each observable, so the manifest
gives every count by convergence as well (`converged_*`, `unconverged_*`). A
compiled target has the headline and `outcome_failures` only. The benchmark
takes one PPM, read out in the preparation basis, and needs `rounds >= 3`:
with fewer rounds the Relay adapter cannot represent the readout errors that
change the reported bit, and the campaign refuses to start.

Before its first shot, a campaign checks the noiseless circuit: the reported
bit must equal its reference, and for a native target a readout error of any
LPU vertex check in every round must flip the outcome observable without a
detection event.

The recorded results of `Y1` with ten rounds and X-basis preparation and
readout, beside the paper's simulation of the same measurement:

| `p` | Shots | Failures (not converged) | Rate (95 % interval) | Paper, simulated |
|---|---|---|---|---|
| 0.001 | 1,500,000 | 26 (23) | 1.7 (1.1 to 2.5) × 10⁻⁵ | 0.8 to 1.3 × 10⁻⁵ |
| 0.002 | 40,000 | 29 (8) | 7.3 (4.9 to 10.4) × 10⁻⁴ | 3.1 to 5.1 × 10⁻⁴ |
| 0.003 | 3,000 | 39 (4) | 1.3 (0.9 to 1.8) × 10⁻² | 0.8 to 1.2 × 10⁻² |
| 0.004 | 1,000 | 67 (13) | 6.7 (5.2 to 8.4) × 10⁻² | 22 to 29 × 10⁻² |

In brackets are the failures on shots where Relay-BP did not converge, which
happened on 34, 9, 4 and 13 shots in all.
The last column gives the ends of the error bars of the points for `Y1` in
the left panel of the paper's Fig. 15, read from the coordinates of the
published vector graphic; the paper does not tabulate them. The two circuits
differ as listed [below](#schedule-and-noise-compared-with-the-paper), and the
decoders, as Table 7 of the paper is read here, in `gamma_dist_interval`. The
[counts](../../benchmarks/logical_ops/reference/bb_ppm/y1_bell_reference_20261221/results.csv)
and the [run configuration](../../benchmarks/logical_ops/reference/bb_ppm/y1_bell_reference_20261221/results.manifest.json)
are in the repository.

The decoder was Relay-BP 0.2.2 with the runner's default settings:
`alpha = 1.0`, `gamma0 = 0.125`, `pre_iter = 80`, `num_sets = 600` (the number
of relay legs), `set_max_iter = 60`, `gamma_dist_interval = (-0.05, 0.70)` and
`stop_nconv = 5`. Except for the interval they are Table 7 of the paper read
as arguments of the `relay-bp` package, which is an inference. Table 7 gives
`gamma = 0.79` and `rng_width = 0.45` for `Y1` (row “other gross”) and
`ewainit_discount_factor = 0.875`, `num_sets = 600`, `pre_iter = 80`,
`set_num_iters = 60`, `stop_nconv = 5`, `max_iter = 60` and
`ms_scaling_factor = 1` for all gates, in the parameters of the paper's own
implementation. The reading is `gamma0 = 1 − ewainit_discount_factor`,
`gamma_dist_interval = (1 − gamma − rng_width, 1 − gamma + rng_width)`,
`alpha = ms_scaling_factor` and `set_max_iter = set_num_iters`, and leaves
`max_iter` without a counterpart.

The interval of the row for `Y1` is then `(-0.24, 0.66)`. The paper chooses
`gamma` and `rng_width` per circuit, and the Relay-BP paper (Müller et al.,
arXiv:2506.01779) chose its intervals from a sweep at `p = 0.003`. The
interval used here was likewise chosen for this circuit, in a search over 16
settings at `p = 0.003` and `0.001`; several of them do as well within the
statistical errors. In the parameters of Table 7 it is `gamma = 0.675` and
`rng_width = 0.375`. The recorded sweep drew new samples.

The sweep consists of eight runs, each with a seed of its own, whose shot
counts were fixed in advance. `merge_bb_ppm.py` added their counts; the
manifest lists the seed and the counts of every run. The following commands
repeat it. Decoding took 816 CPU hours, 733 of them at `p = 0.001`.

```bash
while read p shots seed; do
    python benchmarks/logical_ops/run_bb_ppm.py --target Y1 --p-values $p --shots $shots \
        --seed $seed --checkpoints compact \
        --run-dir benchmarks/logical_ops/results/y1_run_$seed \
        --output benchmarks/logical_ops/results/y1_$seed.csv
done <<'RUNS'
0.001 300000 2026122150
0.001 300000 2026122151
0.001 300000 2026122152
0.001 300000 2026122154
0.001 300000 2026122155
0.002 40000 2026122160
0.003 3000 2026122170
0.004 1000 2026122180
RUNS
python benchmarks/logical_ops/merge_bb_ppm.py benchmarks/logical_ops/results/y1_20261221*.csv \
    --output benchmarks/logical_ops/results/y1_merged.csv
```

The samples of a run follow from its seed, noise point and shot count, and not
from the decoder settings. Stim repeats a seeded sample only in the same
version (1.16.0 for this sweep) and on a machine with the same SIMD width.

Not every failure is a property of the measurement. A readout error of one
LPU vertex check in the first three, or in the last three, of the ten rounds
of `Y1` leaves a single detection event. With the
default Relay-BP settings and the priors of `p = 1e-3`, Relay-BP does not
converge on this error for 21 of the 24 vertex checks in the first three
rounds and for 21 of the 24 in the last three, and the shot counts as a
failure. For the other checks it returns the right correction, but it stops
early only after five converged legs (`stop_nconv = 5`), so it still runs
more than 36,000 of its at most 36,080 iterations. BP+OSD (min-sum, OSD-CS of
order 10) finds the three errors in all 48 cases. Such shots are among the
`unconverged_*` counts, which a rate quoted for the measurement should state
separately.

For a short command-line run, see the
[benchmark instructions](../../benchmarks/logical_ops/README.md#gross-code-pauli-product-measurements).

## Schedule and noise compared with the paper

The circuits implement the protocol of
[Tour de gross](https://arxiv.org/abs/2506.03094) with a schedule of their
own. A timestep is one TICK-delimited moment: a gate, a reset or a
measurement takes one, and a qubit without an operation idles (Sec. 2.2).
`build()` checks every circuit for one operation per qubit and timestep. The
differences below are consistent in themselves, and no noise location is
missing or counted twice, but they change the number of fault locations. A
logical error rate measured here is therefore not the paper's number for the
same instruction. All counts were taken on the built circuits; `Y1` stands
for `Y1` with ten rounds, X preparation and X readout.

1. **Length of an LPU round.** A round takes 12 timesteps for `X1`, `Z1`,
   `X7` and `Z7`, 13 for `Y1`, `Y7`, `X1 X7` and `Z1 Z7`, 14 for `X1 Z7` and
   `Z1 X7`, and 15 for `X1 Y7`, `Y1 X7`, `Y1 Y7`, `Y1 Z7` and `Z1 Y7`: one
   for the resets, one per gate layer and one for the readout. The paper
   reports 12 per cycle for its graph-coloring schedule (App. A.5).
2. **Check qubits of an LPU round.** Each check qubit is reset in the
   timestep before its first gate and measured in the one after its last, as
   the paper initializes check qubits as late and measures them as early as
   possible (App. A.5). Of the 959 idle locations of the 187 check qubits in a
   round of `Y1`, 27 lie between two gates of their qubit; the others come
   before its reset or after its readout (item 7).
3. **Edge reset.** The LPU edge qubits, 47 for `Y1`, are reset in a timestep
   of their own before the first round, through which the 144 data qubits
   idle. The paper counts no timestep for this step.
4. **Round after the measurement.** The LPU edge readout is followed by one
   noisy round of the BB code, 11 timesteps, before the ideal final round;
   the readout shares the first of them with the reset of the BB check
   qubits. The paper's in-module operation also ends with one cycle of the
   original BB code, which "returns the information to the original code
   space" (Sec. 2.3). Table 2 gives 120 timesteps, ten cycles of 12
   (App. A.5, C = 10). This leaves no room for that cycle, although
   Sec. 2.3 says that the duration generally includes it. The simulated
   circuit ends with "a final cycle of noise-free stabilizer measurements"
   (Sec. 2.6). The paper does not say whether the return cycle is noisy in
   its simulation or is that final cycle; the fault count below is given
   for both cases.
5. **Round of the BB code.** Outside the LPU a round takes 11 timesteps:
   reset, Hadamard gates on the 72 X-check qubits, seven CNOT layers, the
   Hadamard gates again, readout. Its 144 Hadamard gates have single-qubit
   gate noise. The paper's cycle takes 8 timesteps and its noise model has no
   single-qubit gate (Sec. 2.2 and 2.6). An LPU round resets its check
   qubits in the X basis, except the Z-prepared partner of the Bell check
   (qubit 377, in every mode but `X1` and `X7`), measures all of them in X,
   and has no Hadamard gate.
6. **Basic shift.** A basic shift takes 7 + 11 = 18 timesteps: a reset of
   the 144 check qubits, two CNOT layers, a readout, two CNOT layers, a
   readout, and a round of the BB code as in item 5. The paper counts
   6 + 8 = 14, with no timestep for a reset (Sec. 2.2).
7. **Idle noise on qubits not in use.** Every physical qubit without an
   operation idles, also one that has not been reset yet or that has been
   measured: 10,450 of the 25,742 idle locations of `Y1`, 9,320 of them on
   check qubits of the LPU rounds (item 2). None of them can flip a detector
   or an observable, so they change the number of fault locations and
   nothing else.

For `Y1` the paper gives `N = 400,117` faults of probability `p/15`
(Table 6). The circuit built here has 627,630, of which 462,212 flip a
detector or an observable. That is 1.155 times `N`, taking `N` to count the
faults with an effect, which the paper does not state. If the paper's return
cycle (item 4) is noise-free, items 1, 3 and 4 account for the excess to
about 0.2 %. Estimates of their shares of the 462,212 faults are: 32,112
faults in the round after the measurement (item 4, with the Hadamard gates
of item 5), 2,160 in the edge-reset timestep (item 3), and at most 28,650 in
ten rounds for the thirteenth timestep of a round (item 1), which adds 191
idle locations on data and edge qubits. Without these three, at least
399,290 remain, 0.998 `N`; the last estimate is an upper bound. The idle
locations of the check qubits in the LPU rounds hold 3,915 faults with an
effect, all between two gates of their qubit (item 2). If the return cycle
is noisy, the round after the measurement is not subtracted, and by the same
estimates about 431,000 remain, 1.08 `N`. Item 6 concerns circuits with a
logical shift only, and item 7 no fault with an effect.
