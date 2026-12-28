"""Gross-code PPM experiments with automatic checks and a classical Pauli frame.

The graph/measurement protocol follows Tour de gross (arXiv:2506.03094).
The scheduler is a checked implementation of the ordering constraints of its
Appendix A.5, not a claim to reproduce either schedule reported there: graph
coloring takes 12 timesteps per deformed-code cycle, integer programming
9C + b timesteps for C cycles. All detector/observable policy and sampling
are supplied by the existing LightStim infrastructure.

Each TICK-delimited moment is one timestep (Sec. 2.2): a gate, an
initialization or a measurement occupies its qubits for one moment, and a
qubit without an operation in a moment idles. Pauli corrections are tracked
in software (App. A.4) and take no timestep.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby

import numpy as np
import stim

from lightstim.ir.builder import CircuitBuilder
from lightstim.ir.coupler import LogicalCouplerProtocol
from lightstim.ir.logical_history import LOGICAL_HISTORY_TAG
from lightstim.ir.qec_patch import QECPatch
from lightstim.ir.qec_system import QECSystem
from lightstim.ir.tracker import SyndromeTracker
from lightstim.noise.config import NOISE_MODELS, NoiseConfig
from lightstim.noise.injector import NoiseInjector
from lightstim.noise.rules import FlipBeforeMeasurement
from lightstim.qec_code.BB_code import BBCodeExtractionBlock
from lightstim.qec_code.BB_code.ppm.shift import (
    build_tour_de_gross_code, logical_shift_tableaus, decompose_logical_shift,
)
from lightstim.qec_code.BB_code.ppm.lowering import (
    BBPPMCompiler, BBPPMPlan, Measure, Shift, PauliFrameUpdate, RecordParity,
)
from lightstim.qec_code.BB_code.ppm.native import build_native_measurement
from lightstim.qec_code.BB_code.ppm.frame import BBFrameAdapter
from lightstim.qec_code.BB_code.ppm.native_round import (
    apply_native_round, finalize_native_basis, rewrite_parity,
)


@dataclass(frozen=True)
class BBPPMStep:
    """One logical Pauli product; indices 1..12 refer to the paper basis."""
    targets: tuple[tuple[int, str], ...]

    def __post_init__(self):
        normalized = tuple((q, str(p).upper()) for q, p in self.targets)
        if any(isinstance(q, (bool, np.bool_)) or not isinstance(q, (int, np.integer)) or not 1 <= q <= 12
               for q, _ in normalized):
            raise ValueError('Logical qubit indices must be integers in 1..12.')
        if len({q for q, _ in normalized}) != len(normalized):
            raise ValueError('A logical qubit may appear only once in a PPM.')
        if any(p not in 'IXYZ' or len(p) != 1 for _, p in normalized):
            raise ValueError('PPM letters must be I, X, Y, or Z.')
        normalized = tuple(sorted((int(q), p) for q, p in normalized if p != 'I'))
        if not normalized:
            raise ValueError('A PPM must contain at least one nonidentity Pauli.')
        object.__setattr__(self, 'targets', normalized)


@dataclass(frozen=True)
class BBPPMOutcome:
    """Measurement records whose parity is a PPM result in a noiseless circuit.

    XOR the absolute measurement records and ``constant`` to obtain the bit
    (0 = +1, 1 = -1); ``evaluate`` does that and nothing else. The bit is the
    measurement result only without noise. The records are those of a single
    extraction round, so under noise every error on them enters the bit: in
    a ten-round Y1 at p = 1e-3 it differs from the ideal result in about half
    of the shots. The noisy result has to be decoded.
    BBPPMReferenceExperiment provides it through its outcome observables:
    their record parity, corrected by the decoder's prediction, is the
    reported bit relative to an independent reference. A random outcome is
    legitimate; a wrong one is a logical failure.
    """
    step: int
    targets: tuple[tuple[int, str], ...]
    records: tuple[int, ...]
    constant: bool = False

    def evaluate(self, samples):
        samples = np.asarray(samples, dtype=bool)
        return np.logical_xor.reduce(samples[..., self.records], axis=-1,
                                     initial=self.constant)


@lru_cache(maxsize=1)
def _gross_compiler():
    return BBPPMCompiler(logical_shift_tableaus())


def _aux_coord(q):
    return (100.0 + (q - 288) % 15, 100.0 + (q - 288) // 15)


def _known_noise_model(noise_model):
    if noise_model not in NOISE_MODELS:
        raise ValueError(f'Unknown LightStim noise model {noise_model!r}; use one of {", ".join(NOISE_MODELS)}.')
    return noise_model


def _physical_targets(instruction):
    """Qubits that a unitary, reset or measurement occupies, one entry per use.

    This is the operated-qubit definition of LightStim's idle-noise rule.
    """
    data = stim.gate_data(instruction.name)
    if instruction.name == 'MPAD' or not (
            data.is_unitary or data.is_reset or data.produces_measurements):
        return []
    return [t.value for t in instruction.targets_copy()
            if t.is_qubit_target or t.is_x_target or t.is_y_target or t.is_z_target]


@lru_cache(maxsize=1)
def _error_rules():
    """Gate, reset and readout rules of ``circuit_level_with_idling``, at nonzero rates."""
    rates = NoiseConfig(p_1q=1e-3, p_2q=1e-3, p_meas=1e-3, p_reset=1e-3)
    return rates, tuple(NoiseInjector.from_circuit_level_with_idling(rates, []).rules)


def check_one_operation_per_timestep(circuit, reused_readouts=()):
    """Raise unless every TICK-delimited moment of a clean circuit is one timestep.

    The check comes before noise is injected and reads no noise channel, so
    a circuit that already holds noise instructions, a readout with a flip
    probability included, is refused.

    Idle noise goes to the qubits without a physical operation in a moment.
    That mask is right only if a moment holds at most one operation per qubit
    and no identity gate stands in for a classical frame update. A combined
    measure-reset instruction is two operations under one name. An ideal
    (``noiseless``) operation must not share a moment with a noisy one either:
    the moment would count as noisy and put idle noise into the ideal boundary.
    So would a moment without any operation, in which every qubit idles
    unless its TICK is tagged ``noiseless``.

    The circuit must also be one that the noise model reads as it is meant:

    * Ideal moments stand before the first and after the last noisy moment.
      One in between would be a timestep through which no qubit idles.
    * A noisy operation is one for which ``circuit_level_with_idling`` has a
      gate, reset or readout error. Any other would be busy and free of noise.
    * No operation is controlled by a measurement record or a sweep bit: a
      correction is tracked in software and is not a gate.
    * A qubit is reset before its first operation, and after a readout before
      its next one. ``reused_readouts`` names the exceptions by their absolute
      measurement records: the readouts after which the qubit is used again
      without a reset, as in a logical shift. They must be all readouts of
      that kind and no others, because ``inject_noise`` finds them by the
      same rule and gives them their error as an outcome flip.
    """
    circuit = circuit.flattened()
    if circuit.without_noise() != circuit:
        raise RuntimeError('check_one_operation_per_timestep needs a circuit without noise; '
                           'this one has noise instructions.')
    reused = _reused_readouts(circuit)
    rates, rules = _error_rules()
    moment, busy, ideal = 0, set(), set()
    reset, found, records = set(), {}, 0
    noisy_before, ideal_since = False, None
    for index, instruction in enumerate(circuit):
        if instruction.name == 'TICK':
            if not busy and instruction.tag != 'noiseless':
                raise RuntimeError(f'Moment {moment} holds no physical operation; '
                                   'every qubit would idle through it.')
            if noisy_before and False not in ideal and ideal_since is None:
                ideal_since = moment
            moment, busy, ideal = moment + 1, set(), set()
            continue
        if instruction.name in ('I', 'II'):
            raise RuntimeError(f'Moment {moment} contains an identity gate; '
                               'a frame update is not a physical operation.')
        data = stim.gate_data(instruction.name)
        if data.is_reset and data.produces_measurements:
            raise RuntimeError(f'Moment {moment} measures and resets with one {instruction.name} '
                               'instruction; the two take one timestep each.')
        if data.is_unitary and any(target.is_measurement_record_target or target.is_sweep_bit_target
                                   for target in instruction.targets_copy()):
            raise RuntimeError(f'Moment {moment} holds a classically controlled {instruction.name}; '
                               'a correction is tracked in software and takes no timestep.')
        found.update((records + offset, moment) for offset in reused.get(index, ()))
        records += instruction.num_measurements
        targets = _physical_targets(instruction)
        if not targets:
            continue
        if len(set(targets)) < len(targets) or not busy.isdisjoint(targets):
            twice = sorted(q for q in set(targets) if q in busy or targets.count(q) > 1)
            raise RuntimeError(f'Moment {moment} holds two physical operations on '
                               f'{len(twice)} qubits, e.g. {twice[:5]}.')
        busy.update(targets)
        ideal.add(instruction.tag == 'noiseless')
        if len(ideal) > 1:
            raise RuntimeError(f'Moment {moment} mixes noiseless and noisy operations.')
        if instruction.tag != 'noiseless':
            if ideal_since is not None:
                raise RuntimeError(f'Moment {ideal_since} is ideal and moment {moment} is noisy again; '
                                   'no qubit would idle through an ideal moment between noisy ones.')
            if not any(noise for rule in rules for noise in rule.apply(instruction, rates, set())):
                raise RuntimeError(f'Moment {moment} holds a noisy {instruction.name}, '
                                   'for which the noise model has no error.')
            noisy_before = True
        if data.is_reset:
            reset.update(targets)
        elif not reset.issuperset(targets):
            fresh = sorted(set(targets) - reset)
            raise RuntimeError(f'Moment {moment} applies {instruction.name} to {len(fresh)} qubits '
                               f'that were never reset, e.g. {fresh[:5]}.')
    declared = set(reused_readouts)
    undeclared = sorted(record for record in found if record not in declared)
    if undeclared:
        raise RuntimeError(f'{len(undeclared)} readouts are followed by an operation without a reset '
                           f'of their qubit, e.g. record {undeclared[0]} in moment {found[undeclared[0]]}.')
    unused = sorted(declared.difference(found))
    if unused:
        raise RuntimeError(f'{len(unused)} readouts are declared as reused, but a reset or no '
                           f'operation follows them, e.g. record {unused[0]}.')


class _FlipBeforeMeasurementWithoutOutcomeFlip(FlipBeforeMeasurement):
    """LightStim's readout error, except for a measurement that carries its own."""

    def apply(self, instruction, config, active_qubits):
        if instruction.gate_args_copy():
            return [], []
        return super().apply(instruction, config, active_qubits)


def _reused_readouts(circuit):
    """Readouts whose qubit is used again without a reset.

    Return ``{i: offsets}``: instruction ``i`` of ``circuit``, which has no
    REPEAT block, measures its targets ``offsets``, and the next operation on
    each of them is not a reset. A qubit that is reset next, or not used
    again, is not among them.
    """
    next_is_reset, reused = {}, {}
    for index in range(len(circuit) - 1, -1, -1):
        instruction = circuit[index]
        qubits = _physical_targets(instruction)
        if instruction.name in ('M', 'MX', 'MY'):
            offsets = {k for k, q in enumerate(qubits) if next_is_reset.get(q) is False}
            if offsets:
                reused[index] = offsets
        is_reset = stim.gate_data(instruction.name).is_reset
        next_is_reset.update((q, is_reset) for q in qubits)
    return reused


def _records(circuit, readouts):
    """Absolute measurement records of ``readouts``, as ``_reused_readouts`` returns them."""
    records, cursor = set(), 0
    for index, instruction in enumerate(circuit):
        records.update(cursor + offset for offset in readouts.get(index, ()))
        cursor += instruction.num_measurements
    return records


def inject_noise(clean, noise_params, num_physical_qubits):
    """Return the clean circuit of a BB PPM experiment with noise.

    ``build_noisy_circuit`` calls this function for its default model, and the
    benchmark runner always does. The model is LightStim's
    ``circuit_level_with_idling`` on the qubits below ``num_physical_qubits``,
    with one readout error in another form.

    A measurement fails by reporting the wrong outcome (Tour de gross,
    Sec. 2.6; ``p_meas``). LightStim writes that as a Pauli flip before the
    measurement, which is the same fault if the qubit is reset or discarded
    next. One readout is followed by neither: the first one of a basic shift
    measures the vacated data qubits, and the next round of swaps moves data
    onto them (Sec. 2.2: the measurement reinitializes them "up to an
    unapplied but tracked Pauli correction"). A flip before it would be a
    real flip of the reused qubit, in agreement with its record. A readout
    whose qubit next meets an operation that is not a reset therefore gets
    its error as Stim's ``M(p_meas)``: a wrong record of an unchanged state.

    Every other noise instruction, and with it the idle noise of every qubit,
    is that of the stock model. A circuit without such a readout, which is
    every circuit without a logical shift, gets the stock result itself.

    ``clean`` is a circuit as ``build()`` returns it. One with REPEAT blocks
    or noise instructions is refused, and so is one that fails
    ``check_one_operation_per_timestep``, the check of ``build()``. Every
    readout whose qubit is used again without a reset counts as declared
    there: ``build()`` has held the circuit of the experiment to the
    readouts that it declares. The construction buffer
    ``experiment.builder.circuit`` fails the check for a native measurement
    with a Bell pair; without one, its operations are those of the built
    circuit.
    """
    if any(isinstance(item, stim.CircuitRepeatBlock) for item in clean):
        raise ValueError('inject_noise needs a circuit without REPEAT blocks, as build() returns it.')
    if clean.without_noise() != clean:
        raise ValueError('inject_noise needs a circuit without noise; this one already has noise instructions.')
    readouts = _reused_readouts(clean)
    try:
        check_one_operation_per_timestep(clean, _records(clean, readouts))
    except RuntimeError as error:
        raise ValueError('inject_noise needs a circuit that passes check_one_operation_per_timestep, '
                         f'as build() returns it: {error}') from error
    injector = NoiseInjector.from_circuit_level_with_idling(
        noise_params, list(range(num_physical_qubits)))
    position, = (k for k, rule in enumerate(injector.rules) if type(rule) is FlipBeforeMeasurement)
    parameter = injector.rules[position].param_name
    injector.rules[position] = _FlipBeforeMeasurementWithoutOutcomeFlip(parameter)
    p_meas = noise_params.get(parameter)
    # An ideal readout has no error in either form.
    reused = {index: offsets for index, offsets in readouts.items()
              if p_meas > 0 and clean[index].tag != 'noiseless'}
    if reused:
        clean = clean.copy()
        for index in sorted(reused, reverse=True):
            instruction = clean.pop(index)
            runs = groupby(enumerate(instruction.targets_copy()), lambda item: item[0] in reused[index])
            # One instruction per run of targets keeps the order of the records.
            for flip, run in reversed([(flip, [target for _, target in run]) for flip, run in runs]):
                clean.insert(index, stim.CircuitInstruction(
                    instruction.name, run, [p_meas] if flip else [], tag=instruction.tag))
    return injector.inject_noise(clean)


class _BBNativeCoupler(LogicalCouplerProtocol):
    """Attach one native LPU measurement to its gross-code patch."""

    EXPECTED_PATCH_COUNT = 1

    def _build_coupler_geometry(self, coupler_patch, patches, *, native, index_map):
        patch, = patches
        # Native checks use system-wide qubit IDs. Compare them to the patch
        # stabilizers in canvas coordinates, which both patches share.
        coords = {index_map[coord]: coord for coord in patch.index_map}
        for q, role in sorted(native.auxiliary_roles.items()):
            coords[q] = _aux_coord(q)
            coupler_patch.add_qubit(*coords[q], role=role)
        originals = {
            stab['syn_coord']: {patch.qubit_coords[q]: p for q, p in stab['pauli'].items()}
            for stab in patch.stabilizers
        }
        for check in native.checks:
            support = {coords[q]: 'IXYZ'[check.pauli[q]] for q in check.pauli.pauli_indices()}
            syn_coord = coords[check.ancillas[0]]
            if check.kind == 'bb':
                if originals[syn_coord] == support:
                    continue  # Keep unchanged checks on the original patch.
                coupler_patch.conflicting_stabilizer_coords.add(syn_coord)
            letters = set(support.values())
            kind = next(iter(letters)) if len(letters) == 1 and 'Y' not in letters else 'Mixed'
            coupler_patch.stabilizers.append({'pauli': support, 'type': kind, 'syn_coord': syn_coord})


class BBPPMExperiment:
    """Build a single gross-module PPM sequence, then use SimulationPipeline.

    ``initial_states`` and ``final_measure_states`` are uniform physical X/Z
    bases, not arbitrary per-logical-qubit state preparation. General PPMs
    use logical qubit 1 as a disposable pivot; qubits 2..12 carry data.
    Native measurements may also target qubit 1. Sequences need not commute.
    No atom loss, T gate, inter-module measurement or manual OBS is used.

    Pass ``plans`` to execute previously compiled BBPPMPlan objects verbatim,
    without running the logical compiler again. Their targets must match the
    sequence in order, and measurement keys must be unique across the plans.

    ``noise_model`` is any model of ``lightstim.noise.config.NOISE_MODELS``,
    here and in ``build_noisy_circuit``. In ``circuit_level_with_idling``, the
    default, every qubit without an operation in a timestep idles. The other
    models put idle noise on the data qubits at the start of an extraction
    round, see ``docs/api/bb_ppm.md``.
    """
    def __init__(self, code, ppm_sequence, *, initial_states='Z',
                 final_measure_states=None, rounds=10, rounds_init=1,
                 rounds_final=1, idle_rounds=0, noiseless_boundaries=True, noise_params=None,
                 noise_model='circuit_level_with_idling',
                 logical_tracking='slabs', plans=None):
        self.code = build_tour_de_gross_code() if code is None else code
        if getattr(self.code, 'logical_preset', None) != 'tour_de_gross':
            raise ValueError('Use build_tour_de_gross_code() for the paper logical basis.')
        if self.code.shift != (0, 0):
            raise ValueError('BB PPM requires the gross-code patch at the canvas origin (shift=(0, 0)).')
        self.ppm_sequence = tuple(ppm_sequence)
        if any(not isinstance(s, BBPPMStep) for s in self.ppm_sequence):
            raise TypeError('ppm_sequence must contain BBPPMStep objects.')
        self.initial_states = str(initial_states).upper()
        self.final_measure_states = str(final_measure_states or initial_states).upper()
        if self.initial_states not in ('X', 'Z') or self.final_measure_states not in ('X', 'Z'):
            raise ValueError('Uniform initialization/readout bases must be X or Z.')
        for name, value, minimum in (('rounds', rounds, 1), ('rounds_init', rounds_init, 1),
                                     ('rounds_final', rounds_final, 1), ('idle_rounds', idle_rounds, 0)):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}.')
            setattr(self, name, value)
        if logical_tracking != 'slabs':
            raise ValueError('BB PPM requires the record-aware slabs tracker.')
        self.logical_tracking = logical_tracking
        self.noiseless_boundaries = bool(noiseless_boundaries)
        self.noise_params = noise_params
        self.noise_model = _known_noise_model(noise_model)
        if plans is None:
            self.plans = tuple(_gross_compiler().compile(s.targets, prefix=f'ppm{i}')
                               for i, s in enumerate(self.ppm_sequence))
        else:
            self.plans = tuple(plans)
            self._validate_precompiled_plans()
        self.ppm_outcomes = {}
        self._clean = None

    def _validate_precompiled_plans(self):
        """Validate plan/sequence identity and record wiring without searching."""
        if len(self.plans) != len(self.ppm_sequence):
            raise ValueError('plans must contain one plan per PPM in ppm_sequence.')
        measured_keys = set()

        def check_parity(parity):
            if not isinstance(parity, RecordParity):
                raise TypeError('Plan result and correction parities must be RecordParity objects.')
            missing = set(parity.keys) - measured_keys
            if missing:
                raise ValueError(f'Plan references measurement keys before they are defined: {sorted(missing)}')

        for i, (step, plan) in enumerate(zip(self.ppm_sequence, self.plans)):
            if not isinstance(plan, BBPPMPlan):
                raise TypeError('plans must contain BBPPMPlan objects.')
            expected = stim.PauliString(12)
            for q, p in step.targets:
                expected[q - 1] = p
            try:
                target = stim.PauliString(plan.target)
            except (TypeError, ValueError) as exc:
                raise ValueError(f'Plan {i} has an invalid target Pauli.') from exc
            if target != expected:
                raise ValueError(f'Plan {i} target does not match ppm_sequence[{i}].')
            for operation in plan.operations:
                if isinstance(operation, Measure):
                    if not isinstance(operation.key, str) or not operation.key:
                        raise ValueError('Plan measurement keys must be nonempty strings.')
                    if operation.key in measured_keys:
                        raise ValueError(f'Duplicate measurement key {operation.key!r}; compile plans with distinct prefixes.')
                    measured_keys.add(operation.key)
                elif isinstance(operation, PauliFrameUpdate):
                    check_parity(operation.parity)
                elif not isinstance(operation, Shift):
                    raise TypeError(f'Unknown plan operation {operation!r}')
            check_parity(plan.output)

    def _site_maps(self):
        result = {}
        for kind, offset in {'L': (0, 1), 'R': (1, 0), 'X': (0, 0), 'Z': (1, 1)}.items():
            for x in range(12):
                for y in range(6):
                    ox, oy = self.code.shift
                    result[kind, x, y] = self.patch.index_map[
                        (ox + 2 * x + offset[0], oy + 2 * y + offset[1])]
        return ({k: v for k, v in result.items() if k[0] in 'LR'},
                {k: v for k, v in result.items() if k[0] in 'XZ'})

    def _register_native(self, p1, p7):
        data, bb_checks = self._site_maps()
        native = build_native_measurement(p1, p7, data_index=data,
                                          bb_check_indices=bb_checks, ancilla_start=288)
        self.system.register_coupler(
            _BBNativeCoupler(), patch_names=['bb'], name=f'lpu_{p1}{p7}',
            native=native, index_map=self.system.index_map,
        )
        if any(self.system.index_map[_aux_coord(q)] != q for q in native.all_lpu_qubits):
            raise RuntimeError('Unexpected LPU physical allocation.')
        self._natives[p1, p7] = native

    def _open_moment_qubits(self):
        """Qubits with a physical operation since the builder's last TICK."""
        qubits = set()
        for instruction in reversed(self.builder.circuit):
            if isinstance(instruction, stim.CircuitRepeatBlock) or instruction.name == 'TICK':
                break
            qubits.update(_physical_targets(instruction))
        return qubits

    def _standalone_se(self, rounds, *, noiseless=False):
        for _ in range(rounds):
            busy = self._open_moment_qubits()
            # A round opens by resetting its check qubits. Measurement and
            # initialization take one timestep each, so that reset must not
            # join a moment that already acts on those qubits: the readout
            # ending a shift or the previous round. It does share a moment
            # with operations on other qubits, such as the LPU edge readout.
            # An ideal round never extends a moment that is already open.
            if busy and (noiseless or busy & self._se_reset_qubits):
                self.builder.circuit.append('TICK')
            self.builder.apply_syndrome_extraction(self._se, rounds=1, noiseless=noiseless)

    def _fix_initial_syndrome_frame(self):
        """Choose the +1 code sector assumed by the paper's logical maps.

        Product-state preparation plus syndrome extraction gives known but
        random signs for half the checks. A physical shift represents its
        logical quotient only up to those checks. Fix their initial signs
        using pure-error Pauli feedback, preserving all prepared logical
        eigenvalues. This is preparation-frame bookkeeping, not decoding each
        noisy round or replacing automatic evaluation observables.
        """
        from lightstim.utils.subsystem_algebra import independent_row_indices
        from lightstim.qec_code.surface_code.rotated.ppm.lowering import record_parity
        data = sorted(self.patch.data_indices)
        compact = {q: i for i, q in enumerate(data)}
        checks = []
        rows = []
        for record in self.patch.stabilizers:
            p = stim.PauliString(len(data))
            for q, letter in record['pauli'].items():
                p[compact[q]] = letter
            checks.append(p)
            x, z = p.to_numpy()
            rows.append(np.concatenate((x, z)))
        independent = independent_row_indices(np.asarray(rows, dtype=np.uint8))
        independent_checks = [checks[i] for i in independent]
        logicals = []
        for record in self.patch.logical_ops:
            if record['type'] == self.initial_states:
                p = stim.PauliString(len(data))
                for q, letter in record['pauli'].items():
                    p[compact[q]] = letter
                logicals.append(p)
        encoding = stim.Tableau.from_stabilizers(independent_checks + logicals)
        for i, check in enumerate(independent_checks):
            vector = np.zeros(2 * self.system.num_qubits, dtype=np.uint8)
            for j in check.pauli_indices():
                letter = 'IXYZ'[check[j]]
                vector[data[j]] = letter in 'XY'
                vector[self.system.num_qubits + data[j]] = letter in 'ZY'
            records = record_parity(self.tracker, vector)
            if records is None:
                raise RuntimeError(f'Initial stabilizer {i} sign was not established; tracker S={self.tracker.stabilizers.count} L={self.tracker.logicals.count}, check={check}.')
            correction = encoding.x_output(i)
            self.builder.apply_pauli_feedback(
                {data[j]: 'IXYZ'[correction[j]] for j in correction.pauli_indices()}, records)

    def _logical_support(self, letters):
        result = stim.PauliString(self.system.num_qubits)
        xs = [op for op in self.patch.logical_ops if op['type'] == 'X']
        zs = [op for op in self.patch.logical_ops if op['type'] == 'Z']
        for i, p in enumerate(letters):
            for ops, use in ((xs, p in 'XY'), (zs, p in 'ZY')):
                if use:
                    factor = stim.PauliString(self.system.num_qubits)
                    for q, letter in ops[i]['pauli'].items():
                        factor[q] = letter
                    result *= factor
        return {q: 'IXYZ'[result[q]] for q in result.pauli_indices()}

    def _resolve(self, parity):
        records, constant = set(), bool(parity.constant)
        for key in parity.keys:
            indices, bit = self._records[key]
            records.symmetric_difference_update(indices)
            constant ^= bit
        return tuple(sorted(records)), constant

    def _shift(self, x, y):
        mapping = self.system.local_to_global_map['bb']
        for local_recipe in decompose_logical_shift(self.code, x, y):
            recipe = local_recipe.remap(mapping)
            # Check qubits are zero targets for the first transfer. The
            # previous QEC round read them; preparation is an explicit phase.
            self.builder.circuit.append('TICK')
            self.builder.initialize({q: 'Z' for _, q in recipe.first_pairs}, self.system.num_qubits)
            for transfer_index, pairs in enumerate((recipe.first_pairs, recipe.second_pairs)):
                unitary = stim.Circuit()
                unitary.append('CX', [q for s, t in pairs for q in (s, t)])
                unitary.append('TICK')
                unitary.append('CX', [q for s, t in pairs for q in (t, s)])
                self.builder.apply_unitary_block(unitary)
                sources = sorted(s for s, _ in pairs)
                start = self.tracker.total_measurements
                if transfer_index == 0:
                    self.builder.apply_mid_data_readout({q: 'Z' for q in sources})
                    # The second transfer moves data onto these qubits
                    # without a reset.
                    self._reused_records.update(range(start, start + len(sources)))
                else:
                    self.builder.circuit.append('TICK')
                    readout = stim.Circuit()
                    readout.append('M', sources)
                    # Retain the transported data state. These syndrome sources
                    # are measured during a shift, not an experiment boundary.
                    # The readout is a timestep of its own: the extraction
                    # round below resets the same qubits in the next moment.
                    self.builder.circuit.append('M', sources)
                    n = self.tracker.num_qubits
                    rows = np.zeros((len(sources), 2 * n), dtype=np.uint8)
                    for j, q in enumerate(sources):
                        rows[j, n + q] = 1
                    self.tracker.process_mid_measurement(
                        circuit=self.builder.circuit,
                        forward_symplectic_matrix=np.eye(2 * n, dtype=np.uint8),
                        back_propagated_paulis=rows,
                        reset_paulis=None,
                        measurement_qubit_indices=sources,
                        measurement_bases=['Z'] * len(sources),
                        measurement_coords=[self.system.qubit_coords[q] for q in sources],
                        discarded_measurement_qubit_indices=set(),
                        circuit_chunk=readout,
                    )
                    self.system.active_qubit_indices.difference_update(sources)
                for i, q in enumerate(sources):
                    self.builder.apply_pauli_feedback({q: 'X'}, (start + i,))
            self.system.active_qubit_indices.update(self.patch.data_indices)
            self._standalone_se(1)

    def _measure(self, p1, p7):
        native = self._natives[p1, p7]
        name = f'lpu_{p1}{p7}'
        self.builder.activate_coupler(name)
        self.builder.circuit.append('TICK')
        self.builder.initialize({q: 'Z' for q in native.edge_qubits}, self.system.num_qubits)
        for _ in range(self.rounds):
            self.builder.circuit.append('TICK')
            result = apply_native_round(self, native)

        self.builder.deactivate_coupler(name)
        start_edge = self.tracker.total_measurements
        self.builder.apply_data_readout({q: 'Z' for q in native.edge_qubits},
                                        resolve_absorbed=False)
        for correction in native.frame_corrections:
            self.builder.apply_pauli_feedback(correction.pauli,
                (start_edge + i for i in correction.edge_result_indices))
        self._standalone_se(1)
        return result, native.outcome_sign < 0

    # Seams of BBPPMReferenceExperiment. A plain experiment has no qubit
    # beyond the module and its LPU, and nothing between its boundary rounds
    # and the protocol.
    def _allocate_reference(self):
        pass

    def _boundary_bases(self, basis):
        return {q: basis for q in self.patch.data_indices}

    def _after_preparation(self):
        pass

    def _before_readout(self):
        pass

    def build(self):
        """Rebuild from specifications; return a tracked (optionally noisy) circuit."""
        self.basis_blocks = {}
        # Records of the readouts after which a qubit is used again without
        # a reset; the timestep check holds the circuit against them.
        self._reused_records = set()
        self.system = QECSystem()
        self.patch = self.system.add_patch(self.code, name='bb')
        self._natives = {}
        pairs = sorted({(op.p1, op.p7) for plan in self.plans for op in plan.operations
                        if isinstance(op, Measure)})
        for p1, p7 in pairs:
            self._register_native(p1, p7)
        self._se = BBCodeExtractionBlock(self.system).circuit
        # The first moment of a round resets its check qubits.
        self._se_reset_qubits = set()
        for instruction in self._se:
            if instruction.name == 'TICK':
                break
            self._se_reset_qubits.update(_physical_targets(instruction))
        self.physical_num_qubits = self.system.num_qubits
        self._allocate_reference()
        self.tracker = SyndromeTracker(self.system.num_qubits,
            expected_num_logicals=self.system.num_logicals, logical_tracking=self.logical_tracking)
        self.builder = BBFrameAdapter(CircuitBuilder(self.tracker, self.system))
        self.system.register_tracker(self.tracker)
        self.system.register_builder(self.builder)
        self.builder.write_coordinates()
        self.builder.initialize(self._boundary_bases(self.initial_states),
                                self.system.num_qubits, noiseless=self.noiseless_boundaries)
        self._standalone_se(self.rounds_init, noiseless=self.noiseless_boundaries)
        self._fix_initial_syndrome_frame()
        self._after_preparation()
        self._records = {}
        self.ppm_outcomes = {}
        for i, (step, plan) in enumerate(zip(self.ppm_sequence, self.plans)):
            self._standalone_se(self.idle_rounds)
            for operation in plan.operations:
                if isinstance(operation, Shift):
                    self._shift(operation.x, operation.y)
                elif isinstance(operation, Measure):
                    self._records[operation.key] = self._measure(operation.p1, operation.p7)
                elif isinstance(operation, PauliFrameUpdate):
                    records, invert = self._resolve(operation.parity)
                    self.builder.apply_pauli_feedback(self._logical_support(operation.pauli),
                                                      records, invert=invert)
                else:
                    raise TypeError(f'Unknown operation {operation!r}')
            records, bit = self._resolve(plan.output)
            records, bit = self.builder.effective_parity(records, bit)
            self.ppm_outcomes[i] = BBPPMOutcome(i, step.targets, records, bit)
        self._standalone_se(self.rounds_final, noiseless=self.noiseless_boundaries)
        self._before_readout()
        self.builder.apply_data_readout(self._boundary_bases(self.final_measure_states),
                                        noiseless=self.noiseless_boundaries)
        circuit = finalize_native_basis(self.builder.finalize(), self.basis_blocks)
        check_one_operation_per_timestep(circuit, self._reused_records)
        for i, old in self.ppm_outcomes.items():
            records, bit = rewrite_parity(old.records, old.constant, self.basis_blocks)
            self.ppm_outcomes[i] = BBPPMOutcome(old.step, old.targets, records, bit)
        self._clean = circuit
        if self.noise_params is not None:
            return self.build_noisy_circuit(self.noise_params)
        return circuit.copy()

    def build_noisy_circuit(self, noise_params, noise_model=None):
        """Apply LightStim noise to the clean circuit that ``build()`` returns.

        Use this method after ``build()`` when sweeping noise points.
        ``noise_model`` replaces the model given at construction. The noise of
        ``circuit_level_with_idling`` is that of ``inject_noise``: idle
        locations follow from the physical operations of that circuit alone,
        moment by moment, and the error of a readout whose qubit is used again
        without a reset is an outcome flip. Without such a readout, injecting
        the same model into the circuit directly gives the same result. The
        other models are injected as LightStim defines them.
        Automatic observables have already been exported and mapped, so this
        method must not ask the tracker to export virtual record IDs again.
        """
        noise_model = _known_noise_model(self.noise_model if noise_model is None else noise_model)
        if self._clean is None:
            raise RuntimeError('Call build() before adding noise.')
        if noise_model == 'circuit_level_with_idling':
            return inject_noise(self._clean, noise_params, self.physical_num_qubits)
        # Data qubits of the deformed code, so with the LPU edge qubits, but without the ideal reference qubits.
        data_qubits = sorted(self.system.index_map[coord] for coord in self.system.data_coords)
        injector = getattr(NoiseInjector, f'from_{noise_model}')(
            noise_params, [q for q in data_qubits if q < self.physical_num_qubits])
        return injector.inject_noise(self._clean)


_REFERENCE_COORDS = tuple((200.0 + j, 200.0) for j in range(12))


class _ReferencePatch(QECPatch):
    """Twelve bare qubits: no checks, single-qubit logical X and Z."""

    def _process_params(self):
        pass

    def build(self):
        for coord in _REFERENCE_COORDS:
            self.add_qubit(*coord, role='data')
        for basis in 'XZ':
            for coord in _REFERENCE_COORDS:
                self.create_stim_logical({coord: basis}, basis)
        self.num_logicals = len(_REFERENCE_COORDS)


def _record_mask(records):
    mask = 0
    for record in records:
        mask ^= 1 << record
    return mask


def _reduce(mask, pivots):
    """Reduce a record mask modulo the rows kept under their highest record.

    Each row carries a label; return the remainder and the XOR of the labels
    of the rows that were used.
    """
    used = 0
    while mask and mask.bit_length() in pivots:
        row, label = pivots[mask.bit_length()]
        mask, used = mask ^ row, used ^ label
    return mask, used


class BBPPMReferenceExperiment(BBPPMExperiment):
    """Score the reported bit of one PPM against an independent reference.

    A plain experiment cannot score a PPM that anticommutes with the prepared
    state: its outcome is random, so a readout error repeated in every
    extraction round changes the reported bit without a detection event or
    an observable flip. Here every logical qubit starts in a Bell pair with
    one of twelve reference qubits (Tour de gross, App. A.7), and the
    reference partner of the target is measured before the noisy protocol.
    The Bell checks become automatic observables, and the tracker's
    logical-history observables contain the reported bit XOR
    ``reference_outcomes[0]``: as one of them for a native measurement, as
    the XOR of several for some compiled plans. ``build()`` identifies them,
    records them in ``logical_checks`` and raises if the reported bit is not
    scored.

    The reference qubits follow the physical ones (indices 378..389). They
    are ideal: entangler, reference measurement and both boundaries are
    noiseless, and no idle noise reaches them, so the noise is that of the
    plain experiment. Only the first PPM could be referenced this way, hence
    a single-PPM sequence.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if len(self.ppm_sequence) != 1:
            raise ValueError('The reference benchmark takes exactly one PPM; later outcomes '
                             'of a sequence would have no reference and stay unscored.')
        if not self.noiseless_boundaries:
            raise ValueError('The reference benchmark needs noiseless boundaries.')
        if self.final_measure_states != self.initial_states:
            raise ValueError('The Bell checks are read out in the preparation basis.')
        self.reference_outcomes = {}
        self.logical_checks = None

    def _allocate_reference(self):
        self.system.add_patch(_ReferencePatch(), name='reference')
        self.reference_qubits = [self.system.index_map[coord] for coord in _REFERENCE_COORDS]
        if self.reference_qubits != list(range(self.physical_num_qubits, self.system.num_qubits)):
            raise RuntimeError('Unexpected reference qubit allocation.')

    def _boundary_bases(self, basis):
        conjugate = 'Z' if basis == 'X' else 'X'
        return {**super()._boundary_bases(basis),
                **{r: conjugate for r in self.reference_qubits}}

    def _apply_ideal(self, gates):
        """Apply noiseless gates in order, as moments with one gate per qubit."""
        depth, moments = {}, []
        for name, qubits in gates:
            moment = max(depth.get(q, 0) for q in qubits)
            if moment == len(moments):
                moments.append(stim.Circuit())
            moments[moment].append(name, qubits)
            depth.update((q, moment + 1) for q in qubits)
        block = stim.Circuit()
        for moment in moments:
            # apply_unitary_block would tag a TICK inside a noiseless block
            # and update the tracker once per moment; emit the moments here.
            self.builder.circuit.append('TICK')
            for gate in moment:
                self.builder.circuit.append(gate.name, gate.targets_copy(), tag='noiseless')
            block += moment
        if moments:
            self.tracker.process_unitary_block(block)

    def _entangle(self):
        """Encode or decode the twelve logical Bell pairs; the map is its own inverse.

        X preparation: CX from the support of logical Z_j onto reference j,
        which starts in |0>. Z preparation: CX from reference j, in |+>, onto
        the support of logical X_j. Each check overlaps each logical operator
        on an even number of qubits, so the code space is preserved, and
        X_j X_ref_j = Z_j Z_ref_j = +1 afterwards.
        """
        kind = 'Z' if self.initial_states == 'X' else 'X'
        logicals = [op['pauli'] for op in self.patch.logical_ops if op['type'] == kind]
        if any(set(pauli.values()) != {kind} for pauli in logicals):
            raise RuntimeError('The Bell entangler needs CSS logical operators.')
        self._apply_ideal(('CX', (q, r) if kind == 'Z' else (r, q))
                          for r, pauli in zip(self.reference_qubits, logicals) for q in sorted(pauli))

    def _after_preparation(self):
        self._entangle()
        targets = self.ppm_sequence[0].targets
        references = [self.reference_qubits[q - 1] for q, _ in targets]
        head = references[0]
        # Rotate every factor to Z and fold the product onto one reference.
        to_z = [({'X': 'H', 'Y': 'H_YZ'}[letter], (r,))
                for r, (_, letter) in zip(references, targets) if letter != 'Z']
        fold = [('CX', (r, head)) for r in references[1:]]
        self._apply_ideal(to_z + fold)
        record = self.tracker.total_measurements
        self.builder.apply_mid_data_readout({head: 'Z'}, noiseless=True)
        self.system.active_qubit_indices.add(head)  # measured, not discarded
        self._reused_records.add(record)
        self._apply_ideal(fold[::-1] + to_z)
        # On a Bell pair X X = Z Z = +1 and Y Y = -1: the partner of a logical
        # Pauli product is the same product on the references, with one sign
        # per Y factor.
        records, bit = self.builder.effective_parity(
            (record,), sum(letter == 'Y' for _, letter in targets) % 2 == 1)
        self.reference_outcomes = {0: BBPPMOutcome(0, targets, records, bit)}
        if self.idle_rounds:
            # An idle round opens with a noisy reset of the check qubits, which
            # must not extend the ideal moment that ends this block.
            self.builder.circuit.append('TICK')

    def _before_readout(self):
        self._entangle()

    def build(self):
        """Build as the plain experiment, then verify how the outcome is scored."""
        circuit = super().build()
        old = self.reference_outcomes[0]
        self.reference_outcomes[0] = BBPPMOutcome(old.step, old.targets, *rewrite_parity(
            old.records, old.constant, self.basis_blocks))
        self.logical_checks = self._verify_logical_checks()
        return circuit

    def _verify_logical_checks(self):
        """Return the scoring facts of the clean circuit; raise if the outcome is unscored.

        ``outcome_observables`` are the logical-history observables whose XOR
        equals the reported bit XOR the reference bit up to detectors: one
        for a plan with a single native measurement, possibly several for a
        compiled plan, whose result can combine native outcomes.
        ``outcome_mask`` is the observable flip pattern of one LPU vertex
        readout that is wrong in every extraction round, the timelike error
        that no detector sees. It is the same for every vertex check and is
        defined for a plan with a single native measurement, else None.
        """
        detectors, observables, history, cursor = [], {}, set(), 0
        for instruction in self._clean.flattened():
            if instruction.name in ('DETECTOR', 'OBSERVABLE_INCLUDE'):
                mask = _record_mask(cursor + t.value for t in instruction.targets_copy())
                if instruction.name == 'DETECTOR':
                    detectors.append(mask)
                else:
                    index = int(instruction.gate_args_copy()[0])
                    observables[index] = observables.get(index, 0) ^ mask
                    if instruction.tag == LOGICAL_HISTORY_TAG:
                        history.add(index)
            cursor += instruction.num_measurements
        observables = [observables.get(k, 0) for k in range(self._clean.num_observables)]
        # Eliminate over the detectors, then over the logical-history
        # observables. A row's label tells which of those observables it holds.
        pivots = {}
        for label, row in [(0, detector) for detector in detectors] + [
                (1 << k, observables[k]) for k in sorted(history)]:
            rest, used = _reduce(row, pivots)
            if rest:
                pivots[rest.bit_length()] = rest, label ^ used
            elif label:
                raise RuntimeError('The logical-history observables depend on each other '
                                   'modulo detectors.')
        reported, reference = self.ppm_outcomes[0], self.reference_outcomes[0]
        rest, used = _reduce(_record_mask(reported.records) ^ _record_mask(reference.records), pivots)
        outcome = [k for k in sorted(history) if used >> k & 1]
        if rest or not outcome:
            raise RuntimeError('The reported bit XOR the reference bit is not a combination of '
                               f'the logical-history observables {sorted(history)} modulo detectors.')
        # The relation is deterministic, so one noiseless sample fixes its sign.
        sample = self._clean.reference_sample()
        if reported.evaluate(sample) != reference.evaluate(sample):
            raise RuntimeError('Reported and reference bits differ without noise.')
        outcome_mask = None
        measures = [op for op in self.plans[0].operations if isinstance(op, Measure)]
        if len(measures) == 1:
            native = self._natives[measures[0].p1, measures[0].p7]
            patterns = set()
            for position in native.outcome_parity:
                flips = _record_mask(block['base'] + position for block in self.basis_blocks.values())
                if any((detector & flips).bit_count() % 2 for detector in detectors):
                    raise RuntimeError('A vertex readout flipped in every round fires a detector.')
                patterns.add(tuple((observable & flips).bit_count() % 2
                                   for observable in observables))
            if len(patterns) != 1 or len(outcome) != 1 or not next(iter(patterns))[outcome[0]]:
                raise RuntimeError('A vertex readout flipped in every round must flip the one '
                                   'outcome observable, identically for every vertex check.')
            outcome_mask = list(patterns.pop())
        return {'num_observables': len(observables),
                'outcome_observables': outcome, 'outcome_mask': outcome_mask}

    def vertex_check_qubits(self):
        """LPU check qubits whose readout parity is the reported bit.

        Defined after ``build()`` for a plan with a single native measurement,
        like ``outcome_mask``: a readout error on one of these qubits in every
        extraction round is the timelike error which that mask describes.
        """
        measure, = (op for op in self.plans[0].operations if isinstance(op, Measure))
        native = self._natives[measure.p1, measure.p7]
        return [native.syndrome_qubits[i] for i in native.outcome_parity]

    def build_noisy_circuit(self, noise_params, noise_model=None):
        """Apply noise as for the plain experiment; raise if any reaches a reference qubit.

        Idle noise goes to the physical qubits only. Injecting the model into
        the clean circuit over all of its qubits would let the references idle.
        """
        noisy = super().build_noisy_circuit(noise_params, noise_model)
        for instruction in noisy.flattened():
            if instruction.tag != 'noiseless' and instruction.name != 'QUBIT_COORDS' and any(
                    t.is_qubit_target and t.value >= self.physical_num_qubits
                    for t in instruction.targets_copy()):
                raise RuntimeError(f'{instruction.name} reaches a reference qubit.')
        return noisy
