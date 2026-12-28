"""Idle noise of BB PPM circuits follows from physical operations, moment by moment.

Every test here inspects the noisy circuit. A TICK-delimited moment is one
timestep: gates, initializations and measurements take one each, a qubit
without an operation in a moment idles, and a Pauli correction tracked in
software takes none (Tour de gross, arXiv:2506.03094, Sec. 2.2 and App. A.4).
A measurement fails by reporting the wrong outcome (Sec. 2.6).
"""
import contextlib
import io
from collections import Counter
from functools import lru_cache

import numpy as np
import pytest
import stim

from benchmarks.logical_ops import bb_ppm_runner as runner
from lightstim.noise.config import NoiseConfig
from lightstim.noise.injector import NoiseInjector
from lightstim.protocols.bb_ppm import BBPPMExperiment, BBPPMStep
from lightstim.qec_code.BB_code.ppm.experiment import check_one_operation_per_timestep, inject_noise
from lightstim.qec_code.BB_code.ppm.lowering import Shift
from lightstim.qec_code.BB_code.ppm.shift import decompose_logical_shift
from tests.conftest import importorskip_safe

# Distinct rates identify the idle channel. With one uniform p it cannot be
# told apart from the DEPOLARIZE1 that follows a single-qubit gate.
RATES = dict(p_idle=1e-3, p_1q=2e-3, p_2q=3e-3, p_meas=4e-3, p_reset=5e-3)

CASES = {
    'y1-ten-rounds': ([[(1, 'Y')]], dict(rounds=10, initial_states='X', final_measure_states='X')),
    'x2-one-round': ([[(2, 'X')]], dict(rounds=1, initial_states='X', final_measure_states='X')),
    # Three rounds: the campaign's Relay adapter cannot represent the readout errors of a single one.
    'x2-three-rounds': ([[(2, 'X')]], dict(rounds=3, initial_states='X', final_measure_states='X')),
    'y1-one-round': ([[(1, 'Y')]], dict(rounds=1, initial_states='X', final_measure_states='X')),
    'half-lpu-r': ([[(7, 'X')]], dict(rounds=1, initial_states='X')),
    'two-step-idle-round': ([[(1, 'Z')], [(1, 'X')]], dict(rounds=1, initial_states='Z', idle_rounds=1)),
    'two-recipe-shift': ([[(5, 'Z')]], dict(rounds=1, initial_states='Z', rounds_init=2, rounds_final=2)),
    'noisy-boundaries': ([[(2, 'X')]], dict(rounds=1, initial_states='X', final_measure_states='Z',
                                            noiseless_boundaries=False, idle_rounds=1)),
    'general-ppm': ([[(2, 'X'), (8, 'X')]], dict(rounds=1, initial_states='Z')),
}


@lru_cache(maxsize=None)
def _case(name):
    """Build once per session; several tests read the same noisy circuit."""
    sequence, kwargs = CASES[name]
    experiment = BBPPMExperiment(None, [BBPPMStep(tuple(step)) for step in sequence], **kwargs)
    with contextlib.redirect_stdout(io.StringIO()):
        clean = experiment.build()
    noisy = experiment.build_noisy_circuit(NoiseConfig(**RATES))
    assert noisy.without_noise() == clean
    return experiment, noisy


def _moments(noisy):
    """Per moment: operation kinds, idle channels and readout errors per qubit, and whether it is noisy.

    A readout error is a Pauli flip before the measurement (``flip_before``)
    or a flip of the reported outcome alone (``outcome_flip``).
    """
    def empty():
        return dict(ops={}, idle=Counter(), noisy=False, noise=0, flip_before=set(), outcome_flip=set())

    moments = [empty()]
    for instruction in noisy.flattened():
        name, data = instruction.name, stim.gate_data(instruction.name)
        qubits = [target.value for target in instruction.targets_copy() if target.is_qubit_target]
        if name == 'TICK':
            moments.append(empty())
        elif data.is_unitary or data.is_reset or data.produces_measurements:
            # A measure-reset instruction would count as both operations.
            kinds = ['M'] * data.produces_measurements + ['R'] * data.is_reset or [name]
            for q in qubits:
                moments[-1]['ops'].setdefault(q, []).extend(kinds)
            moments[-1]['noisy'] |= instruction.tag != 'noiseless'
            if instruction.gate_args_copy():
                assert data.produces_measurements and instruction.gate_args_copy() == [RATES['p_meas']]
                moments[-1]['outcome_flip'].update(qubits)
        elif data.is_noisy_gate:
            moments[-1]['noise'] += 1
            if name == 'DEPOLARIZE1' and instruction.gate_args_copy() == [RATES['p_idle']]:
                moments[-1]['idle'].update(qubits)
            if name in ('X_ERROR', 'Z_ERROR') and instruction.gate_args_copy() == [RATES['p_meas']]:
                moments[-1]['flip_before'].update(qubits)
    return moments


def _roles(experiment):
    """BB data and BB check qubits."""
    data, checks = (set(sites.values()) for sites in experiment._site_maps())
    return data, checks


@pytest.mark.parametrize('name,mode', [('y1-ten-rounds', ('Y', 'I')), ('x2-one-round', ('X', 'I'))],
                         ids=['y1-ten-rounds', 'x2-one-round'])
def test_gaugeout_moment_idles_every_data_qubit(name, mode):
    """The corrections of the LPU edge readout are software; they mask no idle location."""
    experiment, noisy = _case(name)
    native = experiment._natives[mode]
    data, _ = _roles(experiment)
    [moment] = [moment for moment in _moments(noisy)
                if all(moment['ops'].get(q) == ['M'] for q in native.edge_qubits)]
    corrected = {q for correction in native.frame_corrections for q in correction.pauli}
    assert corrected & data
    # No data qubit has an operation while the edges are read out, so all idle.
    assert not data & set(moment['ops'])
    assert not sorted(q for q in data if moment['idle'][q] != 1)


def test_shift_readout_and_check_reset_take_one_timestep_each():
    experiment, noisy = _case('x2-one-round')
    data, checks = _roles(experiment)
    moments = _moments(noisy)
    for m, moment in enumerate(moments):
        assert not [q for q, kinds in moment['ops'].items() if {'M', 'R'} <= set(kinds)], \
            f'moment {m} measures and resets the same qubit'
    # A basic shift ends with the readout of the vacated check qubits, right
    # after the second CX layer of its last swap.
    readouts = [m for m in range(1, len(moments))
                if all(moments[m]['ops'].get(q) == ['M'] for q in checks)
                and all(moments[m - 1]['ops'].get(q) == ['CX'] for q in data | checks)]
    assert len(readouts) == 2
    others = Counter(set(range(noisy.num_qubits)) - checks)
    for m in readouts:
        assert all(moments[m + 1]['ops'].get(q) == ['R'] for q in checks)
        for boundary in moments[m], moments[m + 1]:
            # Every other qubit, the transported data included, waits through
            # the readout and through the reset: one idle channel in each.
            assert set(boundary['ops']) == checks
            assert boundary['idle'] == others


@pytest.mark.parametrize('name', [
    'y1-ten-rounds', 'x2-one-round', 'half-lpu-r', 'two-step-idle-round', 'two-recipe-shift',
    'noisy-boundaries', pytest.param('general-ppm', marks=pytest.mark.slow)])
def test_every_unoperated_qubit_idles_once_per_noisy_moment(name):
    _, noisy = _case(name)
    assert all(instruction.name != 'I' for instruction in noisy.flattened())
    universe = set(range(noisy.num_qubits))
    for m, moment in enumerate(_moments(noisy)):
        twice = sorted(q for q, kinds in moment['ops'].items() if len(kinds) > 1)
        assert not twice, f'moment {m}: two physical operations on qubits {twice[:5]}'
        if moment['noisy']:
            expected = Counter(universe - set(moment['ops']))
            assert moment['idle'] == expected, (
                f'moment {m}: idle channel differs from the unoperated qubits, '
                f'missing {sorted(expected - moment["idle"])[:5]}, '
                f'unexpected {sorted(moment["idle"] - expected)[:5]}')
        else:
            assert not moment['noise'], f'moment {m}: noise without a noisy operation'


def _basic_shifts(experiment):
    """Number of basic shifts, each two swap layers with a readout after either."""
    return sum(len(decompose_logical_shift(experiment.code, operation.x, operation.y))
               for plan in experiment.plans for operation in plan.operations
               if isinstance(operation, Shift))


def _outcome_flips(noisy):
    """Measurements whose error is a flip of the reported outcome: name, probability, qubits."""
    return [(instruction.name, instruction.gate_args_copy(),
             {target.value for target in instruction.targets_copy()})
            for instruction in noisy
            if stim.gate_data(instruction.name).produces_measurements and instruction.gate_args_copy()]


def _with_flips_before_readouts(noisy):
    """The same noise in LightStim's stock form: every readout error a flip before the measurement."""
    stock = stim.Circuit()
    for instruction in noisy:
        if stim.gate_data(instruction.name).produces_measurements and instruction.gate_args_copy():
            stock.append({'M': 'X_ERROR', 'MX': 'Z_ERROR'}[instruction.name],
                         instruction.targets_copy(), instruction.gate_args_copy())
            stock.append(instruction.name, instruction.targets_copy(), tag=instruction.tag)
        else:
            stock.append(instruction)
    return stock


ALL_CASES = [name if name != 'general-ppm' else pytest.param(name, marks=pytest.mark.slow)
             for name in CASES]


@pytest.mark.parametrize('name', ALL_CASES)
def test_noise_is_the_stock_model_except_for_the_error_of_a_reused_readout(name):
    experiment, noisy = _case(name)
    stock = NoiseInjector.from_circuit_level_with_idling(
        NoiseConfig(**RATES), list(range(experiment.physical_num_qubits))).inject_noise(noisy.without_noise())
    # Every other noise instruction stands where the stock model puts it,
    # the idle channels included.
    assert _with_flips_before_readouts(noisy) == stock
    # Each basic shift reads the 144 vacated data positions once and moves
    # data onto them again. Without a shift the circuit is the stock one.
    data, _ = _roles(experiment)
    flips = _outcome_flips(noisy)
    assert flips == [('M', [RATES['p_meas']], data)] * _basic_shifts(experiment)
    assert (noisy == stock) == (not flips)
    assert bool(flips) == (name in ('x2-one-round', 'x2-three-rounds', 'two-recipe-shift',
                                    'noisy-boundaries', 'general-ppm'))


@pytest.mark.parametrize('name', ALL_CASES)
def test_readout_error_is_an_outcome_flip_only_if_the_qubit_is_used_again_without_reset(name):
    _, noisy = _case(name)
    following = {}  # the next operation on each qubit
    for moment in reversed(_moments(noisy)):
        measured = {q for q, kinds in moment['ops'].items() if kinds == ['M']}
        reused = {q for q in measured if following.get(q, ['R']) != ['R']} if moment['noisy'] else set()
        assert moment['outcome_flip'] == reused
        # A flip before the measurement is the same fault where a reset, or nothing, follows.
        assert moment['flip_before'] == (measured - reused if moment['noisy'] else set())
        following.update(moment['ops'])


def test_reused_readout_stands_between_the_two_swap_layers_of_a_basic_shift():
    experiment, noisy = _case('x2-one-round')
    data, checks = _roles(experiment)
    moments = _moments(noisy)
    reused = [m for m, moment in enumerate(moments) if moment['outcome_flip']]
    assert len(reused) == 2
    for m in reused:
        assert moments[m]['outcome_flip'] == data == set(moments[m]['ops'])
        for swap in (m - 2, m - 1, m + 1, m + 2):
            assert all(moments[swap]['ops'].get(q) == ['CX'] for q in data | checks)
        # The readout that ends the shift is followed by a reset and keeps the stock form.
        assert moments[m + 3]['flip_before'] == checks == set(moments[m + 3]['ops'])
        assert not moments[m + 3]['outcome_flip']
        assert all(moments[m + 4]['ops'].get(q) == ['R'] for q in checks)


def test_built_shift_is_the_reference_transfer_with_one_operation_per_timestep():
    """BasicShiftRecipe.transfer_circuit is a functional reference; this is the schedule."""
    experiment, noisy = _case('x2-one-round')
    shift = next(operation for operation in experiment.plans[0].operations if isinstance(operation, Shift))
    recipe, = decompose_logical_shift(experiment.code, shift.x, shift.y)
    recipe = recipe.remap(experiment.system.local_to_global_map['bb'])

    def operation(instruction):
        """Name and target groups of a physical instruction; None for anything else."""
        targets, data = instruction.targets_copy(), stim.gate_data(instruction.name)
        if not (data.is_unitary or data.is_reset or data.produces_measurements) or any(
                target.is_measurement_record_target for target in targets):
            return None  # the reference writes the tracked corrections as record-controlled gates
        width = 2 if data.is_two_qubit_gate else 1
        return instruction.name, {tuple(target.value for target in targets[k:k + width])
                                  for k in range(0, len(targets), width)}

    reference = [operation(instruction) for instruction in recipe.transfer_circuit()]
    reference = [found for found in reference if found]
    assert [name for name, _ in reference] == ['R', 'CX', 'CX', 'M', 'CX', 'CX', 'M']
    built = [[]]
    for instruction in noisy.without_noise():
        if instruction.name == 'TICK':
            built.append([])
        elif operation(instruction):
            built[-1].append(operation(instruction))
    # The shift starts three moments before its first readout, with the
    # reset of the destinations, and takes seven moments.
    first = next(m for m, moment in enumerate(_moments(noisy)) if moment['outcome_flip'])
    assert built[first - 3:first + 4] == [[step] for step in reference]


def _signatures(model):
    """Detectors and observables of every mechanism of a detector error model."""
    return {(frozenset(target.val for target in error.targets_copy() if target.is_relative_detector_id()),
             frozenset(target.val for target in error.targets_copy() if target.is_logical_observable_id()))
            for error in model.flattened() if error.type == 'error'}


@pytest.mark.parametrize('basis,observable_flips', [('X', 0), ('Z', 175)])
def test_reused_readout_error_has_the_detectors_of_a_wrong_record(basis, observable_flips):
    """X2 with one round has 288 such readouts, 144 in each of its two basic shifts.

    A wrong record of one of them fires 2 detectors. A flip before the
    readout, LightStim's stock form, stays on the qubit that is used again:
    it fires 4 detectors, and after Z preparation 175 of the 288 flip an
    observable as well.
    """
    experiment = BBPPMExperiment(None, [BBPPMStep(((2, 'X'),))], rounds=1,
                                 initial_states=basis, final_measure_states=basis)
    with contextlib.redirect_stdout(io.StringIO()):
        clean = experiment.build()
    noisy = experiment.build_noisy_circuit(NoiseConfig(p_meas=1e-3))  # readout errors alone
    assert noisy.without_noise() == clean
    records, reused, cursor = [], [], 0
    for instruction in noisy:
        if stim.gate_data(instruction.name).produces_measurements and instruction.tag != 'noiseless':
            records += range(cursor, cursor + instruction.num_measurements)
            if instruction.gate_args_copy():
                reused += range(cursor, cursor + instruction.num_measurements)
        cursor += instruction.num_measurements
    assert len(reused) == 288

    sample = clean.compile_sampler(seed=0).sample(1)
    wrong = np.repeat(sample, len(records), axis=0)
    wrong[np.arange(len(records)), records] ^= True
    detectors, observables = clean.compile_m2d_converter().convert(
        measurements=wrong, separate_observables=True)
    outcome = {record: (frozenset(np.flatnonzero(d).tolist()), frozenset(np.flatnonzero(o).tolist()))
               for record, d, o in zip(records, detectors, observables)}
    # Every readout error of the circuit is a wrong record and nothing else.
    assert _signatures(noisy.detector_error_model()) == set(outcome.values()) - {(frozenset(), frozenset())}
    assert all(len(outcome[record][0]) == 2 and not outcome[record][1] for record in reused)
    assert len({outcome[record] for record in reused}) == 288

    state = _signatures(_with_flips_before_readouts(noisy).detector_error_model()) - set(outcome.values())
    assert len(state) == 288 and all(len(fired) == 4 for fired, _ in state)
    assert sum(bool(flipped) for _, flipped in state) == observable_flips


def test_inject_noise_decides_the_form_of_a_readout_error_target_by_target():
    # Qubit 0 is reset after its readout, qubit 1 is used again and qubit 2 is not.
    clean = stim.Circuit('R 0 1 2 3\nTICK\nM 0 1 2\nTICK\nR 0\nH 1\nTICK\nM 0 1 3')
    noisy = inject_noise(clean, NoiseConfig(p_meas=0.25), 4)
    assert noisy == stim.Circuit("""
        R 0 1 2 3
        TICK
        X_ERROR(0.25) 0
        M 0
        M(0.25) 1
        X_ERROR(0.25) 2
        M 2
        TICK
        R 0
        H 1
        TICK
        X_ERROR(0.25) 0 1 3
        M 0 1 3
    """)
    assert noisy.without_noise() == clean
    # An ideal readout stays ideal, whatever follows it.
    ideal = stim.Circuit('R[noiseless] 0\nTICK\nM[noiseless] 0\nTICK\nH[noiseless] 0\nTICK\nM[noiseless] 0')
    assert inject_noise(ideal, NoiseConfig(**RATES), 1) == ideal


@pytest.mark.parametrize('text,message', [
    ('R 0\nTICK\nREPEAT 2 {\n    H 0\n    TICK\n}\nM 0', 'inject_noise needs a circuit without REPEAT blocks'),
    ('R 0\nTICK\nM(0.01) 0', 'inject_noise needs a circuit without noise; this one already has noise instructions'),
    ('R 0\nX_ERROR(0.01) 0\nTICK\nM 0', 'inject_noise needs a circuit without noise; this one already has noise'),
    # The timestep check of build(), in which every reused readout counts as declared.
    ('R 0\nTICK\nM 0\nR 0\nTICK\nM 0',
     'passes check_one_operation_per_timestep.*Moment 1 holds two physical operations on 1 qubits'),
    ('R 0\nTICK\nH 0 1\nTICK\nM 0 1', 'passes check_one_operation_per_timestep.*1 qubits that were never reset'),
])
def test_inject_noise_takes_a_flat_clean_circuit(text, message):
    with pytest.raises(ValueError, match=message):
        inject_noise(stim.Circuit(text), NoiseConfig(**RATES), 1)


@pytest.mark.parametrize('name,outcome_flips', [('y1-one-round', 0), ('x2-three-rounds', 2)])
def test_campaign_circuit_is_the_experiment_noisy_circuit(name, outcome_flips, tmp_path):
    """Recorded sweeps are sampled by bb_ppm_runner, which must place the same noise."""
    importorskip_safe('relay_bp')
    experiment, noisy = _case(name)
    runner._prepare_point(noisy.without_noise(), tmp_path, p=1e-3, shots=2, seed=5,
                          point_index=0, batch_size=2, noise_qubits=experiment.physical_num_qubits)
    uniform = NoiseConfig(p_1q=1e-3, p_2q=1e-3, p_meas=1e-3, p_reset=1e-3, p_idle=1e-3)
    campaign = stim.Circuit.from_file(tmp_path / 'inputs/circuit.stim')
    assert campaign == experiment.build_noisy_circuit(uniform)
    # With a shift the two agree on a circuit that the stock injector does not give.
    data, _ = _roles(experiment)
    assert _outcome_flips(campaign) == [('M', [1e-3], data)] * outcome_flips


def test_noise_entry_point_of_the_builder_is_refused():
    """LightStim's usual call, builder.build_noisy_circuit, would use the construction buffer."""
    experiment, noisy = _case('y1-one-round')
    for model in ((), ('circuit_level',), ('circuit_level_with_idling',)):
        with pytest.raises(RuntimeError, match='construction buffer.*BBPPMExperiment.build_noisy_circuit'):
            experiment.builder.build_noisy_circuit(NoiseConfig(**RATES), *model)
    # The buffer is not the circuit that build() returns: the Bell readout of
    # the LPU round is one more timestep there, with a CX and a second reset
    # of a Bell check qubit that the physical circuit does not have.
    buffer = experiment.builder.circuit
    assert buffer.num_ticks == noisy.num_ticks + experiment.rounds
    closures = [instruction for instruction in buffer.flattened() if instruction.tag == 'bb_basis_closure']
    assert [instruction.name for instruction in closures] == ['CX'] * experiment.rounds
    assert all(instruction.tag != 'bb_basis_closure' for instruction in noisy.flattened())
    with pytest.raises(RuntimeError, match='two physical operations on 1 qubits'):
        check_one_operation_per_timestep(buffer)


def test_inject_noise_refuses_the_construction_buffer():
    """inject_noise runs the check of build(), so the buffer cannot get noise by hand either."""
    experiment, noisy = _case('y1-one-round')
    buffer = experiment.builder.circuit
    assert buffer.without_noise() == buffer
    with pytest.raises(ValueError, match='passes check_one_operation_per_timestep.*'
                                         'two physical operations on 1 qubits'):
        inject_noise(buffer, NoiseConfig(**RATES), experiment.physical_num_qubits)
    # The circuit that build() returns gets the noise of the experiment.
    assert inject_noise(noisy.without_noise(), NoiseConfig(**RATES), experiment.physical_num_qubits) == noisy


def _operations(moment):
    """Kinds of operation in a moment, sorted."""
    return sorted({kind for kinds in moment['ops'].values() for kind in kinds})


def _qubits_by_name(circuit):
    """Per moment, the qubits of each physical instruction name."""
    moments = [{}]
    for instruction in circuit.flattened():
        data = stim.gate_data(instruction.name)
        if instruction.name == 'TICK':
            moments.append({})
        elif data.is_unitary or data.is_reset or data.produces_measurements:
            moments[-1].setdefault(instruction.name, set()).update(
                target.value for target in instruction.targets_copy() if target.is_qubit_target)
    return moments


def test_documented_schedule_of_y1_and_of_a_basic_shift():
    """Timestep counts of docs/api/bb_ppm.md, "Schedule and noise compared with the paper"."""
    experiment, noisy = _case('y1-ten-rounds')
    data, checks = _roles(experiment)
    native = experiment._natives['Y', 'I']
    edges, lpu_checks = set(native.edge_qubits), set(native.syndrome_qubits)
    moments = _moments(noisy)
    noisy_moments = [m for m, moment in enumerate(moments) if moment['noisy']]
    assert (noisy.num_ticks, noisy_moments) == (165, list(range(12, 154)))
    # The 47 edge qubits are reset in a timestep of their own; the data qubits idle through it.
    assert moments[12]['ops'] == {q: ['R'] for q in edges} and len(edges) == 47
    assert data <= set(moments[12]['idle'])
    # Ten LPU rounds of 13 timesteps. Each of the 187 check qubits is reset in
    # the timestep before its first gate and read out in the one after its last
    # (App. A.5). Of its 959 idle locations in a round only 27 lie between its
    # reset and its readout, all between two of its gates; the others come
    # before the reset or after the readout.
    assert len(lpu_checks) == 187
    names = _qubits_by_name(noisy.without_noise())
    for start in range(13, 143, 13):
        reset, readout, union = {}, {}, {}
        for m in range(start, start + 13):
            for q, ops in moments[m]['ops'].items():
                if ops == ['R']:
                    reset[q] = m
                elif ops == ['M']:
                    readout[q] = m
            for name, qubits in names[m].items():
                union.setdefault(name, set()).update(qubits)
        assert set(reset) == set(readout) == lpu_checks
        # All in the X basis but the reset of 377, the Z-prepared partner of the Bell check.
        assert {name: union[name] for name in ('RX', 'R', 'MX')} == {
            'RX': lpu_checks - {377}, 'R': {377}, 'MX': lpu_checks}
        assert not any('H' in _operations(moments[m]) for m in range(start, start + 13))
        assert sum(moments[m]['idle'][q] for m in range(start, start + 13) for q in lpu_checks) == 959
        assert sum(moments[m]['idle'][q] for q in lpu_checks for m in range(reset[q] + 1, readout[q])) == 27
        # The 191 data and edge qubits have 1,096 gates in a round; a twelfth
        # timestep instead of a thirteenth would leave them 191 idle locations less.
        assert sum(moments[m]['idle'][q] for m in range(start, start + 13)
                   for q in data | edges) == 191 * 13 - 1096
    # The edge readout, then one noisy BB round of 11 timesteps with two
    # layers of 72 Hadamard gates; the readout shares its first timestep.
    assert moments[143]['ops'] == {**{q: ['M'] for q in edges}, **{q: ['R'] for q in checks}}
    assert [_operations(moments[m]) for m in range(144, 154)] == [['H']] + [['CX']] * 7 + [['H'], ['M']]
    assert [len(moments[m]['ops']) for m in (144, 152)] == [72, 72]

    # A basic shift: reset of the 144 check qubits, CX, CX, readout, CX, CX,
    # readout, then a BB round. 7 + 11 = 18 timesteps.
    experiment, noisy = _case('x2-one-round')
    data, checks = _roles(experiment)
    moments = _moments(noisy)
    for first in [m for m, moment in enumerate(moments) if moment['outcome_flip']]:
        assert moments[first - 3]['ops'] == {q: ['R'] for q in checks}
        assert [_operations(moments[m]) for m in range(first - 3, first + 15)] == (
            [['R'], ['CX'], ['CX'], ['M'], ['CX'], ['CX'], ['M']]
            + [['R'], ['H']] + [['CX']] * 7 + [['H'], ['M']])


def test_documented_fault_counts_of_y1():
    """Fault counts of docs/api/bb_ppm.md for Y1 with ten rounds, in faults of probability p/15."""
    experiment, noisy = _case('y1-ten-rounds')
    data, _ = _roles(experiment)
    native = experiment._natives['Y', 'I']
    edges, lpu_checks = set(native.edge_qubits), set(native.syndrome_qubits)
    kinds = {('DEPOLARIZE1', RATES['p_idle']): 'idle', ('DEPOLARIZE1', RATES['p_1q']): 'gate1',
             ('DEPOLARIZE2', RATES['p_2q']): 'gate2', ('X_ERROR', RATES['p_meas']): 'readout',
             ('Z_ERROR', RATES['p_meas']): 'readout', ('X_ERROR', RATES['p_reset']): 'reset',
             ('Z_ERROR', RATES['p_reset']): 'reset'}

    def faults(keep, rate=1e-8):
        """All faults among the noise that keep(moment, kind, qubit) selects, and those with an effect.

        Every selected channel gets one tiny rate, so the detector error
        model holds the faults that flip a detector or an observable.
        """
        circuit, moment, live, count = stim.Circuit(), 0, set(), 0
        for instruction in noisy:
            gate = stim.gate_data(instruction.name)
            targets = instruction.targets_copy()
            if gate.is_noisy_gate and not gate.produces_measurements:
                kind = kinds[instruction.name, instruction.gate_args_copy()[0]]
                width = 2 if instruction.name == 'DEPOLARIZE2' else 1
                kept = [target for k in range(0, len(targets), width)
                        if any(keep(moment, kind, t.value, t.value in live) for t in targets[k:k + width])
                        for target in targets[k:k + width]]
                count += 15 * len(kept) // width
                if kept:
                    circuit.append(instruction.name, kept, rate)
                continue
            circuit.append(instruction)
            moment += instruction.name == 'TICK'
            if gate.is_reset:
                live.update(target.value for target in targets)
            elif gate.produces_measurements:
                live.difference_update(target.value for target in targets)
        model = circuit.detector_error_model()
        return count, round(sum(error.args_copy()[0] for error in model.flattened()
                                if error.type == 'error') * 15 / rate)

    assert faults(lambda moment, kind, qubit, live: True) == (627630, 462212)
    assert 462212 / 400117 == pytest.approx(1.155, abs=5e-4)  # N of the paper's Table 6
    # Idle noise of the check qubits in the ten LPU rounds: with a late reset and
    # an early readout only the idle locations between two gates have an effect.
    moments = _moments(noisy)
    gates = {(start, q): [m for m in range(start, start + 13)
                          if moments[m]['ops'].get(q) not in (None, ['R'], ['M'])]
             for start in range(13, 143, 13) for q in lpu_checks}

    def between_gates(moment, qubit):
        start = 13 + (moment - 13) // 13 * 13
        return min(gates[start, qubit]) < moment < max(gates[start, qubit])

    assert faults(lambda moment, kind, qubit, live: kind == 'idle' and 13 <= moment <= 142
                  and qubit in lpu_checks and between_gates(moment, qubit)) == (15 * 27 * 10, 3915)
    assert faults(lambda moment, kind, qubit, live:
                  kind == 'idle' and 13 <= moment <= 142 and qubit in lpu_checks) == (143850, 3915)
    # The noisy round after the measurement, without the edge readout itself.
    assert faults(lambda moment, kind, qubit, live:
                  moment >= 143 and not (kind == 'readout' and qubit in edges)) == (48705, 32112)
    # The data qubits in the timestep of the edge reset.
    assert faults(lambda moment, kind, qubit, live:
                  moment == 12 and kind == 'idle' and qubit in data) == (2160, 2160)
    # The thirteenth timestep of a round: at most 15 faults for each of 191 idle locations.
    assert 462212 - 32112 - 2160 - 15 * 191 * 10 == 399290
    assert 399290 / 400117 == pytest.approx(0.998, abs=5e-4)
    # With a noisy return cycle in the paper, the round after the measurement stays.
    assert 399290 + 32112 == 431402
    assert 431402 / 400117 == pytest.approx(1.078, abs=5e-4)
    # Idle noise on a qubit before its reset or after its readout, none with an effect:
    # the 9,320 idle locations that the check qubits of the LPU rounds no longer
    # spend waiting, and 1,130 on qubits that are not in use.
    assert faults(lambda moment, kind, qubit, live: kind == 'idle' and not live) == (15 * (9320 + 1130), 0)
    assert faults(lambda moment, kind, qubit, live: kind == 'idle')[0] == 15 * 25742


def test_frame_feedback_is_tracked_without_an_instruction():
    experiment = BBPPMExperiment(None, [])
    with contextlib.redirect_stdout(io.StringIO()):
        experiment.build()
    builder, q = experiment.builder, min(experiment.patch.data_indices)
    circuit, frame = builder.circuit.copy(), builder.frame.x[q]
    builder.apply_pauli_feedback({q: 'X'}, (0,))
    assert builder.circuit == circuit
    assert builder.frame.x[q] != frame


@pytest.mark.parametrize('text,message', [
    pytest.param('R 0 1\nTICK\nM 0\nR 0\nTICK\nM 0 1', 'two physical operations',
                 id='readout-then-reset'),
    pytest.param('R 0 1 2\nTICK\nCX 0 1 1 2\nTICK\nM 0 1 2', 'two physical operations',
                 id='two-gates-in-one-instruction'),
    pytest.param('R 0\nTICK\nREPEAT 2 {\n    M 0\n    R 0\n    TICK\n}\nM 0', 'two physical operations',
                 id='inside-repeat-block'),
    pytest.param('R 0 1\nTICK\nMR 0\nH 1\nTICK\nM 0 1', 'measures and resets with one MR',
                 id='measure-reset-instruction'),
    pytest.param('R 0 1\nTICK\nI[noiseless] 0\nH 1\nTICK\nM 0 1', 'identity gate',
                 id='frame-marker'),
    pytest.param('R 0 1\nTICK\nII 0 1\nTICK\nM 0 1', 'identity gate',
                 id='two-qubit-identity'),
    pytest.param('R 0 1\nTICK\nM[noiseless] 0\nH 1\nTICK\nM 1', 'mixes noiseless and noisy',
                 id='ideal-with-noisy'),
    pytest.param('R[noiseless] 0\nTICK\nTICK\nH[noiseless] 0\nTICK\nM 0', 'no physical operation',
                 id='empty-moment-between-ideal-ones'),
])
def test_schedule_check_rejects_a_moment_that_is_not_one_timestep(text, message):
    with pytest.raises(RuntimeError, match=message):
        check_one_operation_per_timestep(stim.Circuit(text))


@pytest.mark.parametrize('text,message', [
    # No qubit idles through an ideal moment, so inside the noisy part a timestep would go missing.
    pytest.param('R 0 1\nTICK\nH 0\nTICK\nH[noiseless] 0\nTICK\nH 0\nTICK\nM 0 1',
                 'Moment 2 is ideal and moment 3 is noisy again', id='ideal-moment-between-noisy-ones'),
    pytest.param('R 0\nTICK\nTICK[noiseless]\nM 0',
                 'Moment 1 is ideal and moment 2 is noisy again', id='empty-ideal-moment-between-noisy-ones'),
    # The noise model has no error for these operations: their qubits would be busy and free of noise.
    pytest.param('R 0\nTICK\nSQRT_X 0\nTICK\nM 0', 'noisy SQRT_X, for which the noise model has no error',
                 id='gate-without-an-error'),
    pytest.param('R 0\nTICK\nH_YZ 0\nTICK\nM 0', 'noisy H_YZ', id='basis-change-without-an-error'),
    pytest.param('R 0 1\nTICK\nISWAP 0 1\nTICK\nM 0 1', 'noisy ISWAP', id='two-qubit-gate-without-an-error'),
    pytest.param('R 0 1\nTICK\nMPP Z0*Z1\nTICK\nM 0 1', 'noisy MPP', id='measurement-without-an-error'),
    # A correction is tracked in software; as a gate it would also need a timestep.
    pytest.param('R 0 1\nTICK\nM 0\nTICK\nCX rec[-1] 1\nTICK\nM 1', 'classically controlled CX',
                 id='record-controlled-gate'),
    pytest.param('R 0 1\nTICK\nCX sweep[0] 1\nTICK\nM 0 1', 'classically controlled CX',
                 id='sweep-controlled-gate'),
    pytest.param('R[noiseless] 0 1\nTICK\nM[noiseless] 0\nTICK\nCZ[noiseless] rec[-1] 1\nTICK\nM[noiseless] 1',
                 'classically controlled CZ', id='ideal-record-controlled-gate'),
    # A missing reset is a missing timestep and a missing reset error.
    pytest.param('R 0\nTICK\nCX 0 1\nTICK\nM 0 1', 'applies CX to 1 qubits that were never reset',
                 id='gate-on-a-qubit-never-reset'),
    pytest.param('R 0\nTICK\nM 0 1', 'applies M to 1 qubits that were never reset',
                 id='readout-of-a-qubit-never-reset'),
    pytest.param('R[noiseless] 0\nTICK\nH[noiseless] 1\nTICK\nM 0 1', 'applies H to 1 qubits that were never reset',
                 id='ideal-gate-on-a-qubit-never-reset'),
    pytest.param('R 0 1\nTICK\nM 0\nTICK\nCX 1 0\nTICK\nM 0 1',
                 '1 readouts are followed by an operation without a reset of their qubit, e.g. record 0 in moment 1',
                 id='gate-after-a-readout-without-reset'),
    pytest.param('R 0\nTICK\nM 0\nTICK\nM 0', '1 readouts are followed by an operation without a reset',
                 id='second-readout-without-reset'),
])
def test_schedule_check_rejects_what_the_noise_model_would_misread(text, message):
    with pytest.raises(RuntimeError, match=message):
        check_one_operation_per_timestep(stim.Circuit(text))


def test_schedule_check_takes_a_declared_reuse_and_holds_the_circuit_to_it():
    reuse = stim.Circuit('R 0 1\nTICK\nM 0\nTICK\nCX 1 0\nTICK\nM 0 1')
    check_one_operation_per_timestep(reuse, reused_readouts=[0])
    # The declaration names records: another readout does not cover this one.
    with pytest.raises(RuntimeError, match='followed by an operation without a reset'):
        check_one_operation_per_timestep(reuse, reused_readouts=[1])
    # A declared readout that is followed by a reset, or by nothing, is refused as well.
    for text in ('R 0\nTICK\nM 0\nTICK\nR 0\nTICK\nM 0', 'R 0 1\nTICK\nM 0\nTICK\nM 1'):
        with pytest.raises(RuntimeError, match='1 readouts are declared as reused, but a reset or no operation'):
            check_one_operation_per_timestep(stim.Circuit(text), reused_readouts=[0])


@pytest.mark.parametrize('text', [
    pytest.param('R[noiseless] 0 1\nTICK\nH 0\nTICK\nH 0\nTICK\nM[noiseless] 0 1', id='ideal-boundaries'),
    pytest.param('R[noiseless] 0\nTICK\nH_YZ[noiseless] 0\nTICK\nM 0', id='ideal-gate-without-an-error'),
    pytest.param('R 0\nTICK\nR 0\nTICK\nM 0', id='second-reset'),
    pytest.param('R 0 1\nTICK\nCX 0 1\nTICK\nCY 0 1\nTICK\nCZ 0 1\nTICK\nH 0\nTICK\nMX 0\nM 1\nTICK\nRX 0',
                 id='operations-of-the-built-circuits'),
])
def test_schedule_check_accepts_what_the_noise_model_reads_as_meant(text):
    check_one_operation_per_timestep(stim.Circuit(text))


@pytest.mark.parametrize('text', [
    pytest.param('R 0 1\nTICK\nDEPOLARIZE1(0.1) 0\nH 0\nTICK\nM 0 1', id='noise-channel'),
    pytest.param('R 0\nTICK\nM(0.1) 0', id='readout-with-a-flip-probability'),
])
def test_schedule_check_refuses_a_circuit_with_noise(text):
    """The check reads a clean circuit; it would let a noise channel pass unread."""
    with pytest.raises(RuntimeError, match='needs a circuit without noise; this one has noise instructions'):
        check_one_operation_per_timestep(stim.Circuit(text))
    check_one_operation_per_timestep(stim.Circuit(text).without_noise())


def test_schedule_check_refuses_the_noisy_circuit_of_an_experiment():
    experiment, noisy = _case('x2-one-round')
    with pytest.raises(RuntimeError, match='needs a circuit without noise'):
        check_one_operation_per_timestep(noisy, experiment._reused_records)
    check_one_operation_per_timestep(noisy.without_noise(), experiment._reused_records)


@pytest.mark.parametrize('name', ALL_CASES)
def test_build_declares_the_readouts_that_get_an_outcome_flip(name):
    """The build-time check and the noise find the reused readouts by one rule."""
    experiment, noisy = _case(name)
    records, cursor = set(), 0
    for instruction in noisy:
        if stim.gate_data(instruction.name).produces_measurements and instruction.gate_args_copy():
            records.update(range(cursor, cursor + instruction.num_measurements))
        cursor += instruction.num_measurements
    assert experiment._reused_records == records
    assert len(records) == 144 * _basic_shifts(experiment)
    clean = noisy.without_noise()
    check_one_operation_per_timestep(clean, records)
    if records:
        with pytest.raises(RuntimeError, match='1 readouts are followed by an operation without a reset'):
            check_one_operation_per_timestep(clean, records - {min(records)})
    # Record 0 is a check readout of the first round; a reset follows it.
    with pytest.raises(RuntimeError, match='1 readouts are declared as reused'):
        check_one_operation_per_timestep(clean, records | {0})


def test_schedule_check_accepts_readout_and_reset_of_different_qubits():
    check_one_operation_per_timestep(stim.Circuit('R 0 1\nTICK\nM 0\nR 1\nTICK\nM 1'))


def test_schedule_check_accepts_an_empty_moment_that_stays_ideal():
    check_one_operation_per_timestep(stim.Circuit('R[noiseless] 0\nTICK\nTICK[noiseless]\nM 0'))
