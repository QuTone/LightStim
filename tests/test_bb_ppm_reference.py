"""The reference benchmark scores the bit that a gross-code PPM reports.

Every logical qubit starts in a Bell pair with an ideal reference qubit, and
the reference partner of the target is measured before the noisy protocol
(Tour de gross, arXiv:2506.03094, App. A.7). An error that changes the
reported bit then flips an automatic observable, also when no detector fires.
"""
import contextlib
import io
from collections import Counter
from functools import lru_cache

import numpy as np
import pytest
import stim

from lightstim.noise.config import NoiseConfig
from lightstim.protocols.bb_ppm import BBPPMExperiment, BBPPMReferenceExperiment, BBPPMStep
from lightstim.qec_code.BB_code.ppm.experiment import check_one_operation_per_timestep
from lightstim.qec_code.BB_code.ppm.lowering import BBPPMCompiler
from lightstim.qec_code.BB_code.ppm.shift import logical_shift_tableaus

# Distinct rates tell the noise channels of different operations apart.
RATES = dict(p_idle=1e-3, p_1q=2e-3, p_2q=3e-3, p_meas=4e-3, p_reset=5e-3)

CASES = {
    # The review example: Y1 anticommutes with the X preparation, so the
    # plain experiment has no observable for its outcome.
    'y1': ([(1, 'Y')], dict(rounds=10, initial_states='X', final_measure_states='X')),
    'y1-z-preparation': ([(1, 'Y')], dict(rounds=2, initial_states='Z')),
    'x1': ([(1, 'X')], dict(rounds=2, initial_states='X')),
    'z7': ([(7, 'Z')], dict(rounds=2, initial_states='Z')),
    'x1x7': ([(1, 'X'), (7, 'X')], dict(rounds=2, initial_states='X')),
    'y1y7-idle-round': ([(1, 'Y'), (7, 'Y')], dict(rounds=2, initial_states='Z', idle_rounds=1)),
}


@lru_cache(maxsize=None)
def _build(name, cls):
    targets, kwargs = CASES[name]
    experiment = cls(None, [BBPPMStep(tuple(targets))], **kwargs)
    with contextlib.redirect_stdout(io.StringIO()):
        clean = experiment.build()
    noisy = experiment.build_noisy_circuit(NoiseConfig(**RATES))
    assert noisy.without_noise() == clean
    return experiment, clean, noisy


def _case(name, cls=BBPPMReferenceExperiment):
    """Build once per session; several tests read the same circuit."""
    # The cache sees the class also when a caller leaves it out.
    return _build(name, cls)


def _annotations(circuit):
    """Record sets of the detectors and of the observables."""
    detectors, observables, cursor = [], {}, 0
    for instruction in circuit.flattened():
        records = {cursor + target.value for target in instruction.targets_copy()}
        if instruction.name == 'DETECTOR':
            detectors.append(records)
        elif instruction.name == 'OBSERVABLE_INCLUDE':
            index = int(instruction.gate_args_copy()[0])
            observables[index] = observables.get(index, set()) ^ records
        cursor += instruction.num_measurements
    return detectors, [observables[k] for k in sorted(observables)]


def _rank(record_sets):
    """GF(2) rank, by elimination on integer bit masks."""
    pivots = {}
    for records in record_sets:
        mask = sum(1 << record for record in records)
        while mask and mask.bit_length() in pivots:
            mask ^= pivots[mask.bit_length()]
        if mask:
            pivots[mask.bit_length()] = mask
    return len(pivots)


def _physical(circuit, *, noise):
    """Noise channels, or else gates, resets and measurements, on qubits 0..377 alone."""
    selected = []
    for instruction in circuit.flattened():
        data = stim.gate_data(instruction.name)
        is_noise = data.is_noisy_gate and not data.produces_measurements
        is_operation = data.is_unitary or data.is_reset or data.produces_measurements
        qubits = [target.value for target in instruction.targets_copy()]
        if (is_noise if noise else is_operation) and max(qubits) < 378:
            selected.append((instruction.name, instruction.tag, instruction.gate_args_copy(), qubits))
    return selected


def _readout_records(circuit, qubit):
    """Absolute records of the MX readouts of one LPU check qubit, found by qubit."""
    records, cursor = [], 0
    for instruction in circuit.flattened():
        if instruction.name == 'MX':
            records += [cursor + offset for offset, target in enumerate(instruction.targets_copy())
                        if target.value == qubit]
        cursor += instruction.num_measurements
    return records


def _vertex_qubits(experiment):
    native, = experiment._natives.values()
    return [native.syndrome_qubits[i] for i in native.outcome_parity]


def test_reference_qubits_add_the_bell_checks_and_leave_the_detectors():
    experiment, clean, _ = _case('y1')
    _, plain, _ = _case('y1', BBPPMExperiment)
    assert experiment.physical_num_qubits == plain.num_qubits == 378
    assert experiment.reference_qubits == list(range(378, 390))
    assert (clean.num_qubits, clean.num_detectors, clean.num_observables) == (
        390, plain.num_detectors, 24)
    assert plain.num_observables == 11
    detectors, observables = _annotations(clean)
    # 24 independent logical checks: none is implied by the others and the detectors.
    assert _rank(detectors + observables) - _rank(detectors) == 24
    checks = experiment.logical_checks
    assert checks['num_observables'] == 24
    outcome, = checks['outcome_observables']
    relation = (set(experiment.ppm_outcomes[0].records) ^ set(experiment.reference_outcomes[0].records)
                ^ observables[outcome])
    assert _rank(detectors + [relation]) == _rank(detectors)
    assert _rank(detectors + [observables[outcome]]) > _rank(detectors)


@pytest.mark.parametrize('name', ['y1', 'y1-z-preparation'])
def test_reference_circuit_is_silent_without_noise(name):
    _, clean, _ = _case(name)
    assert clean.detector_error_model().num_errors == 0
    assert not clean.compile_detector_sampler(seed=83).sample(128, append_observables=True).any()


@pytest.mark.parametrize('name', ['y1', 'y1-z-preparation', 'x1', 'z7', 'x1x7', 'y1y7-idle-round'])
def test_reported_bit_equals_the_reference_without_noise(name):
    experiment, clean, _ = _case(name)
    samples = clean.compile_sampler(seed=247).sample(256)
    reported = experiment.ppm_outcomes[0].evaluate(samples)
    # Half of a Bell pair is measured: the outcome is random, its sign is not.
    assert 0 < reported.sum() < len(reported)
    assert np.array_equal(reported, experiment.reference_outcomes[0].evaluate(samples))


def test_readout_error_in_every_round_flips_the_outcome_observable():
    """Flipping the MX readout of check qubit 335 in all ten rounds of Y1.

    No detector fires, so a decoder predicts no flip; the outcome observable
    is flipped all the same, and the shot counts as a logical failure. Every
    vertex check of the LPU behaves like qubit 335.
    """
    experiment, clean, _ = _case('y1')
    checks = experiment.logical_checks
    outcome, = checks['outcome_observables']
    vertex = _vertex_qubits(experiment)
    assert 335 in vertex and len(vertex) == 24
    assert experiment.vertex_check_qubits() == vertex
    samples = clean.compile_sampler(seed=611).sample(16)
    reported, reference = experiment.ppm_outcomes[0], experiment.reference_outcomes[0]
    converter = clean.compile_m2d_converter()
    for qubit in vertex:
        records = _readout_records(clean, qubit)
        assert len(records) == 10
        flipped = samples.copy()
        flipped[:, records] ^= True
        detectors, observables = converter.convert(measurements=flipped, separate_observables=True)
        assert not detectors.any()
        assert observables[:, outcome].all()
        assert (observables == np.array(checks['outcome_mask'], dtype=bool)).all()
        assert (reported.evaluate(flipped) != reported.evaluate(samples)).all()
        assert (reported.evaluate(flipped) != reference.evaluate(flipped)).all()


def test_plain_experiment_cannot_score_that_error():
    """What the reference adds: here the same error flips the reported bit and nothing else."""
    experiment, clean, _ = _case('y1', BBPPMExperiment)
    samples = clean.compile_sampler(seed=611).sample(16)
    flipped = samples.copy()
    flipped[:, _readout_records(clean, 335)] ^= True
    outcome = experiment.ppm_outcomes[0]
    assert (outcome.evaluate(flipped) != outcome.evaluate(samples)).all()
    assert not clean.compile_m2d_converter().convert(
        measurements=flipped, append_observables=True).any()


@pytest.mark.parametrize('name', ['x1', 'z7', 'x1x7', 'y1y7-idle-round'])
def test_native_targets_share_one_timelike_mask(name):
    experiment, clean, _ = _case(name)
    checks = experiment.logical_checks
    samples = clean.compile_sampler(seed=5).sample(4)
    converter = clean.compile_m2d_converter()
    for qubit in _vertex_qubits(experiment):
        flipped = samples.copy()
        flipped[:, _readout_records(clean, qubit)] ^= True
        detectors, observables = converter.convert(measurements=flipped, separate_observables=True)
        assert not detectors.any()
        assert (observables == np.array(checks['outcome_mask'], dtype=bool)).all()
    outcome, = checks['outcome_observables']
    assert checks['outcome_mask'][outcome] == 1


@pytest.mark.slow
def test_compiled_result_of_two_native_outcomes_is_scored_by_two_observables():
    # Z10 Y12 takes four rotations to a native axis that needs the pivot: the
    # plan reports the XOR of two native outcomes, and that bit against its
    # reference is the sum of two logical-history observables.
    target = ((10, 'Z'), (12, 'Y'))
    plan = BBPPMCompiler(logical_shift_tableaus()).compile(target)
    assert len(plan.output.keys) == 2
    experiment = BBPPMReferenceExperiment(None, [BBPPMStep(target)], rounds=1,
                                          initial_states='Z', plans=[plan])
    with contextlib.redirect_stdout(io.StringIO()):
        clean = experiment.build()
    checks = experiment.logical_checks
    assert checks['outcome_mask'] is None
    assert len(checks['outcome_observables']) == 2
    assert not clean.compile_detector_sampler(seed=83).sample(32, append_observables=True).any()
    samples = clean.compile_sampler(seed=247).sample(128)
    reported, reference = experiment.ppm_outcomes[0], experiment.reference_outcomes[0]
    assert 0 < reported.evaluate(samples).sum() < len(samples)
    assert np.array_equal(reported.evaluate(samples), reference.evaluate(samples))
    detectors, observables = _annotations(clean)
    first, second = (observables[k] for k in checks['outcome_observables'])
    relation = set(reported.records) ^ set(reference.records)
    rank = _rank(detectors)
    # Neither observable alone is the reported bit against the reference.
    assert _rank(detectors + [relation ^ first]) > rank
    assert _rank(detectors + [relation ^ second]) > rank
    assert _rank(detectors + [relation ^ first ^ second]) == rank


@pytest.mark.parametrize('name', ['y1', 'y1y7-idle-round'])
def test_noise_is_that_of_the_plain_experiment(name):
    _, _, noisy = _case(name)
    _, _, plain = _case(name, BBPPMExperiment)
    # The physical qubits see the operations of the plain circuit, ideal
    # boundaries included, and the same noise channels.
    assert _physical(noisy, noise=False) == _physical(plain, noise=False)
    assert _physical(noisy, noise=True) == _physical(plain, noise=True)
    # Whatever else the circuit holds acts on a reference qubit and is ideal.
    for instruction in noisy.flattened():
        if any(target.is_qubit_target and target.value >= 378 for target in instruction.targets_copy()):
            assert instruction.tag == 'noiseless' or instruction.name == 'QUBIT_COORDS'


def test_reference_readout_is_the_one_qubit_used_again_without_a_reset():
    """The measured reference qubit keeps its state for the Bell checks; all of it is ideal."""
    experiment, clean, noisy = _case('y1')
    cursor, readouts = 0, []
    for instruction in clean:
        if instruction.name == 'M' and all(t.value >= 378 for t in instruction.targets_copy()):
            readouts.append((cursor, instruction.tag, len(instruction.targets_copy())))
        cursor += instruction.num_measurements
    # The reference measurement, then the final readout of all twelve.
    (record, tag, _), final = readouts
    assert (tag, final[1:]) == ('noiseless', ('noiseless', 12))
    assert experiment._reused_records == {record}
    assert record in experiment.reference_outcomes[0].records
    check_one_operation_per_timestep(clean, {record})
    with pytest.raises(RuntimeError, match='1 readouts are followed by an operation without a reset'):
        check_one_operation_per_timestep(clean)
    # An ideal readout has no error, so no measurement carries an outcome flip.
    assert not any(instruction.gate_args_copy() for instruction in noisy
                   if stim.gate_data(instruction.name).produces_measurements)


def test_detector_error_model_keeps_its_detector_part():
    _, _, noisy = _case('y1')
    _, _, plain = _case('y1', BBPPMExperiment)

    def mechanisms(circuit):
        model = circuit.detector_error_model(decompose_errors=False)
        return model.num_observables, Counter(
            (tuple(sorted(t.val for t in instruction.targets_copy() if t.is_relative_detector_id())),
             instruction.args_copy()[0])
            for instruction in model.flattened() if instruction.type == 'error')

    (plain_observables, plain_mechanisms), (observables, reference_mechanisms) = (
        mechanisms(plain), mechanisms(noisy))
    assert (plain_observables, observables) == (11, 24)
    assert reference_mechanisms == plain_mechanisms


def test_noise_on_a_reference_qubit_is_refused(monkeypatch):
    experiment, _, _ = _case('x1')
    # Declare the LPU qubits references: their operations are not ideal.
    monkeypatch.setattr(experiment, 'physical_num_qubits', 288)
    with pytest.raises(RuntimeError, match='reference qubit'):
        experiment.build_noisy_circuit(NoiseConfig(**RATES))


@pytest.mark.parametrize('targets,options,message', [
    ([[(1, 'Y')], [(1, 'X')]], {}, 'exactly one PPM'),
    ([], {}, 'exactly one PPM'),
    ([[(1, 'Y')]], {'noiseless_boundaries': False}, 'noiseless boundaries'),
    ([[(1, 'Y')]], {'initial_states': 'X', 'final_measure_states': 'Z'}, 'preparation basis'),
])
def test_reference_experiment_rejects_what_it_cannot_score(targets, options, message):
    with pytest.raises(ValueError, match=message):
        BBPPMReferenceExperiment(None, [BBPPMStep(tuple(step)) for step in targets], **options)


def test_protocols_package_exports_the_reference_experiment():
    import lightstim.protocols as protocols
    from lightstim.protocols import bb_ppm
    assert 'BBPPMReferenceExperiment' in bb_ppm.__all__
    assert all(getattr(protocols, name) is getattr(bb_ppm, name) for name in bb_ppm.__all__)
