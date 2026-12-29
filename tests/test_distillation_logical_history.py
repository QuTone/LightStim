"""Distillation task selection must survive extra historical observables."""
from contextlib import redirect_stdout
import io
import itertools
from types import SimpleNamespace

import numpy as np
import pymatching
import pytest
import stim

from lightstim.protocols import ls_distillation, tg_distillation
from lightstim.simulation.observable_analysis import (
    build_obs_patch_matrix,
    identify_distillation_observables,
    logical_history_observable_indices,
    transform_observables,
)


def test_patch_matrix_uses_annotation_time_and_complete_observable_ids():
    circuit = stim.Circuit('''
        R 0 1
        M 0
        OBSERVABLE_INCLUDE(2) rec[-1]
        M 1
        OBSERVABLE_INCLUDE(0) rec[-1]
        OBSERVABLE_INCLUDE(2) rec[-2]
        REPEAT 2 {
            M 0
            OBSERVABLE_INCLUDE(1) rec[-1]
        }
    ''')
    system = SimpleNamespace(index_to_owner_map={0: 'A', 1: 'B'})
    matrix, names = build_obs_patch_matrix(circuit, system)
    assert names == ['A', 'B']
    # OBS2's two references are to the very same record and cancel. OBS1's
    # references are to distinct records of A and must both be resolved.
    np.testing.assert_array_equal(matrix, [[0, 1], [1, 0], [0, 0]])


@pytest.mark.parametrize('protocol, output', [
    (tg_distillation, 'W0'), (ls_distillation, 'W4'),
])
def test_history_target_copy_is_not_silently_a_postselection_check(protocol, output):
    circuit = stim.Circuit('''
        R 0 1
        M 0 1
        OBSERVABLE_INCLUDE(0) rec[-2]
        OBSERVABLE_INCLUDE(1) rec[-1]
        OBSERVABLE_INCLUDE[logical-history](2) rec[-2]
    ''')
    system = SimpleNamespace(index_to_owner_map={0: output, 1: 'W1'})
    with redirect_stdout(io.StringIO()):
        transform, target, postselect, matrix, names = protocol.analyze_observables(
            circuit, system
        )
    assert target == [0]
    assert postselect == [1]
    assert logical_history_observable_indices(circuit) == [2]
    np.testing.assert_array_equal(transform, np.eye(3, dtype=int))
    # The historical copy of the output is still exported and testable; making
    # it a postselection check would reject exactly the output errors measured.
    assert matrix[2, names.index(output)] == 1


@pytest.mark.parametrize("invalid", [1, -1, False, 0.5])
def test_distillation_rejects_unknown_excluded_observable(invalid):
    with pytest.raises(ValueError, match='Excluded observable'):
        identify_distillation_observables(
            np.array([[1]]), ['W0'], ['W0'], excluded_observable_indices=[invalid]
        )


@pytest.mark.parametrize("excluded", [[0], np.array([0]), np.array([0, 2])])
def test_history_zero_stays_excluded(excluded):
    _, target, postselect = identify_distillation_observables(
        np.array([[0], [1], [0]]), ['W0'], ['W0'], excluded_observable_indices=excluded,
    )
    assert target == [1]
    assert postselect == ([2] if len(excluded) == 1 else [])


def test_boolean_distillation_rows_and_shots_use_xor():
    matrix = np.array([[1, 0], [1, 1]], dtype=bool)
    transform, target, postselect = identify_distillation_observables(
        matrix, ['W0', 'W1'], ['W0'],
    )
    assert target == [0] and postselect == [1]
    shots = np.array(list(itertools.product([False, True], repeat=2)))
    expected = np.column_stack((shots[:, 0], shots[:, 0] ^ shots[:, 1]))
    np.testing.assert_array_equal(transform_observables(shots, transform.astype(bool)), expected)


def test_ls_counts_any_requested_output_and_checks_every_target():
    with redirect_stdout(io.StringIO()):
        circuit, _, system = ls_distillation.build_distillation_circuit(3, rounds=3)
    magic = {q for q in system.data_indices if system.index_to_owner_map[q] in ls_distillation.LS_MAGIC_NAMES}
    settings = dict(circuit=circuit, magic_qubits=magic, p=0.002, p_injected=0.0, mode='full')
    # Treat one outer check as a second diagnostic target with no filtering.
    # Compare both orderings to an independent reduction on the same shots.
    _, target, checks, _, _ = ls_distillation.analyze_observables(circuit, system)
    a, b = target[0], checks[0]
    noisy = ls_distillation.inject_noise(**settings)
    dets, obs = noisy.compile_detector_sampler(seed=1).sample(512, separate_observables=True)
    decoder = pymatching.Matching.from_detector_error_model(noisy.detector_error_model(decompose_errors=True))
    wrong = obs ^ decoder.decode_batch(dets)
    expected = np.count_nonzero(wrong[:, a] | wrong[:, b])
    assert expected > max(wrong[:, a].sum(), wrong[:, b].sum())
    settings.update(ps_obs=[], max_shots=512, batch_size=512, seed=1)
    for indices in ([a, b], np.array([b, a])):
        result = ls_distillation.run_simulation(**settings, target_obs=indices)
        assert result.post_selected_shots == 512
        assert result.errors == expected
    for indices in (None, [], [a, circuit.num_observables]):
        with pytest.raises(ValueError, match="target"):
            ls_distillation.run_simulation(**settings, target_obs=indices)


@pytest.mark.parametrize('kind', ['tg', 'ls'])
def test_distillation_all_seven_preparation_fault_patterns(kind):
    """Exact outer-protocol audit: seven weight-three accepted output errors.

    TG uses its seven physical corner injection sites. LS uses seven logical
    preparation errors, so p here is calibrated logical p_in, NOT its physical
    per-data-qubit reset probability. No fit or rare-event sampling is needed.
    """
    protocol = tg_distillation if kind == 'tg' else ls_distillation
    with redirect_stdout(io.StringIO()):
        if kind == 'tg':
            circuit, _, system = protocol.build_distillation_circuit(3, rounds_init=3)
        else:
            circuit, _, system = protocol.build_distillation_circuit(3, rounds=3)
        transform, target, postselect, _, _ = protocol.analyze_observables(circuit, system)
    assert len(target) == 1
    assert len(postselect) == 3
    flat = circuit.flattened()
    sites = []
    for location, instruction in enumerate(flat):
        if kind == 'tg' and instruction.name == 'RY':
            for qubit in instruction.targets_copy():
                if system.index_to_owner_map[qubit.value] in protocol.TG_MAGIC_NAMES:
                    sites.append((location, [qubit.value]))
        elif kind == 'ls' and instruction.name == 'RX':
            resets = {qubit.value for qubit in instruction.targets_copy()}
            for name in sorted(protocol.LS_MAGIC_NAMES):
                patch = system.patches[name][0]
                mapping = system.local_to_global_map[name]
                support = [mapping[q] for q in patch.logical_ops_z['data_indices']]
                if set(support) <= resets:
                    sites.append((location, support))
    assert len(sites) == 7
    responses = []
    for location, support in sites:
        fault = stim.Circuit()
        for index, instruction in enumerate(flat):
            fault.append(instruction)
            if index == location:
                fault.append('E', [stim.target_z(q) for q in support], 1)
        detectors, observables = fault.compile_detector_sampler(seed=83).sample(
            8, separate_observables=True
        )
        assert not detectors.any()
        assert np.all(observables == observables[0])
        responses.append(observables[0])
    patterns = np.array(list(itertools.product([0, 1], repeat=7)), dtype=np.uint8)
    transformed = (patterns @ np.asarray(responses, dtype=np.uint8) @ transform.T) % 2
    accepted = ~transformed[:, postselect].any(axis=1)
    errors = accepted & transformed[:, target].any(axis=1)
    weights = patterns.sum(axis=1)
    assert [int(np.sum(accepted & (weights == w))) for w in range(8)] == [1, 0, 0, 7, 7, 0, 0, 1]
    assert [int(np.sum(errors & (weights == w))) for w in range(8)] == [0, 0, 0, 7, 0, 0, 0, 1]


@pytest.mark.parametrize("dtype", [bool, np.uint8])
def test_multi_patch_checks_cancel_each_target_column(dtype):
    # Both columns have their first 1 in row zero. Reusing that pivot
    # for B would put A back into the acceptance check.
    matrix = np.array([[1, 1], [0, 1], [0, 1]], dtype=dtype)
    transform, target, checks = identify_distillation_observables(matrix, ["A", "B"], ["A", "B"])
    reduced = (transform @ matrix) % 2
    assert len(target) == 2 and len(checks) == 1
    np.testing.assert_array_equal(reduced[target], np.eye(2))
    assert not reduced[checks].any()
