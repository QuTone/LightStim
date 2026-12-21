"""Exercise Clifft through the existing Clifford decoding pipeline."""

from contextlib import redirect_stdout
from io import StringIO

import numpy as np
import pytest
import stim

from lightstim.protocols.cnot_trans import CNOTTransExperiment
from lightstim.protocols.memory import MemoryExperiment
from lightstim.qec_code.surface_code.rotated import (
    RotatedSurfaceCode,
    RotatedSurfaceCodeExtractionBlock,
)
from lightstim.qec_code.surface_code.unrotated import (
    UnrotatedSurfaceCode,
    UnrotatedSurfaceCodeExtractionBlock,
)
from lightstim.simulation.decoder_backend import SimulationPipeline
from lightstim.simulation.simulator_backend import ClifftSampler, compile_sampler
from lightstim.simulation.simulator_backend.clifft_backend import _clifft_lines

from .test_clifft_backend import clifft_python


pytestmark = pytest.mark.smoke


def test_clifft_transfer_preserves_noise_precision_inside_repeats():
    circuit = stim.Circuit("""
        REPEAT 2 {
            X_ERROR[phase(1)](0.12345671) 0
            PAULI_CHANNEL_1(0.12345672,0.012345678,1e-8) 0
            REPEAT 3 {
                MPP(0.9999999) Z0*Z1
            }
        }
    """)
    assert stim.Circuit("\n".join(_clifft_lines(circuit))) == circuit


def _pipeline(num_workers=1):
    return SimulationPipeline(
        sampler_backend="clifft",
        max_shots=32,
        max_errors=33,
        batch_size=8,
        num_workers=num_workers,
        print_progress=False,
        progress_poll_interval_sec=0.01,
    )


@pytest.mark.parametrize("num_workers", [1, 2])
@pytest.mark.parametrize("fault_probability", [0, 1])
@pytest.mark.parametrize("selection", ["DETECTOR[post-select]", "OBSERVABLE_INCLUDE[post-select](1)"])
@pytest.mark.usefixtures("clifft_python")
def test_postselection_matches_stim_reference(num_workers, fault_probability, selection):
    circuit = stim.Circuit(f"""
        R 0 1
        X 0 1
        E({fault_probability}) X0 X1
        M 0 1
        {selection} rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)

    stats = _pipeline(num_workers).run(circuit)

    assert stats.shots == 32
    assert stats.post_selected_shots == (32 if fault_probability == 0 else 0)
    assert stats.errors == 0


@pytest.mark.usefixtures("clifft_python")
def test_deterministic_logical_fault_counts_as_error():
    circuit = stim.Circuit("""
        R 0 1
        X 0
        X_ERROR(1) 0
        M 0 1
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-2]
    """)

    stats = _pipeline().run(circuit)

    assert stats.shots == stats.post_selected_shots == stats.errors == 32


def _memory_experiment():
    return MemoryExperiment(
        qec_patch=RotatedSurfaceCode(distance=3),
        extraction_block_class=RotatedSurfaceCodeExtractionBlock,
        rounds=3,
        basis="X",
        live_boundary=True,
    )


def _transversal_cnot_experiment():
    return CNOTTransExperiment(
        code_patch_class=UnrotatedSurfaceCode,
        extraction_block_class=UnrotatedSurfaceCodeExtractionBlock,
        code_params_control={"distance": 3},
        offset_target=(12, 0),
        rounds_before=2,
        rounds_after=2,
    )


@pytest.mark.parametrize("experiment", [_memory_experiment, _transversal_cnot_experiment])
@pytest.mark.usefixtures("clifft_python")
def test_noiseless_protocols_use_clifft(experiment):
    with redirect_stdout(StringIO()):
        circuit = experiment().build()

    stats = _pipeline().run(circuit)

    assert stats.shots == stats.post_selected_shots == 32
    assert stats.errors == 0


def test_unavailable_clifft_does_not_fall_back_to_stim(monkeypatch, tmp_path):
    circuit = stim.Circuit("R 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    monkeypatch.setenv("CLIFFT_PYTHON", str(tmp_path / "missing-clifft-python"))

    with pytest.raises(RuntimeError, match="Clifft"):
        _pipeline().run(circuit)


@pytest.mark.usefixtures("clifft_python")
def test_adjacent_run_seeds_give_distinct_clifft_batches():
    circuit = stim.Circuit("R 0\nX_ERROR(0.25) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]")

    def batches(seed):
        with compile_sampler(circuit, backend="clifft", seed=seed) as sample:
            return [sample(512)[1].tobytes() for _ in range(2)]

    first = batches(7)
    assert first == batches(7)
    assert set(first).isdisjoint(batches(8))


def test_repeated_pauli_target_observable_is_rejected():
    circuit = stim.Circuit("""
        REPEAT 2 {
            R 0 1
            X_ERROR(1) 0
            OBSERVABLE_INCLUDE(0) Z0
            M 0 1
            DETECTOR rec[-1]
        }
    """)

    with pytest.raises(ValueError, match="Pauli targets in OBSERVABLE_INCLUDE"):
        _pipeline().run(circuit)


@pytest.mark.usefixtures("clifft_python")
def test_clifft_raw_ones_become_reference_relative_zeroes():
    circuit = stim.Circuit("X 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    with ClifftSampler(str(circuit)) as raw:
        batch = raw.sample_batch(8)
        assert batch.detectors.all() and batch.observables.all()
    with compile_sampler(circuit, backend="clifft") as sample:
        detectors, observables = sample(8)
        for bits in (detectors, observables):
            assert bits.shape == (8, 1)
            assert bits.dtype == np.bool_
            assert not bits.any()


@pytest.mark.usefixtures("clifft_python")
def test_clifft_workers_reserve_all_batch_seeds():
    circuit = stim.Circuit("X_ERROR(0.25) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
    batches = set()
    for worker in (0, 1):
        with compile_sampler(circuit, backend="clifft", seed=7, worker_id=worker, max_batches=3) as sample:
            batches.update(sample(512)[1].tobytes() for _ in range(3))
    assert len(batches) == 6
