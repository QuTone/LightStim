"""Check the shared sampler contract independently of decoding."""

from typing import get_args

import numpy as np
import pytest
import stim

from lightstim.simulation import clifft_backend as legacy
from lightstim.simulation.decoder_backend import PipelineConfig
from lightstim.simulation.simulator_backend import (
    DEFAULT_SAMPLER,
    SAMPLER_BACKENDS,
    ClifftBatch,
    ClifftSampler,
    SamplerBackend,
    compile_sampler,
)


pytestmark = pytest.mark.smoke


def test_defaults_and_registered_names():
    assert DEFAULT_SAMPLER == PipelineConfig().sampler_backend == "stim"
    assert set(SAMPLER_BACKENDS) == set(get_args(SamplerBackend))
    assert legacy.ClifftBatch is ClifftBatch
    assert legacy.ClifftSampler is ClifftSampler
    with pytest.raises(ValueError, match="Unknown sampler backend"):
        compile_sampler(stim.Circuit(), backend="unknown")
    with pytest.raises(ValueError, match="sampler_backend"):
        PipelineConfig(sampler_backend="unknown")


def test_default_matches_direct_stim_across_batches(monkeypatch):
    monkeypatch.setenv("CLIFFT_PYTHON", "no-clifft-required")
    circuit = stim.Circuit("""
        X 0
        X_ERROR(0.25) 0 1
        M 0 1
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-2]
    """)
    direct = circuit.compile_detector_sampler(seed=456)
    with compile_sampler(circuit, seed=456) as sample:
        for shots in (37, 64, 21):
            expected = direct.sample(shots, separate_observables=True)
            for bits, reference in zip(sample(shots), expected, strict=True):
                assert bits.shape == (shots, 1)
                assert bits.dtype == np.bool_
                np.testing.assert_array_equal(bits, reference)


@pytest.mark.parametrize("options", [
    {"worker_id": 0}, {"max_batches": 1}, {"worker_id": -1, "max_batches": 2},
    {"worker_id": 1, "max_batches": 0}, {"seed": True}, {"seed": 2**64},
])
def test_invalid_seed_or_parallel_stream(options):
    with pytest.raises(ValueError):
        compile_sampler(stim.Circuit(), **options)


def test_clifft_worker_seed_reservations_cannot_wrap_onto_another_worker():
    with pytest.raises(ValueError, match="seed space"):
        compile_sampler(stim.Circuit(), backend="clifft", worker_id=1, max_batches=2**64)
