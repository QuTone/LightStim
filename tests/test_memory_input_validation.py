"""Check physical inputs at the public memory and noise entry points."""

from decimal import Decimal

import numpy as np
import pytest

from lightstim import Evaluation
from lightstim.noise import NoiseConfig, NoiseInjector
from lightstim.protocols import MemoryExperiment
from lightstim.qec_code.surface_code.rotated import RotatedSurfaceCode, RotatedSurfaceCodeExtractionBlock


pytestmark = pytest.mark.smoke


def _memory(rounds=3, **options):
    return MemoryExperiment(
        qec_patch=RotatedSurfaceCode(distance=3), rounds=rounds,
        extraction_block_class=RotatedSurfaceCodeExtractionBlock, **options,
    )


@pytest.mark.parametrize("rounds", [-1, 1.2, True, False])
def test_invalid_rounds_do_not_change_the_schedule_silently(rounds):
    with pytest.raises(ValueError, match="rounds"):
        _memory(rounds)


def test_zero_rounds_and_numpy_counts_remain_supported():
    assert _memory(0).build().num_measurements == 9
    assert _memory(np.int64(3)).build() == _memory(3).build()


@pytest.mark.parametrize("name", ["p_1q", "p_2q", "p_meas", "p_reset", "p_idle"])
@pytest.mark.parametrize("rate", [-0.01, float("nan"), 1.1, True])
def test_invalid_noise_is_never_silently_omitted(name, rate):
    circuit = _memory().build()
    model = NoiseConfig(**{name: rate})
    injector = NoiseInjector.from_circuit_level_with_idling(model, list(range(circuit.num_qubits)))
    with pytest.raises(ValueError, match=name):
        Evaluation(circuit, noise_injector=injector)


def test_noise_config_is_checked_at_injection_and_keeps_valid_numeric_inputs():
    circuit = _memory().build()
    model = NoiseConfig(p_meas=Decimal("0.125"), p_reset=np.float64(0.25), p_idle=None)
    injector = NoiseInjector.from_circuit_level(model, [])
    expected = _memory(noise_params=NoiseConfig(p_meas=0.125, p_reset=0.25)).build()
    assert injector.inject_noise(circuit) == expected != circuit
    model.p_meas = -0.01
    with pytest.raises(ValueError, match="p_meas"):
        injector.inject_noise(circuit)
