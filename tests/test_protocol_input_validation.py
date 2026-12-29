"""Validate active protocol inputs before a branch can silently skip them."""

from types import SimpleNamespace

import numpy as np
import pytest

from lightstim.noise import NoiseConfig
from lightstim.protocols import StateInjectionExperiment, ls_distillation, tg_distillation


@pytest.fixture(scope="module", params=[ls_distillation, tg_distillation], ids=["ls", "tg"])
def distillation(request):
    protocol = request.param
    circuit, _, system = protocol.build_distillation_circuit(3, 1)
    names = protocol.LS_MAGIC_NAMES if protocol is ls_distillation else protocol.TG_MAGIC_NAMES
    magic = {q for q in system.data_indices if system.index_to_owner_map[q] in names}
    return protocol, circuit, magic


@pytest.mark.parametrize("rate", [-1, np.nan, True, 1.01])
@pytest.mark.parametrize("mode", ["both", "injection"])
def test_distillation_rejects_invalid_injection_rate(distillation, rate, mode):
    protocol, circuit, magic = distillation
    with pytest.raises(ValueError, match="p_injected"):
        protocol.inject_noise(circuit, magic, p=0.001, p_injected=rate, mode=mode)


def test_distillation_only_uses_selected_channels(distillation):
    protocol, circuit, magic = distillation
    inject = protocol.inject_noise
    injected = inject(circuit, magic, p=np.nan, p_injected=0.125, mode="injection")
    assert injected != circuit
    assert injected == inject(circuit, magic, p=0, p_injected=0.125, mode="both")
    full = inject(circuit, magic, p=0.001, p_injected=np.nan, mode="full")
    assert full == inject(circuit, magic, p=0.001, p_injected=0, mode="both")


@pytest.mark.parametrize("rate", [-1, np.nan, True, 1.01])
def test_invalid_calibration_rate_cannot_disable_background(distillation, rate, monkeypatch):
    protocol, _, _ = distillation
    monkeypatch.setattr(protocol, "SimulationPipeline", lambda **_: pytest.fail("Unexpected simulation"))
    with pytest.raises(ValueError, match="p_background"):
        protocol.estimate_p_in(3, 1, p_injected=0, p_background=rate)


def test_explicit_background_overrides_scalar_in_calibration(distillation, monkeypatch):
    protocol, _, _ = distillation

    class Capture:
        def __init__(self, **kwargs):
            pass

        def run(self, circuit):
            assert "DEPOLARIZE2(0.125)" in str(circuit)
            return SimpleNamespace(logical_error_rate=0.0)

    monkeypatch.setattr(protocol, "SimulationPipeline", Capture)
    assert protocol.estimate_p_in(
        3, 1, p_injected=0, p_background=np.nan, background_noise=NoiseConfig(p_2q=0.125),
    ) == 0.0


@pytest.mark.parametrize("rounds", [-1, False, True, 0.5, np.nan])
def test_state_injection_rejects_invalid_optional_extraction(rounds):
    with pytest.raises(ValueError, match="rounds"):
        StateInjectionExperiment(rounds=rounds)


def test_state_injection_supports_zero_and_numpy_integer_rounds():
    zero = StateInjectionExperiment(rounds=0).build()
    one = StateInjectionExperiment(rounds=np.int64(1)).build()
    assert zero.num_measurements < one.num_measurements
