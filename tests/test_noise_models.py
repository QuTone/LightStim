from types import SimpleNamespace

import pytest
import stim

from lightstim.ir.builder import CircuitBuilder
from lightstim.noise.config import NoiseConfig
from lightstim.noise.injector import NoiseInjector


def test_overlapping_gate_pairs_receive_noise_in_execution_order():
    clean = stim.Circuit("CX[layer] 0 1 0 2")
    injector = NoiseInjector.from_circuit_level(NoiseConfig(p_2q=0.05), [0, 1, 2])
    assert injector.inject_noise(clean) == stim.Circuit("""
        CX[layer] 0 1
        DEPOLARIZE2(0.05) 0 1
        CX[layer] 0 2
        DEPOLARIZE2(0.05) 0 2
    """)


def test_measure_reset_starts_an_active_lifetime_for_tagged_idle_noise():
    clean = stim.Circuit("MR 0\nTICK[SE_start]")
    injector = NoiseInjector.from_code_capacity(NoiseConfig(p_idle=0.25), [0])
    assert injector.inject_noise(clean) == clean + stim.Circuit("DEPOLARIZE1(0.25) 0")


def test_xz_biased_model_uses_z_dominant_gate_and_idle_channels():
    cfg = NoiseInjector.compute_XZ_biased_params(
        p_1q=0.01,
        p_2q=0.02,
        p_meas=0.0,
        p_reset=0.0,
        eta=0.1,
        p_idle=0.03,
    )

    assert cfg.custom_params["p_1q_z"] > cfg.custom_params["p_1q_x"]
    assert cfg.custom_params["p_2q_z"] > cfg.custom_params["p_2q_x"]
    assert cfg.custom_params["p_idle_z"] > cfg.custom_params["p_idle_x"]

    circuit = stim.Circuit(
        """
        R 0
        TICK[SE_start]
        H 0
        """
    )
    noisy = NoiseInjector.from_XZ_biased(cfg, [0]).inject_noise(circuit)

    assert not any(inst.name == "DEPOLARIZE1" for inst in noisy)
    assert any(
        inst.name == "X_ERROR"
        and inst.gate_args_copy()[0] == pytest.approx(cfg.custom_params["p_idle_x"])
        for inst in noisy
    )
    assert any(
        inst.name == "Z_ERROR"
        and inst.gate_args_copy()[0] == pytest.approx(cfg.custom_params["p_idle_z"])
        for inst in noisy
    )


def test_circuit_level_with_idling_adds_idle_noise_to_each_operated_moment():
    config = NoiseConfig(
        p_1q=0.01,
        p_2q=0.02,
        p_meas=0.03,
        p_reset=0.04,
        p_idle=0.05,
    )
    clean = stim.Circuit(
        """
        R 0 1 2
        TICK
        H 0
        TICK
        CX 0 1
        TICK
        M 0
        TICK
        H[noiseless] 1
        TICK
        X 0
        """
    )

    noisy = NoiseInjector.from_circuit_level_with_idling(
        config,
        [0, 1, 2],
    ).inject_noise(clean)

    assert noisy == stim.Circuit(
        """
        R 0 1 2
        X_ERROR(0.04) 0 1 2
        TICK
        H 0
        DEPOLARIZE1(0.01) 0
        DEPOLARIZE1(0.05) 1 2
        TICK
        CX 0 1
        DEPOLARIZE2(0.02) 0 1
        DEPOLARIZE1(0.05) 2
        TICK
        X_ERROR(0.03) 0
        M 0
        DEPOLARIZE1(0.05) 1 2
        TICK
        H[noiseless] 1
        TICK
        X 0
        DEPOLARIZE1(0.01) 0
        DEPOLARIZE1(0.05) 1 2
        """
    )
    assert noisy.without_noise() == clean


def test_moment_idling_uses_all_operations_in_a_moment():
    clean = stim.Circuit(
        """
        R 0 1 2
        TICK
        H 0
        X 1
        TICK
        M 0
        R 0
        TICK
        MPAD 0
        """
    )
    noisy = NoiseInjector.from_circuit_level_with_idling(
        NoiseConfig(p_idle=0.125),
        [0, 1, 2],
    ).inject_noise(clean)

    idle_errors = [
        instruction
        for instruction in noisy
        if instruction.name == "DEPOLARIZE1"
    ]
    assert [
        [target.value for target in instruction.targets_copy()]
        for instruction in idle_errors
    ] == [[2], [1, 2]]
    assert noisy.without_noise() == clean


def test_circuit_level_with_idling_recurses_into_repeat_blocks():
    clean = stim.Circuit(
        """
        R 0 1
        TICK
        REPEAT 2 {
            H 0
            TICK
        }
        """
    )
    noisy = NoiseInjector.from_circuit_level_with_idling(
        NoiseConfig(p_idle=0.125),
        [0, 1],
    ).inject_noise(clean)

    assert noisy == stim.Circuit(
        """
        R 0 1
        TICK
        REPEAT 2 {
            H 0
            DEPOLARIZE1(0.125) 1
            TICK
        }
        """
    )
    assert noisy.without_noise() == clean


def test_idling_repeat_boundaries_match_flattened_circuit():
    clean = stim.Circuit(
        """
        R 0 1 2
        TICK
        M 0
        REPEAT 2 {
            TICK
            R 0
        }
        TICK
        H 0
        """
    )
    config = NoiseConfig(p_idle=0.125)

    repeated = NoiseInjector.from_circuit_level_with_idling(
        config,
        [0, 1, 2],
    ).inject_noise(clean)
    flattened = NoiseInjector.from_circuit_level_with_idling(
        config,
        [0, 1, 2],
    ).inject_noise(clean.flattened())

    assert repeated.flattened() == flattened


def test_idling_repeat_without_tick_falls_back_to_exact_flattened_semantics():
    clean = stim.Circuit(
        """
        R 0 1
        TICK
        REPEAT 2 {
            H 0
        }
        TICK
        """
    )
    config = NoiseConfig(p_idle=0.125)

    repeated = NoiseInjector.from_circuit_level_with_idling(
        config,
        [0, 1],
    ).inject_noise(clean)
    flattened = NoiseInjector.from_circuit_level_with_idling(
        config,
        [0, 1],
    ).inject_noise(clean.flattened())

    assert repeated == flattened
    assert repeated.without_noise() == clean.flattened()
    assert sum(
        instruction.name == "DEPOLARIZE1" for instruction in repeated
    ) == 1


@pytest.fixture
def clean_memory():
    from lightstim.protocols import MemoryExperiment
    from lightstim.qec_code.surface_code.rotated import (
        RotatedSurfaceCode, RotatedSurfaceCodeExtractionBlock,
    )

    return MemoryExperiment(
        qec_patch=RotatedSurfaceCode(distance=3),
        extraction_block_class=RotatedSurfaceCodeExtractionBlock,
        rounds=3,
        live_boundary=True,
    ).build()


def test_idle_sweep_uses_the_current_rate_for_each_evaluation(clean_memory):
    from lightstim import Evaluation

    clean = clean_memory
    qubits = list(range(clean.num_qubits))
    config = NoiseConfig()
    injector = NoiseInjector.from_circuit_level_with_idling(config, qubits)
    ideal = Evaluation(clean, noise_injector=injector)
    config.p_idle = 0.125
    noisy = Evaluation(clean, noise_injector=injector)
    fresh = NoiseInjector.from_circuit_level_with_idling(config, qubits)
    assert noisy.circuit == fresh.inject_noise(clean)
    assert sum(op.name == "DEPOLARIZE1" for op in noisy.circuit.flattened()) == 24
    config.p_idle = 0
    assert injector.inject_noise(clean) == ideal.circuit == clean
    assert noisy.circuit != clean


def test_xz_idle_sweep_switches_between_biased_channels_and_fallback(clean_memory):
    config = NoiseConfig(p_idle=0.125)
    qubits = list(range(clean_memory.num_qubits))
    injector = NoiseInjector.from_XZ_biased(config, qubits)
    depolarizing = injector.inject_noise(clean_memory)
    assert sum(op.name == "DEPOLARIZE1" for op in depolarizing.flattened()) == 3
    config.custom_params.update(p_idle_x=0.05, p_idle_z=0.03)
    biased = injector.inject_noise(clean_memory)
    assert biased == NoiseInjector.from_XZ_biased(config, qubits).inject_noise(clean_memory)
    names = [op.name for op in biased.flattened()]
    assert names.count("X_ERROR") == names.count("Z_ERROR") == 3
    assert "DEPOLARIZE1" not in names
    config.custom_params.clear()
    assert injector.inject_noise(clean_memory) == depolarizing


@pytest.mark.parametrize("name,value", [
    ("p_1q", -0.1), ("p_2q", 1.1), ("p_idle", float("nan")),
    ("p_meas", True), ("p_reset", -0.1), ("eta", -1), ("eta", float("inf")),
])
def test_invalid_xz_inputs_cannot_silently_disable_channels(name, value):
    settings = dict(p_1q=0.1, p_2q=0.1, p_meas=0, p_reset=0, eta=0)
    settings[name] = value
    with pytest.raises(ValueError, match=name):
        NoiseInjector.compute_XZ_biased_params(**settings)


def test_xz_split_preserves_small_rates_with_numpy_bias():
    import numpy as np

    rates = NoiseInjector.compute_XZ_biased_params(
        1e-6, 1e-6, None, None, eta=np.float16(100), p_idle=1e-6,
    )
    for name, budget in (("p_1q", 1e-6), ("p_2q", 5e-7), ("p_idle", 1e-6)):
        assert rates.get(name + "_x") == pytest.approx(budget * 100 / 101)
        assert rates.get(name + "_z") == pytest.approx(budget / 101)
    assert rates.get("p_meas") == rates.get("p_reset") == 0


def test_xz_rates_are_validated_even_after_construction(clean_memory):
    config = NoiseInjector.compute_XZ_biased_params(0.1, 0.1, 0, 0, eta=0)
    assert config.get("p_1q_x") == 0 and config.get("p_1q_z") == 0.1
    config.custom_params["other"] = -1  # Not interpreted by the built-in model.
    injector = NoiseInjector.from_XZ_biased(config, [0])
    assert injector.inject_noise(clean_memory) != clean_memory
    config.custom_params["p_2q_x"] = -0.1
    with pytest.raises(ValueError, match="p_2q_x"):
        injector.inject_noise(clean_memory)


@pytest.mark.parametrize("initial_idle", [0, 0.125])
def test_idling_model_with_zero_idle_preserves_nested_repeat_blocks(initial_idle):
    clean = stim.Circuit(
        """
        REPEAT 2 {
            REPEAT 3 {
                H 0
                TICK
            }
        }
        """
    )

    config = NoiseConfig(p_1q=0.125, p_idle=initial_idle)
    injector = NoiseInjector.from_circuit_level_with_idling(config, [0])
    config.p_idle = 0
    noisy = injector.inject_noise(clean)

    assert isinstance(noisy[0], stim.CircuitRepeatBlock)
    outer_body = noisy[0].body_copy()
    assert isinstance(outer_body[0], stim.CircuitRepeatBlock)
    assert noisy.without_noise() == clean


def test_idling_nested_repeat_falls_back_to_exact_flattened_semantics():
    clean = stim.Circuit(
        """
        R 0 1
        TICK
        REPEAT 2 {
            REPEAT 3 {
                H 0
                TICK
            }
        }
        """
    )
    config = NoiseConfig(p_idle=0.125)

    nested = NoiseInjector.from_circuit_level_with_idling(
        config,
        [0, 1],
    ).inject_noise(clean)
    flattened = NoiseInjector.from_circuit_level_with_idling(
        config,
        [0, 1],
    ).inject_noise(clean.flattened())

    assert nested == flattened
    assert nested.without_noise() == clean.flattened()


def test_moment_idling_includes_qubits_measured_in_an_earlier_moment():
    clean = stim.Circuit(
        """
        R 0 1
        TICK
        M 0
        TICK
        H 1
        """
    )

    noisy = NoiseInjector.from_circuit_level_with_idling(
        NoiseConfig(p_idle=0.125),
        [0, 1],
    ).inject_noise(clean)

    idle_errors = [
        instruction
        for instruction in noisy
        if instruction.name == "DEPOLARIZE1"
    ]
    assert [
        [target.value for target in instruction.targets_copy()]
        for instruction in idle_errors
    ] == [[1], [0]]


def test_circuit_level_with_idling_noises_empty_tick_moments():
    clean = stim.Circuit(
        """
        R 0 1
        TICK
        TICK
        TICK[noiseless]
        """
    )
    noisy = NoiseInjector.from_circuit_level_with_idling(
        NoiseConfig(p_idle=0.125),
        [0, 1],
    ).inject_noise(clean)

    assert noisy == stim.Circuit(
        """
        R 0 1
        TICK
        DEPOLARIZE1(0.125) 0 1
        TICK
        TICK[noiseless]
        """
    )


def test_builder_circuit_level_with_idling_targets_non_data_qubits():
    # The builder's historical factory argument contains data qubits only.
    # Per-moment idling instead needs every physical qubit in the circuit.
    system = SimpleNamespace(
        data_coords=[(0, 0)],
        index_map={(0, 0): 0},
    )
    builder = CircuitBuilder(tracker=None, system_config=system)
    builder.circuit = stim.Circuit(
        """
        R 0 1
        TICK
        H 0
        """
    )

    noisy = builder.build_noisy_circuit(
        NoiseConfig(p_idle=0.125),
        noise_model="circuit_level_with_idling",
    )

    assert any(
        instruction.name == "DEPOLARIZE1"
        and [target.value for target in instruction.targets_copy()] == [1]
        for instruction in noisy
    )
