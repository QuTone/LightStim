"""Regressions for distillation noise, decoding and calibration."""

from types import SimpleNamespace

import numpy as np
import pytest
import stim

from lightstim.protocols import ls_distillation, tg_distillation
from lightstim.protocols.tg_distillation import run_simulation


def test_tg_only_output_basis_change_is_noiseless():
    circuit, _, system = tg_distillation.build_distillation_circuit(d=3, rounds_init=1)
    noisy = tg_distillation.inject_noise(circuit, set(), p=0.001, p_injected=0, mode="full")
    ticks = [[]]
    for op in noisy.flattened():
        if op.name == "TICK":
            ticks.append([])
        else:
            ticks[-1].append(op)

    def targets(ops, name):
        return [t.value for op in ops if op.name == name for t in op.targets_copy()]

    data = set(system.data_indices)
    w0 = {q for q in data if system.index_to_owner_map[q] == "W0"}
    i = next(i for i, tick in enumerate(ticks) if targets(tick, "S"))
    layer = ticks[i]
    fold = [op for op in layer if op.name in {"S", "S_DAG", "CZ"}]
    assert {op.name for op in fold} == {"S", "S_DAG", "CZ"}
    assert {t.value for op in fold for t in op.targets_copy()} == w0
    assert not targets(layer, "DEPOLARIZE1")

    # All seven W-to-M CNOTs share this tick with the verification fold.
    pairs = targets(layer, "CX")
    assert set(pairs) == data - w0
    assert targets(layer, "DEPOLARIZE2") == pairs

    # Noise resumes on W0 during extraction. Both readout bases remain noisy.
    after = [op for tick in ticks[i + 1:] for op in tick]
    assert w0 <= set(targets(after, "DEPOLARIZE2"))
    assert w0 <= set(targets(after, "MX"))
    assert targets(after, "Z_ERROR") == targets(after, "MX")
    assert targets(after, "X_ERROR") == targets(after, "M")


def _two_observable_circuit() -> stim.Circuit:
    return stim.Circuit(
        """
        R 0 1
        X_ERROR(0.5) 0
        M 0 1
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-2]
        OBSERVABLE_INCLUDE(1) rec[-1]
        """
    )


@pytest.mark.parametrize(
    "protocol, rounds_arg",
    [(ls_distillation, "rounds"), (tg_distillation, "rounds_init")],
    ids=["ls", "tg"],
)
def test_calibration_propagates_decoder_failure_policy(monkeypatch, protocol, rounds_arg):
    captured = {}

    class FakePipeline:
        def __init__(self, *, decoder_config, **_):
            captured["config"] = decoder_config

        def run(self, _circuit):
            return SimpleNamespace(logical_error_rate=0.125)

    monkeypatch.setattr(protocol, "SimulationPipeline", FakePipeline)

    p_in = protocol.estimate_p_in(
        d=3,
        **{rounds_arg: 1},
        p_injected=1e-3,
        max_shots=1,
        decoder_name="mle-ilp",
        decoder_params={"time_limit": 0.25},
        on_decode_failure="discard",
    )

    assert p_in == 0.125
    assert captured["config"].name == "mle-ilp"
    assert captured["config"].params == {"time_limit": 0.25}
    assert captured["config"].on_decode_failure == "discard"


def test_transformed_tg_loop_rejects_a_physical_t_proxy():
    circuit = stim.Circuit("S[true-T] 0") + _two_observable_circuit()
    with pytest.raises(ValueError, match="true-T placeholder"):
        run_simulation(
            circuit=circuit, magic_qubits=set(), p=0.0, p_injected=0.0, mode="injection",
            T=[[0, 1], [1, 0]], ps_indices=[], target_indices=[0], decoder_name="mle-ilp",
            max_shots=4, num_workers=1,
        )


def test_transformed_tg_loop_does_not_overshoot_max_shots():
    transform = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    stats = run_simulation(
        circuit=_two_observable_circuit(),
        magic_qubits=set(),
        p=0.0,
        p_injected=0.0,
        mode="injection",
        T=transform,
        ps_indices=[],
        target_indices=[0],
        decoder_name="mle-ilp",
        max_shots=5,
        max_errors=100,
        num_workers=1,
        backend="cpu",
        batch_size=12,
        decoder_params={"time_limit": 1e-12},
        on_decode_failure="ignore",
    )

    assert stats.shots == 5


@pytest.mark.parametrize(
    "policy, expected_kept, expected_errors",
    [
        ("error", 12, 12),
        ("discard", 0, 0),
        ("ignore", 12, 0),
    ],
)
def test_transformed_tg_loop_honors_decode_failure_policy(
    policy, expected_kept, expected_errors
):
    # Swapping observables forces the custom transform loop. Its target is the
    # always-zero original observable 1, so trusting the zero timeout fallback
    # under "ignore" produces no errors; the other policies remain observable.
    transform = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    stats = run_simulation(
        circuit=_two_observable_circuit(),
        magic_qubits=set(),
        p=0.0,
        p_injected=0.0,
        mode="injection",
        T=transform,
        ps_indices=[],
        target_indices=[0],
        decoder_name="mle-ilp",
        max_shots=12,
        max_errors=100,
        num_workers=1,
        backend="cpu",
        batch_size=12,
        decoder_params={"time_limit": 1e-12},
        on_decode_failure=policy,
    )

    assert stats.shots == 12
    assert stats.post_selected_shots == expected_kept
    assert stats.errors == expected_errors


def test_transformed_tg_honors_the_same_detector_tags_as_identity():
    """Change the observable order only, keeping physical targets and filters."""
    from lightstim.ir.qec_system import QECSystem
    from lightstim.protocols import MemoryExperiment
    from lightstim.qec_code.surface_code.rotated import RotatedSurfaceCode, RotatedSurfaceCodeExtractionBlock

    system = QECSystem()
    system.add_patch(RotatedSurfaceCode(distance=3), name="A")
    system.add_patch(RotatedSurfaceCode(distance=3), name="B", offset=(10, 0))
    circuit = MemoryExperiment(
        qec_system=system, extraction_block_class=RotatedSurfaceCodeExtractionBlock,
        rounds=2, basis="Z", postselect_groups=["check", "check"],
    ).build()
    kwargs = dict(circuit=circuit, magic_qubits=set(), p=.002, p_injected=0., mode="full",
                  ps_indices=[], decoder_name="pymatching", max_shots=256, max_errors=256,
                  num_workers=1, batch_size=256, seed=42)
    native = run_simulation(**kwargs, T=np.eye(2), target_indices=[0])
    swapped = run_simulation(**kwargs, T=[[0, 1], [1, 0]], target_indices=[1])
    assert 0 < native.pre_decode_shots < native.shots
    for attr in ("shots", "pre_decode_shots", "post_selected_shots", "errors"):
        assert getattr(native, attr) == getattr(swapped, attr)


@pytest.mark.parametrize("key, bad", [("num_workers", 0), ("max_shots", -1), ("max_errors", False)])
def test_transformed_tg_rejects_invalid_budgets(key, bad):
    with pytest.raises(ValueError, match=key):
        run_simulation(_two_observable_circuit(), set(), 0., 0., "injection", [[0, 1], [1, 0]], [], [1],
                       decoder_name="pymatching", **{key: bad})
