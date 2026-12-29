"""
Tests for benchmarks/memory/run_memory.py

Three layers:
  1. Unit: build_circuit() for every code/noise-model/basis combination (no simulation)
  2. Unit: decoder config, checkpointing key stability
  3. Integration: CLI end-to-end with tiny shot counts (max_shots=300, max_errors=3)

GPU tests are skipped unless CUDA is available.
All tests are designed to complete in < 2 minutes total on a CPU machine.
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
RUNNER = REPO / "benchmarks" / "memory" / "run_memory.py"
PYTHON = Path(sys.executable)              # the running interpreter, not a hardcoded venv

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks" / "memory"))

from run_memory import (
    COLOR_SE_CIRCUITS,
    _BB_CONFIGS,
    _HGP_CONFIGS,
    _SHYPS_CONFIGS,
    _make_code,
    _RESULT_COLUMNS,
    _TOPO_CODES,
    _apply_decoder_overrides,
    _bp_columns,
    _decoder_config,
    _ensure_result_schema,
    _task_key,
    build_circuit,
)


# ── helpers ───────────────────────────────────────────────────────────────────

def _has_cuda() -> bool:
    try:
        import subprocess
        r = subprocess.run(["nvidia-smi"], capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


def _has_bposd() -> bool:
    """The CUDA-Q registration alone does not provide the CPU implementation."""
    from lightstim.simulation.decoder_backend.registry import get_decoder
    try:
        get_decoder("bposd", backend="cpu")
    except (ImportError, ValueError):
        return False
    return True


def _has_mwpf() -> bool:
    try:
        from lightstim.simulation.decoder_backend.registry import list_decoders
        return "mwpf" in list_decoders()
    except Exception:
        return False


# ── Layer 1: circuit building ─────────────────────────────────────────────────

@pytest.mark.parametrize("code,dist", [
    ("rotated_sc",   3),
    ("rotated_sc_defect", 3),
    ("unrotated_sc", 3),
    ("toric",        3),
    ("color",        3),
    ("xzzx_sc",      3),
])
def test_build_circuit_topo(code, dist):
    circuit, n_data, n_total, k = build_circuit(code, dist, p=1e-2)
    assert circuit.num_qubits > 0
    assert n_data > 0
    assert n_total >= n_data
    assert circuit.num_detectors > 0
    assert circuit.num_observables > 0


@pytest.mark.parametrize("code", sorted(_BB_CONFIGS.keys()))
def test_build_circuit_bb(code):
    d = _BB_CONFIGS[code]["d"]
    circuit, n_data, n_total, k = build_circuit(code, d, p=1e-2)
    assert circuit.num_qubits > 0
    assert k > 1  # BB codes are high-rate


@pytest.mark.parametrize(
    "code_name,expected_n_data,expected_n_total,expected_k",
    [
        ("hgp_13_1_3", 13, 25, 1),
        ("hgp_18_2_3", 18, 36, 2),
        ("hgp_225_9_4", 225, 441, 9),
    ],
)
@pytest.mark.parametrize("basis", ["Z", "X"])
def test_build_circuit_hgp(
    code_name,
    expected_n_data,
    expected_n_total,
    expected_k,
    basis,
):
    cfg = _HGP_CONFIGS[code_name]
    circuit, n_data, n_total, k = build_circuit(
        code_name,
        cfg["d"],
        p=1e-2,
        basis=basis,
        se_circuit=cfg["se_circuit"],
    )

    assert n_data == expected_n_data
    assert n_total == expected_n_total
    assert k == expected_k
    assert circuit.num_detectors > 0
    assert circuit.num_observables == k
    dem = circuit.detector_error_model()
    assert dem.num_detectors == circuit.num_detectors
    assert dem.num_observables == k


def test_hgp_rejects_unknown_se_circuit():
    with pytest.raises(ValueError, match="Unknown HGP SE circuit"):
        build_circuit(
            "hgp_225_9_4",
            4,
            p=1e-2,
            se_circuit="not_a_schedule",
        )


@pytest.mark.parametrize("code_name", sorted(_SHYPS_CONFIGS))
def test_shyps_cli_instances_use_dedicated_extraction(code_name):
    from lightstim.ir.qec_system import QECSystem
    from lightstim.qec_code.shyps import SHYPSCodeExtractionBlock

    cfg = _SHYPS_CONFIGS[code_name]
    patch, block_cls = _make_code(code_name, cfg["d"])
    assert patch.num_data_qubits == (2**cfg["r"] - 1)**2
    assert patch.num_logicals == cfg["r"]**2
    assert block_cls is SHYPSCodeExtractionBlock
    system = QECSystem()
    system.add_patch(patch, name="shyps")
    block = block_cls(system)
    assert block.depth_x == block.depth_z == 3


@pytest.mark.parametrize("basis", ["X", "Z"])
def test_shyps_cli_memory_uses_native_full_detector_pipeline(basis):
    from lightstim.noise.config import NoiseConfig
    from lightstim.protocols.memory import MemoryExperiment
    from lightstim.qec_code.shyps import SHYPSCode

    circuit, n, total, k = build_circuit(
        "shyps_49_9_4", 4, .001, basis=basis, rounds=2,
        p_idle=0, p_1q=0,
    )
    native = MemoryExperiment(
        qec_patch=SHYPSCode(3), basis=basis, rounds=2,
        noise_params=NoiseConfig(p_2q=.001, p_meas=.001, p_reset=.001),
    ).build()
    assert circuit == native
    assert (n, total, k) == (49, 147, 9)
    assert circuit.detector_error_model().num_observables == 9
    assert not circuit.without_noise().compile_detector_sampler(seed=71).sample(
        32, append_observables=True,
    ).any()


def test_shyps_rejects_inconsistent_distance_or_schedule():
    with pytest.raises(ValueError, match="fixed distance"):
        _make_code("shyps_49_9_4", 3)
    with pytest.raises(ValueError, match="Unknown SHYPS SE"):
        _make_code("shyps_49_9_4", 4, "independent")


def test_build_circuit_xzzx_gets_checkerboard_basis():
    """build_circuit must wire the checkerboard map for xzzx_sc: without it the
    circuit still builds but degenerates to 16 detectors / distance 1."""
    circuit, *_ = build_circuit("xzzx_sc", 3, p=1e-2)
    assert circuit.num_detectors == 24
    assert len(circuit.shortest_graphlike_error()) == 3


def test_build_circuit_rotated_defect_is_pymatching_compatible():
    circuit, n_data, n_total, k = build_circuit(
        "rotated_sc_defect",
        3,
        p=1e-3,
        se_circuit="alternating_defect_gauges",
    )

    assert n_data == 9
    assert n_total == 17
    assert k == 1
    circuit.detector_error_model(decompose_errors=True)
    assert len(circuit.shortest_graphlike_error()) == 2


def test_defect_memory_reports_only_the_complete_experiment_rate(tmp_path):
    output = tmp_path / "defect.csv"
    subprocess.run([str(PYTHON), str(RUNNER), "--codes", "rotated_sc_defect",
                    "--distances", "3", "--rounds", "1", "--p-values", "0", "--basis", "Z",
                    "--max-shots", "4", "--num-workers", "1", "--output", str(output)],
                   check=True)
    row, = pd.read_csv(output).to_dict("records")
    assert row["shots"] == row["accepted"] == 4
    assert row["block_failure_probability"] == 0
    assert pd.isna(row["logical_failure_rate_per_round"])
    assert pd.isna(row["logical_failure_rate_per_round_se"])


@pytest.mark.parametrize("noise_model", ["circuit_level", "phenomenological", "code_capacity"])
def test_build_circuit_noise_models(noise_model):
    circuit, *_ = build_circuit("rotated_sc", 3, p=1e-2, noise_model=noise_model)
    assert circuit.num_qubits > 0


@pytest.mark.parametrize("basis", ["Z", "X"])
def test_build_circuit_bases(basis):
    circuit, *_ = build_circuit("rotated_sc", 3, p=1e-2, basis=basis)
    assert circuit.num_qubits > 0


def test_build_circuit_custom_rounds():
    # rounds != distance should still build without error
    circuit, *_ = build_circuit("rotated_sc", 3, p=1e-2, rounds=5)
    assert circuit.num_qubits > 0


@pytest.mark.parametrize("basis", ["X", "Z"])
@pytest.mark.parametrize("noise_model", ["circuit_level", "phenomenological", "code_capacity"])
def test_bacon_shor_projection_preserves_physics_and_distance(basis, noise_model):
    import stim
    from lightstim.noise.config import NoiseConfig
    from lightstim.protocols.memory import MemoryExperiment
    from lightstim.qec_code.bacon_shor import BaconShorCode, BaconShorCodeExtractionBlock

    full, n_data, n_total, k = build_circuit(
        "bacon_shor", 3, .001, basis=basis, noise_model=noise_model)
    native = MemoryExperiment(
        qec_patch=BaconShorCode(distance=3), extraction_block_class=BaconShorCodeExtractionBlock,
        basis=basis, rounds=3, noise_model=noise_model,
        noise_params=NoiseConfig(p_idle=.001, p_1q=.001, p_2q=.001, p_meas=.001, p_reset=.001),
    ).build()
    assert full == native
    selected, *_ = build_circuit(
        "bacon_shor", 3, .001, basis=basis, noise_model=noise_model, detector_basis=basis)
    assert (n_data, n_total, k) == (9, 21, 1)
    assert 0 < selected.num_detectors < full.num_detectors
    physical = []
    for circuit in (full, selected):
        out = stim.Circuit()
        for op in circuit.flattened():
            if op.name != "DETECTOR":
                out.append(op)
        physical.append(out)
    assert physical[0] == physical[1]
    dem = selected.detector_error_model(decompose_errors=False)
    assert all(sum(t.is_relative_detector_id() for t in op.targets_copy()) <= 2
               for op in dem.flattened() if op.type == "error")
    assert len(dem.shortest_graphlike_error(ignore_ungraphlike_errors=False)) == 3
    assert not selected.without_noise().compile_detector_sampler(seed=71).sample(
        32, append_observables=True).any()


def test_bacon_shor_no_idle_memory_has_distance_d():
    # Check the reference experiment's fault distance without requiring local
    # benchmark assets. Projection gives a lower bound; a physical full-model
    # logical-fault witness gives an upper bound.
    for distance in (3, 5, 7, 9):
        full, *_ = build_circuit("bacon_shor", distance, .001, p_idle=0, p_1q=0)
        selected, *_ = build_circuit(
            "bacon_shor", distance, .001, p_idle=0, p_1q=0, detector_basis="Z")
        dem = selected.detector_error_model(decompose_errors=False)
        lower = len(dem.shortest_graphlike_error(ignore_ungraphlike_errors=False))
        witness = full.detector_error_model().shortest_graphlike_error(
            ignore_ungraphlike_errors=True)
        physical = full.explain_detector_error_model_errors(
            dem_filter=witness, reduce_to_one_representative_error=True)
        assert lower == len(witness) == len(physical) == distance
        assert all(error.circuit_error_locations for error in physical)


@pytest.mark.parametrize("basis", ["X", "Z"])
def test_subsystem_surface_native_memory_and_full_detector_mwpm(basis):
    import stim
    from lightstim.noise.config import NoiseConfig
    from lightstim.protocols.memory import MemoryExperiment
    from lightstim.qec_code.subsystem_surface import SubsystemSurfaceCode

    circuit, n_data, n_total, k = build_circuit(
        "subsystem_surface", 3, .001, basis=basis, p_idle=0, p_1q=0,
        se_circuit="dedicated")
    native = MemoryExperiment(
        qec_patch=SubsystemSurfaceCode(distance=3), basis=basis, rounds=3,
        noise_params=NoiseConfig(p_2q=.001, p_meas=.001, p_reset=.001),
    ).build()
    assert circuit == native
    assert (n_data, n_total, k) == (21, 45, 1)
    assert circuit.num_detectors == 52
    # Strict decomposition succeeds on all automatic detectors. No projection
    # or ignore_decomposition_failures fallback is needed for this schedule.
    dem = circuit.detector_error_model(decompose_errors=True)
    for op in dem.flattened():
        if op.type == "error":
            component_size = 0
            for target in [*op.targets_copy(), stim.target_separator()]:
                if target.is_separator():
                    assert component_size <= 2
                    component_size = 0
                component_size += target.is_relative_detector_id()
    assert len(circuit.shortest_graphlike_error()) == 3


@pytest.mark.parametrize("code,basis,detectors", [
    ("bacon_shor", "X", "Z"), ("bacon_shor", "Z", "Y"), ("rotated_sc", "Z", "Z"),
])
def test_rejects_unsupported_detector_projection(code, basis, detectors):
    with pytest.raises(ValueError, match="detector_basis"):
        build_circuit(code, 3, .001, basis=basis, detector_basis=detectors)


@pytest.mark.parametrize("se_circuit", list(COLOR_SE_CIRCUITS))
def test_build_circuit_color_se_circuits(se_circuit):
    circuit, n_data, n_total, k = build_circuit(
        "color",
        3,
        p=1e-2,
        basis="X",
        se_circuit=se_circuit,
    )
    assert circuit.num_qubits > 0
    assert circuit.num_detectors > 0
    assert circuit.num_observables == 1
    assert n_total >= n_data > 0
    assert k == 1


@pytest.mark.parametrize(
    "se_circuit",
    [
        "space_multiplexing",
        "bell_multiplexing",
        "bell_flagging",
        "time_multiplexing",
    ],
)
def test_build_circuit_color_y_basis(se_circuit):
    circuit, *_ = build_circuit(
        "color",
        3,
        p=1e-2,
        basis="Y",
        se_circuit=se_circuit,
    )
    assert circuit.num_detectors > 0
    assert circuit.num_observables == 1


def test_build_circuit_middle_out_rejects_y_basis():
    with pytest.raises(ValueError, match="supports basis X, Z"):
        build_circuit(
            "color",
            3,
            p=1e-2,
            basis="Y",
            se_circuit="middle_out",
        )


# ── Layer 2: decoder config + checkpointing ───────────────────────────────────

@pytest.mark.parametrize(
    "name",
    ["pymatching", "mwpf", "cpu_bposd", "mle-ilp", "ionq-beam-search",
     "relay-bp", "ldpc-bp", "bplsd", "vibe", "tesseract"],
)
def test_decoder_config_cpu(name):
    cfg = _decoder_config(name)
    assert cfg.backend == "cpu"
    assert cfg.name is not None


@pytest.mark.parametrize("route", [
    {"window": 3, "commit": 1}, {"method": "sector_passing"}, {"partition": [0, 1]},
])
def test_cpu_bposd_route_overrides_only_remove_incompatible_presets(route):
    cfg = _decoder_config("bposd")
    _apply_decoder_overrides(cfg, route)
    assert cfg.params["max_iterations"] == 1000 and cfg.params["precision"] == "f64"
    if "window" in route:
        assert cfg.params["osd_order"] == 0 and cfg.params["osd_method"] == "osd_0"
    else:
        assert not {"bp_method", "osd_order", "osd_method"} & cfg.params.keys()
    # Invalid explicit settings must reach validation rather than vanish.
    explicit = _decoder_config("bposd")
    _apply_decoder_overrides(explicit, {**route, "osd_order": 4})
    assert explicit.params["osd_order"] == 4


def test_cpu_bp_overrides_replace_only_presets():
    cpu = _decoder_config("bposd")
    assert cpu.params["ms_scaling_factor"] == 0.875
    _apply_decoder_overrides(cpu, {
        "min_sum_normalization": 0.75, "check_update": "MinSum",
        "max_iter": 45, "osd_method": "osd_0",
    })
    assert cpu.params == {
        "precision": "f64", "min_sum_normalization": 0.75, "check_update": "MinSum",
        "max_iter": 45, "osd_method": "osd_0", "osd_order": 0,
    }
    assert _bp_columns(cpu) == {"max_iterations": 45, "osd_order": 0, "ms_scaling_factor": 0.75}
    cpu = _decoder_config("bposd", ms_scaling_factor=0)
    with pytest.warns(UserWarning, match="fixed"):
        _apply_decoder_overrides(cpu, {})
    assert cpu.params["ms_scaling_factor"] == 0.875


@pytest.mark.parametrize("name", ["bplsd", "vibe", "pymatching"])
def test_no_spurious_bposd_presets(name):
    assert _bp_columns(_decoder_config(name)) == {
        "max_iterations": None, "osd_order": None, "ms_scaling_factor": None,
    }


def test_native_relay_checkpoint_is_distinct_from_prediction_only_adapter():
    import json

    old = dict(decoder_name="relay-bp", backend="cpu", decoder_params="{}")
    cfg = _decoder_config("relay-bp")
    current = {**old, "decoder_params": json.dumps(cfg.params, sort_keys=True)}
    assert _task_key(current) != _task_key(old)
    _apply_decoder_overrides(cfg, {"seed": 29})
    assert cfg.params["seed"] == 29


def test_decoder_config_gpu():
    cfg = _decoder_config("gpu_bposd")
    assert cfg.backend == "gpu"
    assert cfg.params["ms_scaling_factor"] == 0


def test_mle_decoder_config_propagates_budget_and_failure_policy():
    cfg = _decoder_config(
        "mle-ilp", mle_time_limit=1.25, on_decode_failure="discard"
    )
    assert cfg.params == {"time_limit": 1.25}
    assert cfg.on_decode_failure == "discard"


def test_task_key_excludes_result_columns():
    """Result columns must not affect the task key (checkpointing correctness)."""
    base = {
        "code": "rotated_sc", "distance": 3, "p": 1e-3,
        "basis": "Z", "rounds": 3, "noise_model": "circuit_level",
        "se_circuit": "default", "decoder_name": "pymatching",
    }
    with_results = {**base,
                    "shots": 1000, "errors": 10, "logical_error_rate": 0.01,
                    "seconds": 5.0, "n_data": 9, "n_total": 17, "k": 1,
                    "layout": "code_default", "block_class": "code_default"}
    assert _task_key(base) == _task_key(with_results)


def test_task_key_distinguishes_inputs():
    """Different inputs must produce different keys."""
    a = {"code": "rotated_sc", "distance": 3, "p": 1e-3,
         "basis": "Z", "rounds": 3, "se_circuit": "default",
         "noise_model": "circuit_level", "decoder_name": "pymatching"}
    b = {**a, "distance": 5}
    assert _task_key(a) != _task_key(b)


def test_task_key_distinguishes_mle_budget_and_failure_policy():
    base = {
        "code": "rotated_sc", "distance": 3, "p": 1e-3,
        "basis": "Z", "rounds": 3, "se_circuit": "default",
        "noise_model": "circuit_level", "decoder_name": "mle-ilp",
        "decoder_time_limit": 0.0, "on_decode_failure": "error",
    }
    assert _task_key(base) != _task_key({**base, "decoder_time_limit": 1.0})
    assert _task_key(base) != _task_key({**base, "on_decode_failure": "discard"})


def test_legacy_result_schema_adds_decoder_metadata(tmp_path):
    path = tmp_path / "legacy.csv"
    old_columns = [
        column for column in _RESULT_COLUMNS
        if column not in {"decoder_params", "decoder_time_limit", "on_decode_failure"}
    ]
    pd.DataFrame([{column: 0 for column in old_columns}]).to_csv(path, index=False)

    _ensure_result_schema(path)

    migrated = pd.read_csv(path)
    assert list(migrated.columns) == _RESULT_COLUMNS
    assert migrated["decoder_time_limit"].iloc[0] == 0.0
    assert migrated["on_decode_failure"].iloc[0] == "error"
    assert migrated["decoder_params"].iloc[0] == "{}"


def test_task_key_distinguishes_color_se_circuits():
    a = {
        "code": "color",
        "distance": 3,
        "p": 1e-3,
        "basis": "Z",
        "rounds": 3,
        "se_circuit": "space_multiplexing",
        "noise_model": "circuit_level",
        "decoder_name": "mwpf",
    }
    b = {**a, "se_circuit": "bell_multiplexing"}
    assert _task_key(a) != _task_key(b)


def test_plot_keeps_color_se_circuits_separate():
    plt = pytest.importorskip("matplotlib.pyplot")
    pytest.importorskip("seaborn")
    from plot_memory import plot_ler_vs_p

    rows = []
    for se_circuit, scale in [
        ("space_multiplexing", 1.0),
        ("bell_flagging", 2.0),
    ]:
        for p in [1e-3, 2e-3]:
            rows.append({
                "code": "color",
                "distance": 3,
                "p": p,
                "basis": "Z",
                "rounds": 3,
                "se_circuit": se_circuit,
                "noise_model": "circuit_level",
                "decoder_name": "mwpf",
                "logical_error_rate": p * scale,
            })

    fig, ax = plt.subplots()
    plot_ler_vs_p(pd.DataFrame(rows), ax)
    assert len(ax.lines) == 2
    assert {line.get_label() for line in ax.lines} == {
        "color space_multiplexing d=3 Z mwpf",
        "color bell_flagging d=3 Z mwpf",
    }
    plt.close(fig)


def test_plot_keeps_decoder_parameters_separate():
    plt = pytest.importorskip("matplotlib.pyplot")
    pytest.importorskip("seaborn")
    from plot_memory import plot_ler_vs_p

    rows = [dict(code="shyps_49_9_4", distance=4, p=p,
                 decoder_name="relay-bp", decoder_params=params,
                 logical_error_rate=p)
            for p in (.001, .002)
            for params in ('{"num_sets": 4}', '{"num_sets": 8}')]
    fig, ax = plt.subplots()
    plot_ler_vs_p(pd.DataFrame(rows), ax)
    assert len(ax.lines) == 2
    assert len({line.get_label() for line in ax.lines}) == 2
    plt.close(fig)


# ── Layer 3: CLI integration ───────────────────────────────────────────────────

def _run_cli(args: list, tmp_out: Path, timeout: int = 90) -> subprocess.CompletedProcess:
    cmd = [str(PYTHON), str(RUNNER)] + args + ["--output", str(tmp_out)]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def test_cli_rotated_sc(tmp_path):
    out = tmp_path / "rotated_sc.csv"
    r = _run_cli(["--codes", "rotated_sc", "--distances", "3",
                  "--p-values", "5e-3", "--max-shots", "300", "--max-errors", "3"], out)
    assert r.returncode == 0, r.stderr
    df = pd.read_csv(out)
    assert len(df) == 1
    assert df["code"].iloc[0] == "rotated_sc"
    assert set(["noise_model", "shots", "errors", "logical_error_rate"]).issubset(df.columns)


def test_cli_both_bases(tmp_path):
    out = tmp_path / "both_bases.csv"
    r = _run_cli(["--codes", "rotated_sc", "--distances", "3",
                  "--p-values", "5e-3", "--basis", "Z", "X",
                  "--max-shots", "300", "--max-errors", "3"], out)
    assert r.returncode == 0, r.stderr
    df = pd.read_csv(out)
    assert len(df) == 2
    assert set(df["basis"]) == {"Z", "X"}


def test_cli_noise_model_phenomenological(tmp_path):
    out = tmp_path / "phenom.csv"
    r = _run_cli(["--codes", "rotated_sc", "--distances", "3",
                  "--p-values", "5e-3", "--noise-model", "phenomenological",
                  "--max-shots", "300", "--max-errors", "3"], out)
    assert r.returncode == 0, r.stderr
    df = pd.read_csv(out)
    assert df["noise_model"].iloc[0] == "phenomenological"


def test_cli_checkpoint_resume(tmp_path):
    """Second identical run must skip all tasks (no duplicate rows)."""
    out = tmp_path / "checkpoint.csv"
    cmd_args = ["--codes", "rotated_sc", "--distances", "3",
                "--p-values", "5e-3", "--max-shots", "300", "--max-errors", "3"]
    r1 = _run_cli(cmd_args, out)
    assert r1.returncode == 0, r1.stderr

    r2 = _run_cli(cmd_args, out)
    assert r2.returncode == 0, r2.stderr
    assert "skipping" in r2.stdout or "0 to run" in r2.stdout

    df = pd.read_csv(out)
    assert len(df) == 1  # no duplicates appended


def test_cli_bacon_shor_uses_shared_checkpoint_and_explicit_noise(tmp_path):
    out = tmp_path / "memory.csv"
    args = ["--codes", "bacon_shor", "--distances", "3", "--basis", "Z", "X",
            "--p-values", ".001", "--max-shots", "100", "--max-errors", "101",
            "--batch-size", "100", "--num-workers", "1"]
    for extra in ([], [], ["--p-idle", "0", "--p-1q", "0"]):
        result = _run_cli(args + extra, out)
        assert result.returncode == 0, result.stderr
    rows = pd.read_csv(out)
    assert len(rows) == 4
    assert (rows.detector_basis == rows.basis).all()
    assert set(rows.p_idle) == {0, .001}
    assert set(rows.p_1q) == {0, .001}
    assert (rows.shots == 100).all()
    assert set(rows.se_circuit) == {"dedicated"}
    assert set(rows.block_class) == {"BaconShorCodeExtractionBlock"}


def test_cli_subsystem_surface_defaults_to_complete_cycles_and_all_detectors(tmp_path):
    out = tmp_path / "memory.csv"
    result = _run_cli([
        "--codes", "subsystem_surface", "--distances", "3", "--basis", "Z", "X",
        "--p-values", ".001", "--p-idle", "0", "--p-1q", "0",
        "--max-shots", "100", "--max-errors", "101", "--batch-size", "100",
        "--num-workers", "1",
    ], out)
    assert result.returncode == 0, result.stderr
    rows = pd.read_csv(out)
    assert len(rows) == 2
    assert (rows.rounds == rows.distance).all()
    assert (rows.detector_basis == "all").all()
    assert (rows.shots == 100).all()
    assert set(rows.se_circuit) == {"dedicated"}
    assert set(rows.block_class) == {"SubsystemSurfaceCodeExtractionBlock"}


@pytest.mark.skipif(not _has_bposd(), reason="CPU BP+OSD not installed")
def test_cli_shyps_defaults_and_decoder_parameter_checkpoint(tmp_path):
    import json

    out = tmp_path / "shyps.csv"
    args = ["--codes", "shyps_49_9_4", "--basis", "Z", "X",
            "--p-values", ".001", "--max-shots", "16", "--max-errors", "17",
            "--batch-size", "16", "--num-workers", "1", "--osd-order", "0",
            "--max-iterations", "20"]
    for params in ('{"ms_scaling_factor": 0.5}', '{"ms_scaling_factor":0.5}',
                   '{"ms_scaling_factor":0.75}'):
        result = _run_cli(args + ["--decoder-params", params], out)
        assert result.returncode == 0, result.stderr
    rows = pd.read_csv(out)
    assert len(rows) == 4  # equivalent JSON resumes; changed parameters run again
    assert set(rows.basis) == {"X", "Z"}
    assert (rows.rounds == 4).all()
    assert (rows.distance == 4).all()
    assert (rows.decoder_name == "bposd").all()
    assert (rows.backend == "cpu").all()
    assert (rows.detector_basis == "all").all()
    assert (rows.block_class == "SHYPSCodeExtractionBlock").all()
    assert (rows.shots == 16).all()
    assert (rows.k == 9).all()
    assert {json.loads(s)["ms_scaling_factor"] for s in rows.decoder_params} == {0.5, 0.75}
    assert set(rows.ms_scaling_factor) == {0.5, 0.75}


@pytest.mark.parametrize("params", ['[]', 'null', '{bad}', '{"x":NaN}'])
def test_cli_rejects_invalid_decoder_parameters(tmp_path, params):
    result = _run_cli(["--codes", "shyps_49_9_4", "--decoder-params", params],
                      tmp_path / "invalid.csv")
    assert result.returncode != 0
    assert "--decoder-params" in result.stderr


def test_cli_shyps_reports_incompatible_mwpm(tmp_path):
    out = tmp_path / "unsupported.csv"
    result = _run_cli([
        "--codes", "shyps_49_9_4", "--decoder", "pymatching",
        "--p-values", ".001", "--rounds", "2", "--num-workers", "1",
        "--max-shots", "1", "--max-errors", "2",
    ], out)
    assert result.returncode != 0
    assert "cannot be decomposed for PyMatching" in result.stderr
    assert not out.exists()


def test_cli_mle_parameter_override_records_effective_budget(tmp_path):
    import json

    out = tmp_path / "mle.csv"
    result = _run_cli([
        "--codes", "shyps_49_9_4", "--decoder", "mle-ilp",
        "--decoder-params", '{"time_limit": 0.25}',
        "--p-values", ".001", "--rounds", "2", "--num-workers", "1",
        "--max-shots", "1", "--max-errors", "2", "--batch-size", "1",
    ], out)
    assert result.returncode == 0, result.stderr
    row = pd.read_csv(out).iloc[0]
    assert row.decoder_time_limit == 0.25
    assert json.loads(row.decoder_params)["time_limit"] == 0.25
    assert "0.25s/shot" in result.stdout


def test_legacy_checkpoint_keeps_uniform_noise_defaults(tmp_path):
    from run_memory import _load_done_keys

    row = dict(code="rotated_sc", distance=3, p=.001, basis="Z", rounds=3,
               se_circuit="default", noise_model="circuit_level", decoder_name="pymatching")
    out = tmp_path / "old.csv"
    pd.DataFrame([row]).to_csv(out, index=False)
    assert _task_key(row) in _load_done_keys(out)
    assert _task_key({**row, "p_idle": 0}) not in _load_done_keys(out)
    assert _task_key({**row, "detector_basis": "Z"}) not in _load_done_keys(out)


def test_historical_gpu_checkpoint_requires_recorded_bp_tuning(tmp_path):
    import json
    from run_memory import _load_done_keys

    old = dict(code="bb_72_12_6", distance=6, p=.001, basis="Z", rounds=6,
               noise_model="circuit_level", decoder_name="gpu_bposd",
               osd_order=10, max_iterations=10000)
    preset = _decoder_config("bposd", 10, 10000, backend="gpu")
    new = {**old, "decoder_name": "bposd", "backend": "gpu",
           "decoder_params": json.dumps(preset.params, sort_keys=True)}
    path = tmp_path / "gpu.csv"
    pd.DataFrame([old]).to_csv(path, index=False)
    assert _task_key(new) in _load_done_keys(path)
    del old["max_iterations"]
    pd.DataFrame([old]).to_csv(path, index=False)
    assert _task_key(new) not in _load_done_keys(path)


def test_cli_resumes_historical_memory_csv(tmp_path):
    out = tmp_path / "memory.csv"
    # Header from the original rotated_sc_pymatching benchmark.
    out.write_text(
        "code,distance,p,basis,rounds,noise_model,decoder_name,shots,errors,"
        "logical_error_rate,seconds,n_data,n_total,k,lab_note\n"
        "rotated_sc,3,0.001,Z,3,circuit_level,pymatching,100,0,0,1,9,17,1,keep me\n"
    )
    args = ["--codes", "rotated_sc", "--distances", "3", "--p-values", ".001",
            "--max-shots", "1", "--max-errors", "1", "--num-workers", "1", "--batch-size", "1"]
    result = _run_cli(args, out)
    assert result.returncode == 0, result.stderr
    assert "0 to run" in result.stdout
    assert pd.read_csv(out).lab_note.tolist() == ["keep me"]
    result = _run_cli(args + ["--seed", "7"], out)
    assert result.returncode == 0, result.stderr
    assert pd.read_csv(out).shots.tolist() == [100, 1]


def test_plot_keeps_idle_overrides_separate_across_p():
    plt = pytest.importorskip("matplotlib.pyplot")
    pytest.importorskip("seaborn")
    from plot_memory import plot_ler_vs_p

    rows = [dict(code="bacon_shor", distance=3, p=p, p_idle=p if mode == "sweep" else .001,
                 p_idle_mode=mode,
                 detector_basis="Z", logical_error_rate=p)
            for p in (.001, .002) for mode in ("sweep", "fixed")]
    fig, ax = plt.subplots()
    plot_ler_vs_p(pd.DataFrame(rows), ax)
    assert len(ax.lines) == 2
    assert all(len(line.get_xdata()) == 2 for line in ax.lines)
    plt.close(fig)


@pytest.mark.skipif(not _has_mwpf(), reason="mwpf decoder unavailable")
def test_cli_color_se_circuits(tmp_path):
    out = tmp_path / "color.csv"
    r = _run_cli(
        [
            "--codes", "color",
            "--distances", "3",
            "--p-values", "5e-3",
            "--basis", "X",
            "--color-se-circuits",
            "space_multiplexing",
            "bell_multiplexing",
            "--decoder", "mwpf",
            "--max-shots", "30",
            "--max-errors", "1",
            "--batch-size", "10",
            "--num-workers", "1",
        ],
        out,
    )
    assert r.returncode == 0, r.stderr
    df = pd.read_csv(out)
    assert len(df) == 2
    assert set(df["se_circuit"]) == {
        "space_multiplexing",
        "bell_multiplexing",
    }
    assert set(df["layout"]) == {"superdense"}
    assert set(df["block_class"]) == {
        "ColorCodeSpaceMultiplexingBlock",
        "ColorCodeBellMultiplexingBlock",
    }


def test_cli_rejects_middle_out_y(tmp_path):
    out = tmp_path / "invalid.csv"
    r = _run_cli(
        [
            "--codes", "color",
            "--distances", "3",
            "--basis", "Y",
            "--color-se-circuits", "middle_out",
        ],
        out,
    )
    assert r.returncode != 0
    assert "middle_out supports only X/Z" in r.stderr
    assert not out.exists()


def test_cli_rejects_more_than_48_workers(tmp_path):
    out = tmp_path / "invalid_workers.csv"
    r = _run_cli(
        ["--codes", "rotated_sc", "--distances", "3", "--num-workers", "49"],
        out,
    )
    assert r.returncode != 0
    assert "--num-workers must be between 1 and 48" in r.stderr
    assert not out.exists()


@pytest.mark.skipif(not _has_bposd(), reason="bposd decoder unavailable; pip install -e '.[decoders]'")
def test_cli_cpu_bposd_surface(tmp_path):
    """cpu_bposd on rotated_sc d=3 — verifies decoder config, fast."""
    out = tmp_path / "bposd_surface.csv"
    r = _run_cli(["--codes", "rotated_sc", "--distances", "3",
                  "--p-values", "5e-3", "--decoder", "cpu_bposd",
                  "--max-shots", "300", "--max-errors", "3"], out)
    assert r.returncode == 0, r.stderr
    df = pd.read_csv(out)
    assert (df["decoder_name"].iloc[0], df["backend"].iloc[0]) == ("bposd", "cpu")


def test_cli_mle_ilp_surface(tmp_path):
    out = tmp_path / "mle_surface.csv"
    r = _run_cli([
        "--codes", "rotated_sc", "--distances", "3",
        "--p-values", "5e-3", "--decoder", "mle-ilp",
        "--max-shots", "20", "--max-errors", "20",
        "--batch-size", "10", "--num-workers", "1",
        "--on-decode-failure", "discard",
    ], out)
    assert r.returncode == 0, r.stderr
    df = pd.read_csv(out)
    assert df["decoder_name"].iloc[0] == "mle-ilp"
    assert df["decoder_time_limit"].iloc[0] == 0.0
    assert df["on_decode_failure"].iloc[0] == "discard"


def test_cli_rejects_mle_budget_for_other_decoder(tmp_path):
    out = tmp_path / "invalid_mle_budget.csv"
    r = _run_cli([
        "--codes", "rotated_sc", "--distances", "3",
        "--mle-time-limit", "1",
    ], out)
    assert r.returncode != 0
    assert "only valid with --decoder mle-ilp" in r.stderr
    assert not out.exists()


@pytest.mark.slow
@pytest.mark.skipif(not _has_bposd(), reason="bposd decoder unavailable; pip install -e '.[decoders]'")
def test_cli_cpu_bposd_bb(tmp_path):
    """cpu_bposd on bb_72_12_6 — slow due to OSD precomputation."""
    out = tmp_path / "bb_bposd.csv"
    # Check the error budget between small batches. The default batch
    # would decode all 300 shots before checking the three-error stop.
    r = _run_cli(["--codes", "bb_72_12_6", "--p-values", "1e-2",
                  "--decoder", "cpu_bposd",
                  "--max-shots", "300", "--max-errors", "3", "--batch-size", "4"], out, timeout=300)
    assert r.returncode == 0, r.stderr
    df = pd.read_csv(out)
    assert (df["decoder_name"].iloc[0], df["backend"].iloc[0]) == ("bposd", "cpu")
    row = df.iloc[0]
    assert 0 < row.accepted == row.shots <= 300
    assert row.logical_error_rate == pytest.approx(row.errors / row.accepted)


@pytest.mark.slow
@pytest.mark.skipif(not _has_cuda(), reason="No CUDA device available")
def test_cli_gpu_bposd_bb(tmp_path):
    """BB code with GPU decoder — requires CUDA, slow CUDA init."""
    out = tmp_path / "bb_gpu.csv"
    r = _run_cli(["--codes", "bb_72_12_6", "--p-values", "1e-2",
                  "--decoder", "gpu_bposd",
                  "--max-shots", "300", "--max-errors", "3"], out, timeout=300)
    assert r.returncode == 0, r.stderr
    row = pd.read_csv(out).iloc[0]
    assert (row.decoder_name, row.backend) == ("bposd", "gpu")


def test_cli_multiple_codes_and_p_values(tmp_path):
    """Multiple codes + distances + p values → correct row count."""
    out = tmp_path / "multi.csv"
    r = _run_cli(["--codes", "rotated_sc", "toric",
                  "--distances", "3", "5",
                  "--p-values", "1e-3", "5e-3",
                  "--max-shots", "300", "--max-errors", "3"], out)
    assert r.returncode == 0, r.stderr
    df = pd.read_csv(out)
    # 2 codes × 2 distances × 2 p = 8 rows
    assert len(df) == 8
