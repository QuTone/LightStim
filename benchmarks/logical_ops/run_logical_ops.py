"""
General logical operations benchmark runner for LightStim.

Sweeps gate types × distances × physical error rates for surface and color codes.
Results are saved to a combined CSV with per-task checkpointing (append-on-complete).

Supported gates
---------------
    H             Fold-transversal Hadamard (2 sub-experiments: Z→X and X→Z)
    S_oneway      1-way S: noisy S, noiseless S†+MX. LER ≈ LER_per_S.
    S_roundtrip   2-way S: noisy S and S†. LER_per_gate ≈ total_LER / 2.
    S_rotated     Rotated-code mid-cycle S/S† (roundtrip and +Y checks)
    CNOT_trans    Transversal CNOT (5 sub-experiments)
    CNOT_LS_ZZ_XX Lattice Surgery CNOT, ZZ-XX protocol (5 sub-experiments)
    CNOT_LS_XX_ZZ Lattice Surgery CNOT, XX-ZZ protocol (5 sub-experiments)
    GHZ           GHZ state prep: CNOT(1,2)+CNOT(1,3) on 3 patches (2 sub-experiments)
    TwoPatchLS_unrotated_XX Unrotated two-patch LS XX measurement (1 sub-experiment)
    TwoPatchLS_unrotated_ZZ Unrotated two-patch LS ZZ measurement (1 sub-experiment)
    TwoPatchLS_rotated_XX   Rotated two-patch LS XX measurement (1 sub-experiment; rounds=d)
    TwoPatchLS_rotated_ZZ   Rotated two-patch LS ZZ measurement (1 sub-experiment; rounds=d)
    memory        Z and X basis memory baseline (rounds=d); plot scripts average.
    color_H, color_S, color_S_DAG, color_CNOT    6.6.6 transversal probes (opt in)
    color_Steane  Encoded-ancilla error correction in X, Y and Z (opt in)

For state injection benchmarks, see benchmarks/state_injection/.

Decoders
--------
    cpu_bposd     CPU BP+OSD  (default for non-LS gates; handles non-CSS correlations)
    gpu_bposd     GPU BP+OSD  (same algorithm, CUDA-accelerated)
    pymatching    CPU MWPM    (default for memory and surface-code LS)
    mwpf          CPU MWPF    (general purpose)
    ionq-beam-search CPU BP-guided beam search (optional external build)

CSV output schema
-----------------
    gate, sub_experiment, init_basis, measure_basis, d, rounds, p,
    shots, post_selected_shots, post_selection_rate,
    errors, logical_error_rate, seconds, decoder

Usage
-----
    # All gates, default sweep:
    PYTHONPATH=. venv/bin/python benchmarks/logical_ops/run_logical_ops.py

    # Single gate, custom sweep:
    PYTHONPATH=. venv/bin/python benchmarks/logical_ops/run_logical_ops.py \\
        --gate H --distances 3 5 7 --p-values 5e-4 1e-3 2e-3 5e-3 1e-2

    # Quick test (fewer shots):
    PYTHONPATH=. venv/bin/python benchmarks/logical_ops/run_logical_ops.py --quick

    # Custom output path:
    PYTHONPATH=. venv/bin/python benchmarks/logical_ops/run_logical_ops.py \\
        --gate CNOT_trans --output benchmarks/logical_ops/results/cnot_trans.csv
"""

import argparse
import json
import contextlib
import io
import sys
import time
from itertools import product
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parents[1]))  # repo root → lightstim importable

from lightstim.protocols.fold_transversal import (
    build_gate_verification_circuit,
    build_s_oneway_circuit,
    build_s_roundtrip_circuit,
)
from lightstim.protocols.rotated_logical_s import (
    build_rotated_s_two_way_circuit,
    build_rotated_s_y_injection_circuit,
)
from lightstim.protocols.cnot_trans import CNOTTransExperiment
from lightstim.protocols.color_clifford import (
    COLOR_CLIFFORD_SCHEDULES, COLOR_GATE_BASES, ColorCodeCliffordExperiment,
    ColorCodeSteaneExperiment,
)
from lightstim.protocols.cnot_ls import CNOTLSExperiment
from lightstim.protocols.memory import MemoryExperiment
from lightstim.protocols.ghz import GHZExperiment
from lightstim.protocols.two_patch_ls import TwoPatchLSExperiment
from benchmarks._config import (
    add_run_options, benchmark_decoder, benchmark_noise, checkpoint_key, checkpoint_rows,
    decoder_metadata, format_rate, validate_run_options,
)
from lightstim.config.results import append_result_row
from lightstim.config.runner import run_config_cli
from lightstim.simulation.decoder_backend import SimulationPipeline, DecoderConfig
from lightstim.ir.qec_system import QECSystem
from lightstim.qec_code.surface_code.unrotated import (
    UnrotatedSurfaceCode,
    UnrotatedSurfaceCodeExtractionBlock,
)
from lightstim.qec_code.surface_code.rotated import (
    RotatedSurfaceCode,
    RotatedSurfaceCodeExtractionBlock,
    RotatedTwoPatchCoupler,
)

# ── Available gates ───────────────────────────────────────────────────────────

DEFAULT_GATES = [
    "H",
    "S_oneway",
    "S_roundtrip",
    "S_rotated",
    "CNOT_trans",
    "CNOT_LS_ZZ_XX",
    "CNOT_LS_XX_ZZ",
    "GHZ",
    "TwoPatchLS_unrotated_XX",
    "TwoPatchLS_unrotated_ZZ",
    "TwoPatchLS_rotated_XX",
    "TwoPatchLS_rotated_ZZ",
    "memory",
]
COLOR_GATES = [f"color_{gate}" for gate in (*COLOR_GATE_BASES, "CNOT")]
ALL_GATES = DEFAULT_GATES + COLOR_GATES + ["color_Steane"]

# CNOT sub-experiments (shared between transversal and LS variants)
# (label, init_control, init_target, meas_control, meas_target)
_CNOT_SUB_EXPERIMENTS = [
    ("ZZ_ZZ", "Z", "Z", "Z", "Z"),
    ("ZX_ZX", "Z", "X", "Z", "X"),
    ("XZ_XX", "X", "Z", "X", "X"),
    ("XZ_ZZ", "X", "Z", "Z", "Z"),
    ("XX_XX", "X", "X", "X", "X"),
]

# ── Circuit builders ──────────────────────────────────────────────────────────

def _build_color_tasks(gate, distances, p_values, rounds, schedules, *, noise_model, custom_params):
    """Use the same five CNOT probes as the surface-code sweeps."""
    op = gate.removeprefix("color_")
    if op == "Steane":
        schedules = ("bell_multiplexing",)
        probes = [(basis, basis) for basis in "XYZ"]
    elif op == "CNOT":
        probes = [(ci + ti, cm + tm) for _, ci, ti, cm, tm in _CNOT_SUB_EXPERIMENTS]
    else:
        probes = [COLOR_GATE_BASES[op]]
    tasks = []
    for d, p, schedule, (initial, final) in product(distances, p_values, schedules, probes):
        options = dict(rounds=rounds, noise_params=benchmark_noise(p, noise_model, custom_params),
                       noise_model=noise_model)
        if op == "Steane":
            experiment = ColorCodeSteaneExperiment(d, basis=initial, **options)
        else:
            if op == "CNOT":
                options.update(control_init=initial[0], target_init=initial[1],
                               control_meas=final[0], target_meas=final[1])
            experiment = ColorCodeCliffordExperiment(d, op, schedule=schedule, **options)
        with contextlib.redirect_stdout(io.StringIO()):
            circuit = experiment.build()
        if not circuit.num_observables:
            raise ValueError(f"No deterministic output for {gate} {initial} → {final}")
        tasks.append((circuit, {
            "gate": gate, "code": "color", "se_circuit": schedule,
            "sub_experiment": f"{schedule}_{initial}_{final}",
            "init_basis": initial, "measure_basis": final,
            "d": d, "rounds": rounds, "p": p,
        }))
    return tasks


def _build_h_tasks(distances, p_values, rounds, *, noise_model="circuit_level", custom_params=None):
    """H gate: 2 sub-experiments (Z→X and X→Z)."""
    tasks = []
    sub_exps = [
        ("H_ZtoX", "Z", "X"),
        ("H_XtoZ", "X", "Z"),
    ]
    for (sub, init_b, meas_b), d, p in product(sub_exps, distances, p_values):
        noise = benchmark_noise(p, noise_model, custom_params)
        with contextlib.redirect_stdout(io.StringIO()):
            circuit = build_gate_verification_circuit(
                d, ["fold_transversal_hadamard"], init_b, meas_b,
                rounds=rounds, unencode=False, noise_params=noise, noise_model=noise_model,
            )
        meta = {
            "gate": "H",
            "sub_experiment": sub,
            "init_basis": init_b,
            "measure_basis": meas_b,
            "d": d,
            "rounds": rounds,
            "p": p,
        }
        tasks.append((circuit, meta))
    return tasks


def _build_s_oneway_tasks(distances, p_values, rounds, *, noise_model="circuit_level", custom_params=None):
    """S gate 1-way: noisy S + noiseless S†+MX. LER ≈ LER_per_S."""
    tasks = []
    for d, p in product(distances, p_values):
        noise = benchmark_noise(p, noise_model, custom_params)
        with contextlib.redirect_stdout(io.StringIO()):
            circuit = build_s_oneway_circuit(d, rounds=rounds, noise_params=noise, noise_model=noise_model)
        meta = {
            "gate": "S_oneway",
            "sub_experiment": "S_oneway",
            "init_basis": "X",
            "measure_basis": "X",
            "d": d,
            "rounds": rounds,
            "p": p,
        }
        tasks.append((circuit, meta))
    return tasks


def _build_s_roundtrip_tasks(distances, p_values, rounds, *, noise_model="circuit_level", custom_params=None):
    """S gate 2-way: both S and S† noisy. LER_per_gate ≈ total_LER / 2."""
    tasks = []
    for d, p in product(distances, p_values):
        noise = benchmark_noise(p, noise_model, custom_params)
        with contextlib.redirect_stdout(io.StringIO()):
            circuit = build_s_roundtrip_circuit(d, rounds=rounds, noise_params=noise, noise_model=noise_model)
        meta = {
            "gate": "S_roundtrip",
            "sub_experiment": "S_roundtrip",
            "init_basis": "X",
            "measure_basis": "X",
            "d": d,
            "rounds": rounds,
            "p": p,
        }
        tasks.append((circuit, meta))
    return tasks


def _build_rotated_s_tasks(distances, p_values, rounds, *, noise_model="circuit_level", custom_params=None):
    """Rotated-code dynamical S: roundtrip plus two gate-only checks.

    The two-way circuit follows the historical S benchmark and makes
    preparation, padding, both gates, and readout noisy. The one-way circuits
    inject +Y, pad, and read out noiselessly so that only the selected
    mid-cycle S-SE round is noisy.
    """
    tasks = []
    sub_experiments = [
        ("S_then_S_DAG", "X", 2),
        ("S_DAG_plusY_to_X", "+Y", 1),
        ("S_plusY_to_minusX", "+Y", 1),
    ]
    for (sub, init_b, noisy_gate_count), d, p in product(
        sub_experiments,
        distances,
        p_values,
    ):
        noise = benchmark_noise(p, noise_model, custom_params)
        with contextlib.redirect_stdout(io.StringIO()):
            if sub == "S_then_S_DAG":
                circuit = build_rotated_s_two_way_circuit(
                    distance=d,
                    rounds=rounds,
                    noise_params=noise, noise_model=noise_model,
                )
            else:
                circuit = build_rotated_s_y_injection_circuit(
                    distance=d,
                    gate="S_DAG" if sub == "S_DAG_plusY_to_X" else "S",
                    padding_rounds=rounds,
                    noise_params=noise, noise_model=noise_model,
                )
        meta = {
            "gate": "S_rotated",
            "sub_experiment": sub,
            "init_basis": init_b,
            "measure_basis": "X",
            "d": d,
            "rounds": rounds,
            "p": p,
            "noisy_gate_count": noisy_gate_count,
        }
        tasks.append((circuit, meta))
    return tasks


def _build_cnot_trans_tasks(distances, p_values, rounds, *, noise_model="circuit_level", custom_params=None):
    """Transversal CNOT: 5 sub-experiments."""
    tasks = []
    for (sub, ic, it, mc, mt), d, p in product(_CNOT_SUB_EXPERIMENTS, distances, p_values):
        noise = benchmark_noise(p, noise_model, custom_params)
        exp = CNOTTransExperiment(
            code_patch_class=UnrotatedSurfaceCode,
            extraction_block_class=UnrotatedSurfaceCodeExtractionBlock,
            code_params_control={"distance": d},
            offset_target=(2 * d + 2, 0),
            initial_basis_control=ic,
            initial_basis_target=it,
            measure_basis_control=mc,
            measure_basis_target=mt,
            rounds_before=rounds,
            rounds_after=rounds,
            noise_params=noise, noise_model=noise_model,
        )
        circuit = exp.build()
        meta = {
            "gate": "CNOT_trans",
            "sub_experiment": sub,
            "init_basis": f"{ic}{it}",
            "measure_basis": f"{mc}{mt}",
            "d": d,
            "rounds": rounds,
            "p": p,
        }
        tasks.append((circuit, meta))
    return tasks


def _build_cnot_ls_tasks(distances, p_values, rounds, protocol, *, noise_model="circuit_level", custom_params=None):
    """
    Lattice Surgery CNOT: 5 sub-experiments.

    protocol: 'ZZ_XX' — ancilla init |+> (X), measure Z
              'XX_ZZ' — ancilla init |0> (Z), measure X
    Both use the same CNOTLSExperiment; only the gate label differs.
    """
    ancilla_init = "X" if protocol == "ZZ_XX" else "Z"  # |+⟩ for ZZ_XX, |0⟩ for XX_ZZ
    tasks = []
    for (sub, ic, it, mc, mt), d, p in product(_CNOT_SUB_EXPERIMENTS, distances, p_values):
        noise = benchmark_noise(p, noise_model, custom_params)
        exp = CNOTLSExperiment(
            patch_configs={
                "c": {"distance": d},
                "t": {"distance": d},
                "a": {"distance": d},
            },
            offset_ta=(2 * d, 0),
            offset_ca=(0, 2 * d),
            initial_state_dict={"a": ancilla_init, "c": ic, "t": it},
            measure_state_dict={"a": "Z", "c": mc, "t": mt},  # ancilla meas auto-corrected
            extraction_block_class=UnrotatedSurfaceCodeExtractionBlock,
            rounds=rounds,
            noise_params=noise, noise_model=noise_model,
        )
        circuit = exp.build()
        gate_label = f"CNOT_LS_{protocol}"
        meta = {
            "gate": gate_label,
            "sub_experiment": sub,
            "init_basis": f"{ic}{it}",
            "measure_basis": f"{mc}{mt}",
            "d": d,
            "rounds": rounds,
            "p": p,
        }
        tasks.append((circuit, meta))
    return tasks


def _build_memory_tasks(distances, p_values, *, noise_model="circuit_level", custom_params=None):
    """Memory baseline: Z and X basis, rounds = d. Plot scripts average the two."""
    tasks = []
    for basis, d, p in product(["Z", "X"], distances, p_values):
        noise = benchmark_noise(p, noise_model, custom_params)
        with contextlib.redirect_stdout(io.StringIO()):
            system = QECSystem()
            system.add_patch(UnrotatedSurfaceCode(distance=d), name="patch")
            exp = MemoryExperiment(
                qec_system=system,
                extraction_block_class=UnrotatedSurfaceCodeExtractionBlock,
                rounds=d,
                noise_params=noise,
                noise_model=noise_model,
                basis=basis,
            )
            circuit = exp.build()
        meta = {
            "gate": "memory",
            "sub_experiment": f"memory_{basis}",
            "init_basis": basis,
            "measure_basis": basis,
            "d": d,
            "rounds": d,
            "p": p,
        }
        tasks.append((circuit, meta))
    return tasks


def _build_ghz_tasks(distances, p_values, rounds, *, noise_model="circuit_level", custom_params=None):
    """GHZ state prep: patch1=|+>, patch2=patch3=|0>; CNOT(1,2) + CNOT(1,3).
    Sub-experiments: measure in Z,Z,Z (test ZZ correlations) and X,X,X (test XX).
    """
    tasks = []
    sub_exps = [
        ("GHZ_ZZZ", "Z", "Z", "Z"),
        ("GHZ_XXX", "X", "X", "X"),
    ]
    for (sub, mb1, mb2, mb3), d, p in product(sub_exps, distances, p_values):
        noise = benchmark_noise(p, noise_model, custom_params)
        dx = 4 * (2 * d - 1) - 2
        with contextlib.redirect_stdout(io.StringIO()):
            exp = GHZExperiment(
                distance=d,
                offset_patch2=(dx, 0),
                offset_patch3=(2 * dx, 0),
                initial_basis_patch1="X",
                initial_basis_patch2="Z",
                initial_basis_patch3="Z",
                measure_basis_patch1=mb1,
                measure_basis_patch2=mb2,
                measure_basis_patch3=mb3,
                rounds_before=rounds,
                rounds_after=rounds,
                noise_params=noise,
                noise_model=noise_model,
            )
            circuit = exp.build()
        meta = {
            "gate": "GHZ",
            "sub_experiment": sub,
            "init_basis": "XZZ",
            "measure_basis": mb1 + mb2 + mb3,
            "d": d,
            "rounds": rounds,
            "p": p,
        }
        tasks.append((circuit, meta))
    return tasks


def _build_two_patch_ls_tasks(
    distances, p_values, rounds, code_family, interaction_type, *,
    noise_model="circuit_level", custom_params=None,
):
    """Build an XX or ZZ two-patch LS sweep for one surface-code family."""
    if interaction_type not in ("XX", "ZZ"):
        raise ValueError(f"Unsupported LS interaction: {interaction_type!r}")

    tasks = []
    if code_family == "rotated":
        init1, init2 = ("Z", "X") if interaction_type == "XX" else ("X", "Z")
        meas1, meas2 = init1, init2
        code_options = {
            "coupler_protocol": RotatedTwoPatchCoupler(),
            "code_patch_class": RotatedSurfaceCode,
            "extraction_block_class": RotatedSurfaceCodeExtractionBlock,
        }
    elif code_family == "unrotated":
        if interaction_type == "XX":
            init1, init2, meas1, meas2 = "X", "Z", "Z", "X"
        else:
            init1, init2, meas1, meas2 = "Z", "Z", "Z", "Z"
        code_options = {}
    else:
        raise ValueError(f"Unsupported surface-code family: {code_family!r}")

    for d, p in product(distances, p_values):
        noise = benchmark_noise(p, noise_model, custom_params)
        step = 2 * d + 2 if code_family == "rotated" else 2 * (2 * d - 1)
        offset = (step, 0) if interaction_type == "XX" else (0, step)
        task_rounds = d if code_family == "rotated" else rounds
        with contextlib.redirect_stdout(io.StringIO()):
            exp = TwoPatchLSExperiment(
                patch1_config={"distance": d},
                patch2_config={"distance": d},
                offset=offset,
                interaction_type=interaction_type,
                initial_state_patch1=init1,
                initial_state_patch2=init2,
                measure_state_patch1=meas1,
                measure_state_patch2=meas2,
                rounds=task_rounds,
                noise_params=noise,
                noise_model=noise_model,
                **code_options,
            )
            circuit = exp.build()
        meta = {
            "gate": f"TwoPatchLS_{code_family}_{interaction_type}",
            "sub_experiment": f"LS_{interaction_type}",
            "init_basis": init1 + init2,
            "measure_basis": meas1 + meas2,
            "d": d,
            "rounds": task_rounds,
            "p": p,
        }
        tasks.append((circuit, meta))
    return tasks


def build_tasks(
    gate: str,
    distances,
    p_values,
    rounds: int,
    *,
    noise_model: str = "circuit_level",
    custom_params=None,
    color_se_circuits=("bell_multiplexing",),
):
    """Dispatch to the appropriate circuit builder for a given gate."""
    noise_kwargs = {"noise_model": noise_model, "custom_params": custom_params}
    if gate in COLOR_GATES or gate == "color_Steane":
        return _build_color_tasks(gate, distances, p_values, rounds, color_se_circuits, **noise_kwargs)
    if gate == "H":
        return _build_h_tasks(distances, p_values, rounds, **noise_kwargs)
    if gate == "S_oneway":
        return _build_s_oneway_tasks(distances, p_values, rounds, **noise_kwargs)
    if gate == "S_roundtrip":
        return _build_s_roundtrip_tasks(distances, p_values, rounds, **noise_kwargs)
    if gate == "S_rotated":
        return _build_rotated_s_tasks(distances, p_values, rounds, **noise_kwargs)
    if gate == "CNOT_trans":
        return _build_cnot_trans_tasks(distances, p_values, rounds, **noise_kwargs)
    if gate == "CNOT_LS_ZZ_XX":
        return _build_cnot_ls_tasks(distances, p_values, rounds, "ZZ_XX", **noise_kwargs)
    if gate == "CNOT_LS_XX_ZZ":
        return _build_cnot_ls_tasks(distances, p_values, rounds, "XX_ZZ", **noise_kwargs)
    if gate == "GHZ":
        return _build_ghz_tasks(distances, p_values, rounds, **noise_kwargs)
    if gate in ALL_GATES and gate.startswith("TwoPatchLS_"):
        code_family, interaction_type = gate.removeprefix("TwoPatchLS_").split("_")
        return _build_two_patch_ls_tasks(
            distances, p_values, rounds, code_family, interaction_type, **noise_kwargs)
    if gate == "memory":
        return _build_memory_tasks(distances, p_values, **noise_kwargs)
    raise ValueError(f"Unknown gate: {gate!r}. Available: {ALL_GATES}")


# ── Decoder config ────────────────────────────────────────────────────────────

def _decoder_config(name, backend=None, mle_time_limit=0.0, on_decode_failure="error"):
    return benchmark_decoder(name, backend, mle_time_limit=mle_time_limit,
                             on_decode_failure=on_decode_failure)


# ── Checkpointing ─────────────────────────────────────────────────────────────

def _ck_key(row: dict) -> tuple:
    """Stable checkpoint key from input-only fields.

    CSV round-trips can promote optional integer fields to floats and represent
    missing fields as NaN. Normalize those cases so a persisted task still
    matches the metadata produced by a fresh benchmark run.
    """
    fields = {
        "gate", "sub_experiment", "init_basis", "measure_basis", "d", "rounds", "p",
        "noisy_gate_count", "seed", "se_circuit",
        "noise_model", "noise_custom_params", "backend", "decoder_params",
        "on_decode_failure", "decoder_time_limit", "observable_failure_mode", "config_sha256",
    }
    defaults = {"seed": 0, "noise_model": "circuit_level", "noise_custom_params": "{}",
                "observable_failure_mode": "any"}
    historical = row.get("decoder")
    if pd.isna(row.get("backend")) and historical in {
        "pymatching", "mwpf", "bposd", "nv-qldpc-decoder", "ionq-beam-search",
    }:
        # The original GPU preset recorded the underlying registry name.
        gpu = historical == "nv-qldpc-decoder"
        defaults.update(decoder_metadata(benchmark_decoder("bposd" if gpu else historical,
                                                           "gpu" if gpu else "cpu",
                                                           legacy=True)))
        if gpu:
            row = {**row, "decoder_name": "bposd"}
    if "decoder_name" in defaults or (row.get("backend") and not pd.isna(row["backend"])):
        fields.add("decoder_name")
    return checkpoint_key(row, fields, defaults)


def _load_done_keys(path: Path) -> set:
    if not path.exists() or not path.stat().st_size:
        return set()
    return {_ck_key(r) for r in checkpoint_rows(path)}


def _append_result_row(path: Path, row: dict) -> None:
    append_result_row(path, row)


# ── Runner ────────────────────────────────────────────────────────────────────


def _run_tasks(task_list, decoder_cfg: DecoderConfig,
               max_shots: int, max_errors: int,
               num_workers: int, output_path: Path,
               *, batch_size: int = 1_000, seed: int = 0) -> None:
    """
    Run a list of (circuit, metadata) tuples with per-task checkpointing.
    Already-completed tasks (by checkpoint key) are skipped on resume.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    task_list = [(c, {**m, **decoder_metadata(decoder_cfg), "seed": seed,
                      "observable_failure_mode": "any"})
                 for c, m in task_list]
    done_keys = _load_done_keys(output_path)
    if done_keys:
        print(f"  Checkpoint: {len(done_keys)} task(s) already done, skipping.")

    pending = [(c, m) for c, m in task_list if _ck_key(m) not in done_keys]
    n_skip = len(task_list) - len(pending)
    if n_skip:
        print(f"  Skipping {n_skip} completed tasks, {len(pending)} remaining.")

    if not pending:
        return

    pipeline = SimulationPipeline(
        decoder_config=decoder_cfg,
        max_shots=max_shots,
        max_errors=max_errors,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
        print_progress=True,
    )

    for i, (circuit, meta) in enumerate(pending):
        print(f"  [{i+1}/{len(pending)}] {meta.get('gate')} {meta.get('sub_experiment')} "
              f"d={meta.get('d')} p={meta.get('p'):.2e}", flush=True)

        t0 = time.perf_counter()
        stats = pipeline.run(circuit, meta)
        elapsed = time.perf_counter() - t0
        row = {
            **meta,
            "mode": "decode",
            "sweep_coordinates": {"gate": meta["gate"], "sub_experiment": meta["sub_experiment"],
                                  "distance": meta["d"], "p": meta["p"]},
            **dict.fromkeys(("p_1q", "p_2q", "p_idle", "p_meas", "p_reset"), meta["p"]),
            "shots": stats.shots,
            "post_selected_shots": stats.post_selected_shots,
            "post_selection_rate": stats.post_selection_rate,
            "errors": stats.errors,
            "logical_error_rate": stats.logical_error_rate,
            "seconds": elapsed,
            "decoder": stats.decoder,
        }
        # Persist immediately — a kill/OOM never loses this result
        _append_result_row(output_path, row)
        print(f"  -> LER={format_rate(stats.logical_error_rate)} "
              f"({stats.errors} errors, {stats.post_selected_shots:,} scored, "
              f"{stats.shots:,} attempts, {elapsed:.1f}s)", flush=True)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--gate", nargs="+", choices=ALL_GATES, default=None,
        metavar="GATE",
        help=f"Gate(s) to benchmark (default: surface codes). Choices: {', '.join(ALL_GATES)}",
    )
    ap.add_argument(
        "--color-se-circuits", nargs="+", choices=COLOR_CLIFFORD_SCHEDULES,
        help="Extraction schedules for transversal color gates (default: bell_multiplexing)",
    )
    ap.add_argument(
        "--distances", nargs="+", type=int, default=[3, 5, 7],
        help="Code distances to sweep (default: 3 5 7)",
    )
    ap.add_argument(
        "--p-values", nargs="+", type=float,
        default=[5e-4, 1e-3, 2e-3, 5e-3, 1e-2],
        help="Physical error rate values (default: 5e-4 1e-3 2e-3 5e-3 1e-2)",
    )
    ap.add_argument(
        "--rounds", type=int, default=2,
        help=(
            "SE rounds for gate benchmarks (default: 2). Memory and rotated "
            "two-patch LS always use rounds=d."
        ),
    )
    ap.add_argument(
        "--decoder",
        choices=["bposd", "nv-qldpc-decoder", "mle-ilp", "cpu_bposd", "gpu_bposd",
                 "pymatching", "mwpf", "ionq-beam-search", "tesseract", "relay-bp", "ldpc-bp", "bplsd", "vibe"],
        default=None,
        help=(
            "Decoder to use (default: pymatching for memory and surface-code "
            "LS, bposd on CPU for other gates)"
        ),
    )
    ap.add_argument(
        "--quick", action="store_true",
        help="Quick mode: distances=[3,5], 2 p-values, max_shots=100k, max_errors=20",
    )
    ap.add_argument(
        "--output", default=None,
        help=(
            "Output CSV path. Defaults to results/rotated_s_results.csv for "
            "an S_rotated-only run and results/logical_ops_results.csv otherwise."
        ),
    )
    add_run_options(ap)
    if run_config_cli(ap):
        return
    args = ap.parse_args()
    validate_run_options(ap, args)

    # Quick mode overrides
    if args.quick:
        distances  = [3, 5]
        p_values   = [1e-3, 5e-3]
        max_shots  = 100_000
        max_errors = 20
    else:
        distances  = args.distances
        p_values   = args.p_values
        max_shots  = args.max_shots
        max_errors = args.max_errors

    gates_to_run = args.gate if args.gate else DEFAULT_GATES
    if args.color_se_circuits and not any(g in COLOR_GATES for g in gates_to_run):
        ap.error("--color-se-circuits applies only to transversal color gates")
    if args.output:
        output_path = Path(args.output)
    elif gates_to_run == ["S_rotated"]:
        output_path = SCRIPT_DIR / "results" / "rotated_s_results.csv"
    else:
        output_path = SCRIPT_DIR / "results" / "logical_ops_results.csv"

    print("=" * 60)
    print("Logical Operations Benchmark")
    print(f"Mode       : {'quick' if args.quick else 'full'}")
    print(f"Gates      : {gates_to_run}")
    print(f"Distances  : {distances}")
    print(f"p values   : {p_values}")
    print(
        f"rounds     : {args.rounds} (gates); d "
        "(memory and rotated two-patch LS)"
    )
    print(f"max_shots  : {max_shots:.0e}")
    print(f"max_errors : {max_errors}")
    print(f"num_workers: {args.num_workers}")
    print(f"Output     : {output_path}")
    print("=" * 60)

    for gate in gates_to_run:
        print(f"\n{'─' * 50}")
        print(f"Gate: {gate}")

        # Choose decoder: explicit flag > sensible default per gate
        if args.decoder is not None:
            decoder_name = args.decoder
        elif (
            gate == "memory"
            or gate.startswith("CNOT_LS_")
            or gate.startswith("TwoPatchLS_")
        ):
            decoder_name = "pymatching"
        else:
            decoder_name = "bposd"

        print(f"Decoder    : {decoder_name}")

        tasks = build_tasks(
            gate,
            distances,
            p_values,
            args.rounds,
            noise_model=args.noise_model, custom_params=args.noise_custom_params,
            color_se_circuits=args.color_se_circuits or ("bell_multiplexing",),
        )
        for _, meta in tasks:
            if gate == "memory":
                meta["basis"] = meta["init_basis"]
            meta["noise_model"] = args.noise_model
            meta["noise_custom_params"] = json.dumps(args.noise_custom_params, sort_keys=True)
        print(f"Tasks      : {len(tasks)}")

        _run_tasks(
            tasks,
            _decoder_config(decoder_name, args.backend, args.mle_time_limit, args.on_decode_failure),
            max_shots, max_errors,
            args.num_workers,
            output_path,
            batch_size=args.batch_size,
            seed=args.seed,
        )

    print("\n" + "=" * 60)
    print("BENCHMARK COMPLETE")
    print(f"Results → {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
