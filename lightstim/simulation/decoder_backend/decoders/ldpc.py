"""LDPC 3 CPU decoders. One native batch call returns predictions and diagnostics."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import stim

from ..core import CompiledDecoder, DecoderContext, DecodeResult
from ..registry import register_decoder
from ..sinter_adapter import SinterCompatibleDecoder
from ._matrix import _WithOffsets, compile_matrix_decoder

_BP_METHODS = {
    "min_sum": "MinSum", "minimum_sum": "MinSum", "ms": "MinSum",
    "sum_product": "ProductSum", "product_sum": "ProductSum", "ps": "ProductSum",
}
_SCHEDULES = {"serial": "SerialVerticalBitwise", "parallel": "SingleScanFlooding"}


def _translate(params: dict) -> tuple[dict, bool]:
    """Translate the old CPU vocabulary without changing a caller's configuration."""
    options = dict(params)
    legacy_width = False
    for old, new in (
        ("max_iter", "max_iterations"), ("max_bp_iters", "max_iterations"),
        ("omp_thread_count", "num_threads"), ("bp_method", "check_update"),
        ("ms_scaling_factor", "min_sum_normalization"),
    ):
        if old not in options:
            continue
        if new in options:
            raise ValueError(f"Specify only one of {old} and {new}")
        value = options.pop(old)
        if new == "max_iterations":
            legacy_width = value == 0
        elif old == "bp_method":
            value = _BP_METHODS.get(str(value).lower(), value)
        elif old == "ms_scaling_factor" and value == 0:
            warnings.warn(
                "LDPC 3 has no dynamic ms_scaling_factor=0. Using fixed "
                "min_sum_normalization=0.875. Retune before comparing with LDPC 2.",
                UserWarning, stacklevel=4,
            )
            value = 0.875
        options[new] = value

    if "schedule" in options:
        schedule = options["schedule"]
        options["schedule"] = _SCHEDULES.get(str(schedule).lower(), schedule)
    if options.get("check_update") == "ProductSum":
        options.setdefault("precision", "f64")
    return options, legacy_width


def _bp_defaults(options: dict, *, osd: bool, sector: bool) -> None:
    """Keep the v2 presets wherever the selected LDPC 3 algorithm supports them."""
    # Changing precision can change tie breaking even for identical priors.
    options.setdefault("precision", "f64")
    options.setdefault("max_iterations", 1000 if osd else 100)
    options.setdefault("min_sum_normalization", 0.875)
    if osd:
        options.setdefault("llr_history", "final")
        options.setdefault("schedule", "SerialHorizontalCheckwise" if sector else _SCHEDULES["parallel"])
    else:
        options.setdefault("schedule", _SCHEDULES["serial"])
    if sector:
        # Sector passing owns the check update and the OSD repair.
        return
    options.setdefault("check_update", "MinSum")
    if osd:
        if options.get("window") is not None:
            options.setdefault("osd_method", "OSD_0")
        else:
            method = options.setdefault("osd_method", "OSD_CS")
            if str(method).lower() != "osd_0":
                options.setdefault("osd_order", 10)


def _set_window_rounds(context: DecoderContext, options: dict) -> None:
    """Carry detector times across conversion to a PCM or SectorModel."""
    if options.get("window") is not None and options.get("detector_rounds") is None:
        from ldpc.window import detector_rounds_from_coordinates

        source = context.circuit if context.circuit_defines_dem else context.dem
        options["detector_rounds"] = detector_rounds_from_coordinates(source, time_coordinate=2)


def _residual_dem(dem: stim.DetectorErrorModel) -> stim.DetectorErrorModel:
    """Complement signed faults while keeping the DEM's coordinates, IDs and repeat blocks."""
    residual = stim.DetectorErrorModel()
    for inst in dem:
        if inst.type == "repeat":
            inst = stim.DemRepeatBlock(inst.repeat_count, _residual_dem(inst.body_copy()))
        elif inst.type == "error" and (p := inst.args_copy()[0]) > 0.5:
            inst = stim.DemInstruction("error", [1 - p], inst.targets_copy(), tag=inst.tag)
        residual.append(inst)
    return residual


def _structured_problem(context: DecoderContext, options: dict):
    """Keep circuit structure for Vibe and sector passing, respecting task overrides."""
    if context.circuit_defines_dem:
        return context.circuit

    dem = context.dem
    if context.circuit is not None and options.get("partition") is None:
        try:
            from ldpc.sector import SectorModel

            model = SectorModel.from_dem(dem, circuit=context.circuit)
        except ValueError:
            # No usable circuit split. LDPC can still infer a partition from
            # the task DEM or select the full matrix for automatic Vibe.
            return dem
        _set_window_rounds(context, options)
        return model
    return dem


@dataclass
class _CompiledLdpc:
    solver: object
    num_threads: int
    num_observables: int

    def decode_batch(self, syndromes: np.ndarray) -> DecodeResult:
        predictions, details = self.solver.batch_decode(
            syndromes, details=True, num_threads=self.num_threads,
        )
        if not self.num_observables:
            # With no logical matrix LDPC returns a correction instead.
            predictions = np.empty((len(syndromes), 0), dtype=np.uint8)
        return DecodeResult(predictions, details.converged, iterations=details.iterations)


class _LdpcDecoder(SinterCompatibleDecoder):
    solver_name: str

    def __init__(self, **params):
        # Load native extensions only when the user requests this decoder.
        import ldpc

        if getattr(ldpc, "__version__", "").split(".")[0] != "3":
            raise ImportError("LightStim CPU BP decoders require LDPC 3. Install 'ldpc>=3,<4'.")
        self.solver = getattr(ldpc, self.solver_name)
        options, self._legacy_width = _translate(params)
        self.num_threads = options.pop("num_threads", 1)
        if type(self.num_threads) is not int or self.num_threads < 1:
            raise ValueError("num_threads must be a positive integer")
        # A shared DecoderContext owns the error channel and column ordering.
        conflicts = {"channel_probs", "channel_llrs", "logical_observables"} & options.keys()
        if conflicts:
            raise ValueError(f"DecoderContext supplies {sorted(conflicts)}")

        if options.get("partition") is not None:
            if options.get("method") == "full":
                raise ValueError("partition requires sector passing, not method='full'")
            if self.solver is not ldpc.Vibe and options.get("method") is None:
                options["method"] = "sector_passing"
        sector = options.get("method") == "sector_passing" or options.get("partition") is not None
        self.auto_vibe = self.solver is ldpc.Vibe and options.get("method") is None and not sector
        self.structured = sector or self.auto_vibe
        if self.solver is ldpc.BpOsdDecoder:
            options.pop("use_osd", None)  # GPU-only switch in shared configurations.
            if str(options.get("osd_method", "")).lower() == "osd0":
                options["osd_method"] = "OSD_0"
        if self.solver in (ldpc.BpDecoder, ldpc.BpOsdDecoder):
            _bp_defaults(options, osd=self.solver is ldpc.BpOsdDecoder, sector=sector)
        self.options = options

    def compile(self, context: DecoderContext) -> CompiledDecoder:
        context = context.correlated
        options = dict(self.options)
        if self._legacy_width:
            # Only the legacy max_iter / max_bp_iters zero meant the block
            # length. Native max_iterations=0 explicitly disables BP.
            options["max_iterations"] = context.matrices[0].shape[1]
        if self.structured and context.num_detectors:
            problem = _structured_problem(context, options)
            try:
                solver = self.solver(problem, backend="cpu", **options)
            except ValueError:
                # Automatic Vibe accepts signed sector problems directly. If it
                # needs the whole DEM, keep that input type: a bare matrix would
                # select different iteration, normalization and repair defaults.
                if not self.auto_vibe or not isinstance(problem, (stim.Circuit, stim.DetectorErrorModel)):
                    raise
                from ldpc.dem import compile_dem

                # Match LDPC's direct Circuit conversion. Explicit task DEMs
                # already carry their own noise and take precedence.
                dem = (
                    problem.detector_error_model(approximate_disjoint_errors=True)
                    if isinstance(problem, stim.Circuit) else problem
                )
                frame = compile_dem(dem)
                if not frame.detector_offset.any() and not frame.logical_offset.any():
                    raise
                residual = context.with_dem(_residual_dem(dem))
                solver = self.solver(_structured_problem(residual, options), backend="cpu", **options)
                return _WithOffsets(
                    _CompiledLdpc(solver, self.num_threads, context.num_observables),
                    frame.detector_offset, frame.logical_offset, context.num_observables,
                )
            return _CompiledLdpc(solver, self.num_threads, context.num_observables)

        def build(checks, logicals, priors):
            # Whole-matrix decoders, including sliding windows, need both
            # offsets. Passing detector_rounds keeps the window plan intact.
            _set_window_rounds(context, options)
            solver = self.solver(
                checks, backend="cpu", channel_probs=priors,
                logical_observables=logicals if context.num_observables else None,
                **options,
            )
            return _CompiledLdpc(solver, self.num_threads, context.num_observables)

        return compile_matrix_decoder(context.matrices, build)


class LdpcBpDecoder(_LdpcDecoder):
    """Plain BP with per-shot convergence and no post-processing."""

    solver_name = "BpDecoder"


class BpOsdCpuDecoder(_LdpcDecoder):
    """BP with ordered statistics decoding on the CPU."""

    solver_name = "BpOsdDecoder"


class BpLsdCpuDecoder(_LdpcDecoder):
    """BP with localized statistics decoding on the CPU."""

    solver_name = "BpLsdDecoder"


class VibeDecoder(_LdpcDecoder):
    """LDPC's ensemble decoder with automatic sector selection."""

    solver_name = "Vibe"


register_decoder("ldpc-bp", LdpcBpDecoder, aliases=["ldpc_bp", "bp"])
register_decoder("bposd", BpOsdCpuDecoder, aliases=["bp_osd"])
register_decoder("bplsd", BpLsdCpuDecoder, aliases=["bp_lsd"])
register_decoder("vibe", VibeDecoder)
