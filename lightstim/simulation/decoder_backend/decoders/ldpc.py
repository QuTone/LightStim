"""LDPC 3 CPU decoders. One native batch call returns predictions and diagnostics."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from ..core import CompiledDecoder, DecoderContext, DecodeResult
from ..registry import register_decoder
from ..sinter_adapter import SinterCompatibleDecoder
from ._matrix import compile_matrix_decoder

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


def _structured_problem(context: DecoderContext, options: dict):
    """Keep circuit structure for Vibe and sector passing, respecting task overrides."""
    if context.circuit_defines_dem:
        return context.circuit

    dem = context.dem
    if (context.circuit is not None and options.get("partition") is None
            and options.get("method") != "full"):
        try:
            from ldpc.sector import SectorModel

            model = SectorModel.from_dem(dem, circuit=context.circuit)
        except ValueError:
            # No usable circuit split. LDPC can still infer a partition from
            # the task DEM or select the full matrix for automatic Vibe.
            return dem
        if options.get("window") is not None and options.get("detector_rounds") is None:
            from ldpc.window import detector_rounds_from_coordinates

            # SectorModel loses the coordinate information used by the
            # circuit/DEM entry points to infer the window schedule.
            options["detector_rounds"] = detector_rounds_from_coordinates(dem, time_coordinate=2)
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

        self.structured = (
            self.solver is ldpc.Vibe or options.get("method") == "sector_passing"
            or options.get("partition") is not None or options.get("window") is not None
        )
        if self.solver is ldpc.BpOsdDecoder:
            options.pop("use_osd", None)  # GPU-only switch in shared configurations.
            if str(options.get("osd_method", "")).lower() == "osd0":
                options["osd_method"] = "OSD_0"
        if not self.structured and self.solver in (ldpc.BpDecoder, ldpc.BpOsdDecoder):
            plain = self.solver is ldpc.BpDecoder
            # Preserve the precision of the v2 solvers. Single precision can
            # change tie breaking even with identical schedules and priors.
            options.setdefault("precision", "f64")
            options.setdefault("max_iterations", 100 if plain else 1000)
            options.setdefault("schedule", _SCHEDULES["serial" if plain else "parallel"])
            options.setdefault("check_update", "MinSum")
            options.setdefault("min_sum_normalization", 0.875)
            if not plain:
                options.setdefault("llr_history", "final")
                method = options.setdefault("osd_method", "OSD_CS")
                if str(method).lower() != "osd_0":
                    options.setdefault("osd_order", 10)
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
            solver = self.solver(problem, backend="cpu", **options)
            return _CompiledLdpc(solver, self.num_threads, context.num_observables)

        def build(checks, logicals, priors):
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
