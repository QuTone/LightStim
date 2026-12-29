"""GPU BP+OSD via CUDA-Q's dense matrix API, with lazy worker-local imports."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from ..core import CompiledDecoder, DecoderContext, DecodeResult
from ..registry import register_decoder
from ..sinter_adapter import SinterCompatibleDecoder
from ._matrix import compile_matrix_decoder


class CudaQxCompiledDecoder:
    """Project CUDA-Q corrections directly from unpacked LightStim batches."""

    def __init__(self, decoder, obs_matrix: np.ndarray):
        self._decoder = decoder
        self._obs_matrix = obs_matrix

    def decode_batch(self, syndromes: np.ndarray) -> DecodeResult:
        if not len(syndromes):
            return DecodeResult(np.empty((0, self._obs_matrix.shape[0]), dtype=np.uint8))
        rows = np.ascontiguousarray(syndromes, dtype=np.float64)
        results = self._decoder.decode_batch(rows)
        corrections = np.asarray([r.result for r in results], dtype=np.uint8)
        if corrections.shape != (len(rows), self._obs_matrix.shape[1]):
            raise ValueError("Expected one CUDA-Q correction per syndrome and error mechanism")
        return DecodeResult((corrections @ self._obs_matrix.T) & 1)


# ---------------------------------------------------------------------------
# Unified → cudaq_qec param translation
# ---------------------------------------------------------------------------

_BP_METHOD_TO_GPU = {
    "product_sum": 0,
    "sum_product": 0,
    "min_sum":     1,
    "minimum_sum": 1,
}

# cudaq_qec requires integer codes for osd_method
_OSD_METHOD_TO_GPU = {
    "osd_0": 1, "OSD_0": 1, "osd0": 1,
    "osd_e": 2, "OSD_E": 2,
    "osd_cs": 3, "OSD_CS": 3,
}


def _unified_to_gpu(params: dict) -> dict:
    """Translate unified parameter names to cudaq_qec parameter names.

    Unified → GPU mappings:
      max_iterations    → max_iterations  (unchanged)
      bp_method         → bp_method  ('min_sum'→1, 'product_sum'→0)
      ms_scaling_factor → scale_factor
      osd_order         → osd_order  (unchanged)
      osd_method        → osd_method  (integer method code)
      use_osd           → use_osd  (unchanged)
    """
    out = {}
    for k, v in params.items():
        if k == "ms_scaling_factor":
            out["scale_factor"] = v
        elif k == "bp_method" and isinstance(v, str):
            out["bp_method"] = _BP_METHOD_TO_GPU.get(v, v)
        elif k == "osd_method" and isinstance(v, str):
            out["osd_method"] = _OSD_METHOD_TO_GPU.get(v, v)
        else:
            out[k] = v  # max_iterations, osd_order, use_osd, scale_factor, etc.
    return out


class CudaQxDecoder(SinterCompatibleDecoder):
    """GPU-accelerated BP+OSD via cudaq_qec.

    Accepts unified parameter names shared with the CPU backend (see bposd.py):
      max_iterations, bp_method, ms_scaling_factor, osd_order, osd_method, use_osd.

    Args:
        decoder_name: cudaq_qec decoder name (default: ``"nv-qldpc-decoder"``).
        **params: Unified or cudaq_qec-native keyword arguments.
                  ``error_rate_vec`` defaults to the DEM's residual probabilities.
    """

    def __init__(
        self,
        decoder_name: str = "nv-qldpc-decoder",
        **params: Any,
    ) -> None:
        if ("ms_scaling_factor" in params and "scale_factor" in params
                and params["ms_scaling_factor"] != params["scale_factor"]):
            raise ValueError("Specify only one of ms_scaling_factor and scale_factor")
        if "error_rate_vec" in params:
            warnings.warn(
                "error_rate_vec overrides residual probabilities after DEM column "
                "pruning and high-prior offsets. Use DecoderContext(dem=...) "
                "to keep custom priors aligned with the model.",
                UserWarning, stacklevel=2,
            )
        self._decoder_name = decoder_name
        self._params = params

    def compile(self, context: DecoderContext) -> CompiledDecoder:
        return compile_matrix_decoder(context.correlated.matrices, self._build)

    def _build(self, checks, logicals, probs) -> CudaQxCompiledDecoder:
        # Import only after the worker selects its CUDA device.
        import cudaq_qec as qec

        # Defaults match the reference configuration; user params override them.
        params = {
            "error_rate_vec": probs,
            "use_sparsity":   True,
            "use_osd":        True,
            "osd_method":     3,          # osd_cs
            "max_iterations": 1000,
            "osd_order":      10,
            "bp_batch_size":  1_000,
            "scale_factor":   0,          # ms_scaling_factor=0 for min_sum
            **_unified_to_gpu(self._params),
        }
        decoder = qec.get_decoder(self._decoder_name, checks.toarray(order="C"), **params)
        return CudaQxCompiledDecoder(decoder, logicals.toarray(order="C"))

    def __repr__(self) -> str:
        return f"CudaQxDecoder(decoder_name={self._decoder_name!r}, **{self._params!r})"


# Keep CUDA-Q lazy. Importing it runs nvidia-smi and takes a global NVML lock.
register_decoder("nv-qldpc-decoder", CudaQxDecoder, backend="gpu")
# GPU override for the "bposd" name so DecoderConfig(name="bposd", backend="gpu") works
register_decoder("bposd", CudaQxDecoder, backend="gpu")
