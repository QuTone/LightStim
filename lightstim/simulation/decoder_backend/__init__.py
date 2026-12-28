"""Unified decoder backend: sampling, post-selection, decoding, parallel execution."""

from .core import CompiledDecoder, DecodeResult, Decoder, DecoderContext, compile_decoder
from .sinter_adapter import SinterDecoderAdapter, as_sinter_decoder
from .config import DecoderConfig, PipelineConfig, SimulationStats
from .registry import get_decoder, register_decoder, list_decoders
from .pipeline import SimulationPipeline, ExperimentTask
from .post_select import apply_post_selection, get_post_select_detector_indices, get_post_select_observable_indices
from .pcm import dem_to_check_matrices

__all__ = [
    "DecoderContext",
    "DecodeResult",
    "Decoder",
    "CompiledDecoder",
    "compile_decoder",
    "SinterDecoderAdapter",
    "as_sinter_decoder",
    "DecoderConfig",
    "PipelineConfig",
    "SimulationStats",
    "SimulationPipeline",
    "ExperimentTask",
    "get_decoder",
    "register_decoder",
    "list_decoders",
    "apply_post_selection",
    "get_post_select_detector_indices",
    "get_post_select_observable_indices",
    "dem_to_check_matrices",
]
