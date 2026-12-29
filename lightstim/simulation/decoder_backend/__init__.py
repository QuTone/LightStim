"""Unified decoder backend: sampling, post-selection, decoding, parallel execution."""

from .config import DecoderConfig, PipelineConfig, SimulationStats
from .core import (
    CompiledDecoder,
    Decoder,
    DecoderContext,
    DecodeResult,
    compile_decoder,
)
from .feedback import FeedbackTable, compile_feedback_table
from .pcm import dem_to_check_matrices
from .pipeline import ExperimentTask, SimulationPipeline
from .post_select import (
    apply_post_selection,
    get_post_select_detector_indices,
    get_post_select_observable_indices,
)
from .registry import get_decoder, list_decoders, list_sector_solvers, register_decoder
from .sector import (
    CompiledSectorSolver,
    SectorResult,
    SectorSolver,
    compile_sector_solver,
)
from .sinter_adapter import SinterDecoderAdapter, as_sinter_decoder

__all__ = [
    "CompiledDecoder",
    "CompiledSectorSolver",
    "DecodeResult",
    "Decoder",
    "DecoderConfig",
    "DecoderContext",
    "ExperimentTask",
    "FeedbackTable",
    "PipelineConfig",
    "SectorResult",
    "SectorSolver",
    "SimulationPipeline",
    "SimulationStats",
    "SinterDecoderAdapter",
    "apply_post_selection",
    "as_sinter_decoder",
    "compile_decoder",
    "compile_feedback_table",
    "compile_sector_solver",
    "dem_to_check_matrices",
    "get_decoder",
    "get_post_select_detector_indices",
    "get_post_select_observable_indices",
    "list_decoders",
    "list_sector_solvers",
    "register_decoder",
]
