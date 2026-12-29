"""Run simulations independently of the higher-level evaluation checks."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .decoder_backend import DecoderConfig, SimulationPipeline

__all__ = ["DecoderConfig", "SimulationPipeline"]


def __dir__() -> list[str]:
    return sorted(set(globals()).union(__all__))


def __getattr__(name: str):
    # Keep the standalone samplers independent of the decoder registry.
    if name in __all__:
        from . import decoder_backend

        return getattr(decoder_backend, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
