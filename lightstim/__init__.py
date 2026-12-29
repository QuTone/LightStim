"""Start with Evaluation(circuit_or_path).run(shots=...)."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .evaluation import Evaluation

__all__ = ["Evaluation"]


def __dir__() -> list[str]:
    """Include lazy public imports in interactive completion."""
    return sorted(set(globals()).union(__all__))


def __getattr__(name: str):
    if name == "Evaluation":
        from .evaluation import Evaluation

        return Evaluation
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
