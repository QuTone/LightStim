"""Circuit and patch visualization tools for LightStim."""

from importlib import import_module
from typing import TYPE_CHECKING

from .export import export_all, export_dem, export_detslice, export_timeline

if TYPE_CHECKING:
    from .detslice_html import export_detslice_html, visualize_detslice

__all__ = [
    "export_all",
    "export_dem",
    "export_detslice",
    "export_detslice_html",
    "export_timeline",
    "visualize_detslice",
]


def __getattr__(name: str):
    # Load the HTML module lazily so its `python -m` entry point runs once.
    if name in {"export_detslice_html", "visualize_detslice"}:
        return getattr(import_module(".detslice_html", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
