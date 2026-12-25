"""Circuit and patch visualization tools for LightStim."""

from importlib import import_module
from typing import TYPE_CHECKING

from ._detslice_gates import annotate_detslice_gates
from .detslice_data import DetsliceData, detslice_data
from .export import export_all, export_dem, export_detslice, export_timeline

if TYPE_CHECKING:
    from .patch_html import structure_data
    from .detslice_html import export_detslice_html, visualize_detslice

__all__ = [
    "annotate_detslice_gates",
    "structure_data",
    "DetsliceData",
    "detslice_data",
    "export_all",
    "export_dem",
    "export_detslice",
    "export_detslice_html",
    "export_timeline",
    "visualize_detslice",
]


def __getattr__(name: str):
    # Load the HTML module lazily so its `python -m` entry point runs once.
    if name == "structure_data":
        return import_module(".patch_html", __name__).structure_data
    if name in {"export_detslice_html", "visualize_detslice"}:
        return getattr(import_module(".detslice_html", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
