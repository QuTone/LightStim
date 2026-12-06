"""Compatibility entry point for ``lightstim.visualize.detslice_html``."""

from ..visualize.detslice_html import (
    DetsliceVisualization,
    detslice_html,
    export_detslice_html,
    main,
    visualize_detslice,
)

__all__ = ["DetsliceVisualization", "detslice_html", "export_detslice_html", "visualize_detslice"]


if __name__ == "__main__":
    main()
