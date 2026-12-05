"""Compatibility entry point for ``lightstim.visualize.patch_html``."""

from ..visualize.patch_html import (
    PatchVisualization,
    export_patch_html,
    main,
    patch_html,
    patch_view_data,
    system_view_data,
)

__all__ = ["PatchVisualization", "export_patch_html", "patch_html", "patch_view_data", "system_view_data"]


if __name__ == "__main__":
    main()
