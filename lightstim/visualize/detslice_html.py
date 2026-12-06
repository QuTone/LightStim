"""Export a Stim circuit as a self-contained, animated detector slice viewer.

Use :func:`visualize_detslice` for a notebook view, or save the viewer with::

    python -m lightstim.visualize.detslice_html circuit.stim --output detslice.html

Stim supplies the geometry, operations and detector regions from a noiseless
copy of the circuit. When reading a file, the original Stim text is embedded
for download, including its comments and line endings. The viewer runs offline
in a browser with DecompressionStream.
Each tick has its own SVG, so export time and file size grow with the circuit.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import gzip
from html import escape
from importlib.resources import files
import json
from pathlib import Path
import re

import stim


# Match the X, Y, Z and mixed region colors in QuTone's QEC Protocol Zoo.
# Each tuple is the outline, translucent fill and accent for small regions.
_REGION_COLORS = {
    "X": ("#BA574A", "#F39D89", "#E8816E"),
    "Y": ("#438B49", "#A1E59B", "#67C66E"),
    "Z": ("#0F6BC7", "#55A6F7", "#4CA0F4"),
    "mixed": ("#C37061", "#F5B6A4", "#C37061"),
}
_STIM_FILL = {
    "#FF4040": "X", "#40FF40": "Y", "#59FF7A": "Y", "#4DA6FF": "Z",
    "#AAAAAA": "mixed",
}
_DETECTOR_GROUP = re.compile(r'(<g id="slice:(\d+):[^"]*")(>.*?</g>)', re.S)
_REGION_FILL = re.compile(r'(fill-opacity="0\.75"|stroke="none") fill="(#[0-9A-F]{6})"')
_GRADIENT = re.compile(r'(<radialGradient id="([xyz])grad">)(.*?)(</radialGradient>)', re.S)
_OP_TILE = re.compile(r'<rect\b[^>]*\bfill="black"[^>]*>')
_OP_TEXT = re.compile(r'<text\b[^>]*\bfill="white"[^>]*>')
_TEMPLATE_MARKER = re.compile(r"__TITLE__|__DATA__|__SCRIPT__")


@dataclass(frozen=True)
class DetsliceVisualization:
    """An offline HTML snapshot that can also display in a trusted notebook."""

    html: str

    def __repr__(self) -> str:
        return "<DetsliceVisualization: interactive HTML; use .save_html(path) to export>"

    def __str__(self) -> str:
        return self.html

    def save_html(self, output: str | Path) -> Path:
        """Write the viewer to a file and return its path."""
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.html, encoding="utf-8")
        return path

    def _repr_html_(self) -> str:
        return (
            '<iframe title="LightStim Detector Slice Diagram" '
            'sandbox="allow-scripts allow-downloads" '
            'style="width:100%;height:720px;border:0" '
            f'srcdoc="{escape(self.html, quote=True)}"></iframe>'
        )


def _style_detector_group(match: re.Match[str]) -> str:
    opening, detector, body = match.groups()
    bases = set()

    def fill(shape: re.Match[str]) -> str:
        attribute, color = shape.groups()
        basis = _STIM_FILL.get(color)
        if basis is None:
            return shape[0]
        bases.add(basis)
        _, translucent, accent = _REGION_COLORS[basis]
        if attribute == 'stroke="none"':
            return f'stroke="none" fill-opacity="0.82" fill="{accent}"'
        opacity = "0.5" if basis == "mixed" else "0.57"
        return f'fill-opacity="{opacity}" fill="{translucent}"'

    body = _REGION_FILL.sub(fill, body)
    bases.update(basis.upper() for basis in "xyz" if f"#{basis}grad" in body)
    basis = bases.pop() if len(bases) == 1 else "mixed"
    outline, _, _ = _REGION_COLORS[basis]
    body = body.replace(
        'stroke="black" fill="none"', f'class="ds-outline" stroke="{outline}" fill="none"'
    )
    return f'{opening} class="ds-det" data-det="{detector}" data-basis="{basis.lower()}"{body}'


def _style_gradient(match: re.Match[str]) -> str:
    opening, basis, stops, closing = match.groups()
    _, _, accent = _REGION_COLORS[basis.upper()]
    stops = re.sub(r'stop-color="[^"]+"', f'stop-color="{accent}"', stops)
    return opening + stops.replace('stop-opacity="1"', 'stop-opacity="0.85"') + closing


def _style_detslice(svg: str) -> str:
    # Only presentation attributes change. SVG coordinates, glyphs and
    # references to gradients and clip paths are left as Stim generated them.
    svg = _DETECTOR_GROUP.sub(_style_detector_group, svg)
    svg = _GRADIENT.sub(_style_gradient, svg)
    svg = _OP_TILE.sub(lambda match: match[0].replace('fill="black"', 'fill="#E8F1EF"'), svg)
    svg = _OP_TEXT.sub(lambda match: match[0].replace('fill="white"', 'fill="#182F35"'), svg)
    return svg.replace('stroke="black"', 'stroke="#182F35"').replace('fill="black"', 'fill="#182F35"')


def _render_slices(circuit: stim.Circuit) -> list[str]:
    # Stim counts intervals from before the first TICK through the final
    # operations. The SVG renderer excludes the empty interval after a
    # top-level trailing TICK (requesting that interval crashes Stim 1.15).
    last = circuit[-1] if len(circuit) else None
    frame_count = circuit.num_ticks + 1
    if isinstance(last, stim.CircuitInstruction) and last.name == "TICK":
        frame_count -= 1

    frames = []
    for tick in range(frame_count):
        try:
            svg = str(circuit.diagram("detslice-with-ops-svg", tick=tick))
        except ValueError as exc:
            raise ValueError(f"Stim could not render DetSlice at tick {tick}: {exc}") from exc
        frames.append(_style_detslice(svg))
    return frames


def detslice_html(circuit: stim.Circuit | str | Path, *, title: str = "DetSlice Diagram") -> str:
    """Render noiseless slices and embed the input circuit for download."""
    if isinstance(circuit, stim.Circuit):
        source = str(circuit)
        filename = "circuit.stim"
    else:
        path = Path(circuit)
        source = path.read_bytes().decode("utf-8")
        filename = path.name
        circuit = stim.Circuit(source)

    clean = circuit.without_noise()
    payload = json.dumps(
        {"frames": _render_slices(clean), "circuit": source, "filename": filename},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    assets = files("lightstim.visualize")
    parts = {
        "__TITLE__": escape(title),
        "__DATA__": base64.b64encode(gzip.compress(payload, mtime=0)).decode("ascii"),
        "__SCRIPT__": "\n\n".join(
            assets.joinpath(f"_detslice_{part}.js").read_text(encoding="utf-8")
            for part in ("trace", "export", "viewer")
        ),
    }
    template = assets.joinpath("_detslice_viewer.html").read_text(encoding="utf-8")
    return _TEMPLATE_MARKER.sub(lambda match: parts[match[0]], template)


def visualize_detslice(
    circuit: stim.Circuit | str | Path, *, title: str = "DetSlice Diagram",
) -> DetsliceVisualization:
    """Return a notebook-displayable viewer for a circuit or Stim file."""
    return DetsliceVisualization(detslice_html(circuit, title=title))


def export_detslice_html(
    circuit: stim.Circuit | str | Path, output: str | Path, *, title: str = "DetSlice Diagram",
) -> Path:
    """Save the standalone DetSlice viewer and return its path."""
    output_path = Path(output)
    if not isinstance(circuit, stim.Circuit) and output_path.exists() and output_path.samefile(circuit):
        raise ValueError("The output path must differ from the source Stim file.")
    return visualize_detslice(circuit, title=title).save_html(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a Stim circuit as a standalone DetSlice viewer.")
    parser.add_argument("circuit", type=Path, help="Path to the input Stim circuit.")
    parser.add_argument("--output", required=True, type=Path, help="Path to write the offline HTML viewer.")
    parser.add_argument("--title", default="DetSlice Diagram")
    args = parser.parse_args()
    try:
        output = export_detslice_html(args.circuit, args.output, title=args.title)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(output)


if __name__ == "__main__":
    main()
