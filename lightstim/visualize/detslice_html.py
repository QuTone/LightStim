"""Export a Stim circuit as a self-contained, animated detector slice viewer.

Use :func:`visualize_detslice` for a notebook view, or save the viewer with::

    python -m lightstim.visualize.detslice_html circuit.stim --output detslice.html

Pass ``trace=builder.atomic_operations`` in Python to select the gates of an
atomic operation. The CLI also accepts legacy frame labels in operations.json.

Stim supplies the geometry, operations and detector regions from a noiseless
copy of the circuit. When reading a file, the original Stim text is embedded
for download, including its comments and line endings. The viewer runs offline
in a browser with DecompressionStream.
Each tick has its own SVG, so export time and file size grow with the circuit.
"""

from __future__ import annotations

import argparse
import base64
from bisect import bisect_left, bisect_right
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
import gzip
from hashlib import sha256
from html import escape
from importlib.resources import files
import json
from pathlib import Path
import re

import stim

from lightstim.ir.trace import AtomicOperationTrace

from ._credit import CREDIT_CSS, CREDIT_HTML
from ._detslice_gates import annotate_detslice_gates
from .detslice_data import detslice_data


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
_TEMPLATE_MARKER = re.compile(r"__TITLE__|__DATA__|__SCRIPT__|__CREDIT_HTML__|__CREDIT_CSS__")

_OperationMetadata = dict | list


@dataclass(frozen=True)
class DetsliceVisualization:
    """An offline HTML snapshot that can also display in a trusted notebook."""

    html: str
    _credit_links: bool = field(default=False, kw_only=True, repr=False, compare=False)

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
        popups = " allow-popups allow-popups-to-escape-sandbox" if self._credit_links else ""
        return (
            '<iframe title="LightStim Detector Slice Diagram" '
            f'sandbox="allow-scripts allow-downloads{popups}" '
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


def _render_slices(circuit: stim.Circuit, annotations: list[dict] | None = None) -> list[str]:
    from .detslice_data import _frame_count

    frame_count = _frame_count(circuit)
    frames = []
    for tick in range(frame_count):
        try:
            svg = str(circuit.diagram("detslice-with-ops-svg", tick=tick))
        except ValueError as exc:
            raise ValueError(f"Stim could not render DetSlice at tick {tick}: {exc}") from exc
        if annotations is not None:
            svg = annotate_detslice_gates(svg, annotations[tick]["glyphs"])
        frames.append(_style_detslice(svg))
    return frames


def _unitary_ticks(circuit: stim.Circuit) -> set[int]:
    """Collect frames containing unitary gates without expanding repeated instructions."""
    result = set()
    tick = 0
    for inst in circuit:
        if isinstance(inst, stim.CircuitRepeatBlock):
            body = inst.body_copy()
            stride = body.num_ticks
            span = stride * inst.repeat_count
            for local in _unitary_ticks(body):
                first = tick + local
                if stride:
                    result.update(range(first, first + span, stride))
                else:
                    result.add(first)
            tick += span
        elif inst.name == "TICK":
            tick += 1
        elif stim.gate_data(inst.name).is_unitary:
            result.add(tick)
    return result


def _operation_window(stage: dict, index: int, num_ticks: int, frame_count: int,
                      get_unitary_ticks: Callable[[], list[int]]) -> tuple[int, int]:
    op = stage["op"].removeprefix("apply_")
    explicit = "frame_start" in stage or "frame_end" in stage
    if explicit:
        if "tick_start" in stage or "tick_end" in stage:
            raise ValueError(f"Operation {index} ({op}) mixes frame bounds and builder TICK counts.")
        first, last, limit = "frame_start", "frame_end", frame_count - 1
    else:
        first, last, limit = "tick_start", "tick_end", num_ticks
    start = stage.get(first)
    end = stage.get(last)
    if type(start) is not int or type(end) is not int or not 0 <= start <= end <= limit:
        raise ValueError(
            f"Operation {index} ({op}): expected integer bounds with 0 <= {first} <= {last} <= {limit}."
        )
    if explicit:
        return start, end

    # All staged readouts share a physical measurement layer. Extraction
    # includes its final measurements. Zero-TICK calls can share a frame.
    if op in {"data_readout", "mid_data_readout", "staged_data_readout"}:
        start = end
    elif op in {"logical_op", "unitary_block"}:
        # The leading TICK can be inserted by this call or reused from the
        # previous one. Counts alone cannot assign gates at either boundary.
        if start != end:
            unitary_ticks = get_unitary_ticks()
            left = bisect_left(unitary_ticks, start)
            right = bisect_right(unitary_ticks, min(end, frame_count - 1))
            if right - left != 1:
                raise ValueError(
                    f"Operation {index} ({op}) has {right - left} candidate unitary frames "
                    f"in ticks {start}–{end}; supply explicit frame_start and frame_end."
                )
            start = end = unitary_ticks[left]
    elif op != "syndrome_extraction":
        end = max(start, end - 1)
    end = min(end, frame_count - 1)
    if start > end:
        raise ValueError(f"Operation {index} ({op}) has no renderable frame at tick {start}.")
    return start, end


def _operation_frames(metadata: _OperationMetadata, circuit: stim.Circuit, frame_count: int) -> list[dict]:
    num_ticks = circuit.num_ticks
    if isinstance(metadata, dict):
        stages = metadata.get("stages")
        metrics = metadata.get("metrics", {})
        if not isinstance(metrics, dict):
            raise ValueError("Compiled bundle metrics must be an object.")
        if "ticks" in metrics and (type(metrics["ticks"]) is not int or metrics["ticks"] != num_ticks):
            raise ValueError(f"Compiled bundle metrics.ticks must match the circuit's {num_ticks} TICKs.")
    else:
        stages = metadata
    if not isinstance(stages, list):
        raise ValueError("Expected an array of operations or a compiled bundle with a stages array.")

    @cache
    def get_unitary_ticks() -> list[int]:
        return sorted(_unitary_ticks(circuit))

    operations = []
    for index, stage in enumerate(stages):
        if not isinstance(stage, dict):
            raise ValueError(f"Operation {index} must be an object.")
        op = stage.get("op")
        if not isinstance(op, str) or not op.strip():
            raise ValueError(f"Operation {index} needs a nonempty op name.")
        targets = stage.get("targets", [])
        if not isinstance(targets, list) or not all(isinstance(target, str) for target in targets):
            raise ValueError(f"Operation {index} ({op}): targets must be an array of strings.")
        start, end = _operation_window(stage, index, num_ticks, frame_count, get_unitary_ticks)
        operations.append({"op": op, "targets": targets, "start": start, "end": end})
    return operations


def _trace_labels(record: dict) -> list[dict]:
    """Retain exact tick membership and identify each part of a shared MR tile."""
    labels = [
        {
            "id": op["id"], "op": op["kind"], "targets": op["targets"],
            "ticks": op["ticks"], "anchor": op["anchor_tick"],
            "logical": op["logical_operation"], "rounds": op["rounds"],
        }
        for op in record["operations"]
    ]
    if record["source"]["transform"] == "identity":
        return labels
    for frame in record["frames"]:
        for glyph in frame["glyphs"]:
            if len(glyph["source_gate_ids"]) < 2:
                continue
            for gate_id in glyph["source_gate_ids"]:
                gate = record["gates"][gate_id]
                owner = gate["operation_id"]
                if owner is None:
                    continue
                parts = labels[owner].setdefault("parts", {}).setdefault(frame["tick"], [])
                part = f'{gate["name"]} of {glyph["name"]}'
                if part not in parts:
                    parts.append(part)
    return labels


def detslice_html(
    circuit: stim.Circuit | str | Path, *, title: str = "DetSlice Diagram",
    trace: AtomicOperationTrace | None = None, compact: bool = False,
    clean: stim.Circuit | str | Path | None = None,
    operations: _OperationMetadata | None = None, show_credit: bool = True,
) -> str:
    """Render noiseless slices, optionally highlighting individual atomic operations.

    Pass ``trace=builder.atomic_operations`` to associate the physical targets
    of each operation with their original TICKs. If two operations share a
    tick, either can be selected on the same diagram. Unsupported SVG shapes
    retain the original drawing without a gate highlight. See
    :func:`lightstim.visualize.detslice_data` for ``clean`` and ``compact``.

    The legacy ``operations`` argument accepts a decoded bundle or a list of
    operations and only labels frame ranges. Use it separately from ``trace``.
    Each entry supplies an ``op`` name, an optional list of string ``targets``, and either
    the LightStim builder's ``tick_start`` and ``tick_end`` counts before and
    after its call, or explicit ``frame_start`` and ``frame_end`` indices
    (zero-based, both inclusive). Frame ranges may overlap. For unitary blocks
    spanning TICKs, supply frame bounds if the circuit does not identify a
    single candidate layer containing unitary gates between the counts.
    Set ``show_credit=False`` to omit the attribution footer.
    """
    if trace is not None and operations is not None:
        raise ValueError("Specify either trace or legacy operations.")
    if isinstance(circuit, stim.Circuit):
        source = str(circuit)
        filename = "circuit.stim"
    else:
        path = Path(circuit)
        source = path.read_bytes().decode("utf-8")
        filename = path.name
    data = {"circuit": source, "filename": filename}
    annotations = None
    if trace is not None or compact or clean is not None:
        slices = detslice_data(circuit, trace=trace, compact=compact, clean=clean)
        record = slices.to_dict()
        if record["source"]["circuit_sha256"] != sha256(source.encode("utf-8")).hexdigest():
            raise ValueError("The source circuit changed during export.")
        drawing = slices.drawing_circuit
        data["source"] = record["source"]
        if trace is not None:
            annotations = record["frames"]
            data["operations"] = _trace_labels(record)
    else:
        raw = circuit if isinstance(circuit, stim.Circuit) else stim.Circuit(source)
        drawing = raw.without_noise()
    data["frames"] = _render_slices(drawing, annotations)
    if operations is not None:
        data["operations"] = _operation_frames(operations, drawing, len(data["frames"]))
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    assets = files("lightstim.visualize")
    parts = {
        "__TITLE__": escape(title),
        "__CREDIT_HTML__": CREDIT_HTML if show_credit else "",
        "__CREDIT_CSS__": CREDIT_CSS if show_credit else "",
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
    trace: AtomicOperationTrace | None = None, compact: bool = False,
    clean: stim.Circuit | str | Path | None = None,
    operations: _OperationMetadata | None = None, show_credit: bool = True,
) -> DetsliceVisualization:
    """Return a notebook viewer with optional operation metadata (see :func:`detslice_html`)."""
    document = detslice_html(
        circuit, title=title, trace=trace, compact=compact, clean=clean,
        operations=operations, show_credit=show_credit,
    )
    return DetsliceVisualization(document, _credit_links=show_credit)


def export_detslice_html(
    circuit: stim.Circuit | str | Path, output: str | Path, *, title: str = "DetSlice Diagram",
    trace: AtomicOperationTrace | None = None, compact: bool = False,
    clean: stim.Circuit | str | Path | None = None,
    operations: _OperationMetadata | None = None, show_credit: bool = True,
) -> Path:
    """Save an offline viewer with optional operation metadata (see :func:`detslice_html`)."""
    output_path = Path(output)
    for source in (circuit, clean):
        if isinstance(source, (str, Path)) and output_path.exists() and output_path.samefile(source):
            raise ValueError("The output path must differ from the source Stim file.")
    view = visualize_detslice(
        circuit, title=title, trace=trace, compact=compact, clean=clean,
        operations=operations, show_credit=show_credit,
    )
    return view.save_html(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a Stim circuit as a standalone DetSlice viewer.")
    parser.add_argument("circuit", type=Path, help="Path to the input Stim circuit.")
    parser.add_argument("--output", required=True, type=Path, help="Path to write the offline HTML viewer.")
    parser.add_argument("--title", default="DetSlice Diagram")
    parser.add_argument("--no-credit", dest="show_credit", action="store_false", help="Omit the attribution footer.")
    parser.add_argument(
        "--operations", type=Path,
        help="QEC Protocol Zoo compiled bundle or JSON array with builder TICK counts or inclusive frame ranges.",
    )
    args = parser.parse_args()
    try:
        operations = None
        if args.operations is not None:
            if args.output.exists() and args.output.samefile(args.operations):
                raise ValueError("The output path must differ from the operations file.")
            operations = json.loads(args.operations.read_text(encoding="utf-8"))
            if operations is None:
                raise ValueError("Expected operations JSON to contain a bundle or an array.")
        output = export_detslice_html(
            args.circuit, args.output, title=args.title, operations=operations, show_credit=args.show_credit,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(output)


if __name__ == "__main__":
    main()
