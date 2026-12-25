"""Bind verified physical gate groups to Stim's single-tick diagram primitives."""

from __future__ import annotations

import re


_DOTS = re.compile(r'<g id="qubit_dots">(.*?)</g>', re.S)
_DOT = re.compile(r'qubit_dot:(\d+):[^"]*" cx="([^"]+)" cy="([^"]+)"')
_TILE = re.compile(r'\s*<rect [^>]+/>\s*<text [^>]* x="([^"]+)" y="([^"]+)"[^>]*>(.*?)</text>')
_ZERO = re.compile(r'\s*<text [^>]*stroke="red" [^>]*>0</text>')
_WIRE = re.compile(r'\s*<path d="([^"]+)" [^>]*stroke-width="5"/>')
_NUMBER = re.compile(r'-?\d+(?:\.\d+)?(?:e[+-]?\d+)?', re.I)
_DARK = r'\s*<circle [^>]*stroke="none" fill="black"/>'
_ENDPOINTS = {
    "CX": re.compile(_DARK + r'\s*<circle [^>]*stroke="black" fill="white"/>\s*<path [^>]+/>'),
    "CZ": re.compile(_DARK * 2),
    "SWAP": re.compile(r'(?:\s*<path [^>]*stroke-width="3"/>){2}'),
}


def _near(point, position):
    # Stim rounds coordinates separately for dots and their offset tiles.
    return all(abs(a - b) < 0.02 for a, b in zip(point, position))


def _tile_end(svg, pos, name, point):
    tile = _TILE.match(svg, pos)
    if not tile or not _near((float(tile[1]), float(tile[2])), point):
        return None
    label = name.replace("SQRT_", "√").replace("_DAG", "†")
    if re.sub("<[^>]+>", "", tile[3]) != label:
        return None
    # An explicit M(0) adds a numeric argument below the measurement.
    zero = _ZERO.match(svg, tile.end())
    return zero.end() if zero else tile.end()


def _glyph_end(svg, pos, name, points):
    if len(points) == 1:
        return _tile_end(svg, pos, name, points[0])
    wire = _WIRE.match(svg, pos)
    if len(points) != 2 or not wire:
        return None
    coords = [float(value) for value in _NUMBER.findall(wire[1])]
    if len(coords) < 4 or not _near(coords[:2], points[0]) or not _near(coords[-2:], points[1]):
        return None
    if name in _ENDPOINTS:
        endpoints = _ENDPOINTS[name].match(svg, wire.end())
        return endpoints.end() if endpoints else None
    if name.startswith("SQRT_"):
        first = _tile_end(svg, wire.end(), name, points[0])
        if first:
            return _tile_end(svg, first, name, points[1])
    return None


def annotate_detslice_gates(svg: str, glyphs: list[dict]) -> str:
    """Wrap Stim glyphs in groups for selection by source operation.

    Input is the unstyled output of detslice-with-ops-svg and the corresponding
    frame's ordered drawing gates. Check the entire layer, including directed
    endpoints and offsets on repeated wires. If the renderer uses an unknown
    shape or ordering, leave the frame viewable without guessing ownership.
    """
    dots = _DOTS.search(svg)
    if not glyphs or not dots:
        return svg
    sites = {int(q): (float(x), float(y)) for q, x, y in _DOT.findall(dots[1])}
    used = set()
    layer = 0
    pos = dots.end()
    result = [svg[:pos]]
    for gate in glyphs:
        # In Stim 1.15 the first reused qubit shifts all subsequent glyphs
        # in this layer, including operations on previously unused qubits.
        if not used.isdisjoint(gate["qubits"]):
            layer += 1
            used.clear()
        used.update(gate["qubits"])
        points = []
        for q in gate["qubits"]:
            if q not in sites:
                return svg
            x, y = sites[q]
            points.append((x + 14 * layer, y + 16 * layer))
        end = _glyph_end(svg, pos, gate["name"], points)
        if end is None:
            return svg
        owners = "".join(f" ds-op-{int(op)}" for op in gate["operation_ids"])
        sources = " ".join(str(int(g)) for g in gate["source_gate_ids"])
        result.append(f'<g class="ds-gate{owners}" data-gate-id="{sources}">{svg[pos:end]}</g>')
        pos = end
    if svg[pos:].strip() != "</svg>":
        return svg
    result.append(svg[pos:])
    return "".join(result)
