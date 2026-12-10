"""Standalone DetSlice exports preserve Stim frames and circuit downloads."""

import base64
import gzip
import json
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

import pytest
import stim

from lightstim.ir.builder import CircuitBuilder, DataReadoutStage
from lightstim.ir.qec_system import QECSystem
from lightstim.ir.tracker import SyndromeTracker
from lightstim.qec_code.surface_code.rotated import RotatedSurfaceCode, RotatedSurfaceCodeExtractionBlock
from lightstim.qec_code.surface_code.rotated.operation import RotatedSurfaceCodeLogicalOpSet
from lightstim.visualize import export_detslice_html, visualize_detslice
from lightstim.visualize.detslice_html import detslice_html


class _Document(HTMLParser):
    def __init__(self, source):
        super().__init__()
        self.payload_parts = []
        self.titles = []
        self.iframes = []
        self.resource_urls = []
        self._reading_payload = False
        self._reading_title = False
        self.feed(source)

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "script" and attributes.get("id") == "detslice-data":
            assert attributes.get("type") == "application/octet-stream"
            self._reading_payload = True
        elif tag == "title":
            self._reading_title = True
        elif tag == "iframe":
            self.iframes.append(attributes)

        if tag in {"script", "img"} and attributes.get("src"):
            self.resource_urls.append(attributes["src"])
        elif tag == "link" and attributes.get("rel") == "stylesheet":
            self.resource_urls.append(attributes["href"])

    def handle_data(self, data):
        if self._reading_payload:
            self.payload_parts.append(data)
        elif self._reading_title:
            self.titles.append(data)

    def handle_endtag(self, tag):
        if tag == "script":
            self._reading_payload = False
        elif tag == "title":
            self._reading_title = False

    def payload(self):
        compressed = base64.b64decode("".join(self.payload_parts).strip(), validate=True)
        return json.loads(gzip.decompress(compressed).decode("utf-8"))


def _svg(svg):
    root = ElementTree.fromstring(svg)
    assert root.tag == "{http://www.w3.org/2000/svg}svg"
    return root


def _gate_glyphs(svg):
    return [node.text for node in svg.iter("{http://www.w3.org/2000/svg}text")]


def test_repeated_circuit_contains_stim_operations_detector_regions_and_final_readout():
    circuit = stim.Circuit("""
        QUBIT_COORDS(0, 0) 0
        R 0
        REPEAT 2 {
            TICK
            M 0
            DETECTOR rec[-1]
            TICK
            R 0
        }
        TICK
        M 0
    """)
    payload = _Document(detslice_html(circuit)).payload()
    frames = [_svg(frame) for frame in payload["frames"]]
    assert len(frames) == circuit.num_ticks + 1
    assert [_gate_glyphs(frame) for frame in frames] == [["R"], ["M"], ["R"], ["M"], ["R"], ["M"]]
    assert [
        (tick, node.get("data-det"), node.get("data-basis"))
        for tick, frame in enumerate(frames)
        for node in frame.iter()
        if "ds-det" in node.get("class", "").split()
    ] == [(0, "0", "z"), (2, "1", "z")]
    assert payload["circuit"] == str(circuit)
    assert stim.Circuit(payload["circuit"]) == circuit


@pytest.mark.parametrize("readout", ["data_readout", "staged_data_readout", "apply_staged_data_readout"])
def test_zoo_builder_boundaries_label_overlapping_reset_and_final_readout(readout):
    system = QECSystem()
    system.add_patch(RotatedSurfaceCode(distance=3), name="memory")
    builder = CircuitBuilder(SyndromeTracker(system.num_qubits, system.num_logicals), system)
    builder.write_coordinates()
    basis = {q: "Z" for q in system.data_indices}

    # The Zoo records the number of TICKs before and after each builder call.
    builder.initialize(basis, n=system.num_qubits)
    reset_end = builder.circuit.num_ticks
    builder.apply_syndrome_extraction(RotatedSurfaceCodeExtractionBlock(system).circuit, rounds=1)
    extraction_end = builder.circuit.num_ticks
    if readout == "data_readout":
        builder.apply_data_readout(basis)
    else:
        builder.apply_staged_data_readout(basis, (DataReadoutStage(tuple(basis)),))
    readout_end = builder.circuit.num_ticks
    bundle = {
        "metrics": {"ticks": readout_end},
        "stages": [
            {"op": "initialize", "targets": ["memory"], "tick_start": 0, "tick_end": reset_end},
            {"op": "syndrome_extraction", "targets": ["@active"],
             "tick_start": reset_end, "tick_end": extraction_end},
            {"op": readout, "targets": ["memory"],
             "tick_start": extraction_end, "tick_end": readout_end},
        ],
    }

    view = visualize_detslice(builder.circuit, operations=bundle)
    annotated = _Document(view.html).payload()
    plain = _Document(detslice_html(builder.circuit)).payload()
    assert not plain.get("operations")
    assert annotated["frames"] == plain["frames"]
    assert annotated["circuit"] == plain["circuit"] == str(builder.circuit)
    assert reset_end == 0
    assert readout_end == extraction_end + 1
    assert readout_end == len(annotated["frames"]) - 1
    assert annotated["operations"] == [
        {"op": "initialize", "targets": ["memory"], "start": 0, "end": 0},
        {"op": "syndrome_extraction", "targets": ["@active"], "start": 0, "end": extraction_end},
        {"op": readout, "targets": ["memory"], "start": readout_end, "end": readout_end},
    ]
    final_glyphs = _gate_glyphs(_svg(annotated["frames"][readout_end]))
    assert final_glyphs == ["M"] * len(system.data_indices)


def test_metadata_requires_a_rendered_frame_after_a_trailing_tick():
    circuit = stim.Circuit("M 0\nTICK")
    stages = [{"op": "syndrome_extraction", "tick_start": 0, "tick_end": 1}]
    payload = _Document(detslice_html(circuit, operations=stages)).payload()
    assert len(payload["frames"]) == 1
    assert payload["operations"] == [{"op": "syndrome_extraction", "targets": [], "start": 0, "end": 0}]

    with pytest.raises(ValueError, match="no renderable frame"):
        detslice_html(circuit, operations=[{"op": "data_readout", "tick_start": 0, "tick_end": 1}])


@pytest.mark.parametrize(("op", "existing_tick"), [("unitary_block", False), ("logical_op", True)])
def test_fold_transversal_h_requires_explicit_frames_for_all_layers(op, existing_tick):
    system = QECSystem()
    patch = system.add_patch(RotatedSurfaceCode(distance=3), name="memory")
    builder = CircuitBuilder(SyndromeTracker(system.num_qubits, system.num_logicals), system)
    builder.write_coordinates()
    builder.initialize({q: "Z" for q in system.data_indices}, n=system.num_qubits)
    builder.apply_syndrome_extraction(RotatedSurfaceCodeExtractionBlock(system).circuit)
    if existing_tick:
        builder.circuit.append("TICK")
    start = builder.circuit.num_ticks
    RotatedSurfaceCodeLogicalOpSet(RotatedSurfaceCodeExtractionBlock).fold_transversal_hadamard(builder, patch)
    end = builder.circuit.num_ticks
    with pytest.raises(ValueError, match="frame_start.*frame_end"):
        detslice_html(builder.circuit, operations=[{"op": op, "tick_start": start, "tick_end": end}])

    first = start if existing_tick else start + 1
    stages = [{"op": op, "frame_start": first, "frame_end": end}]
    annotated = _Document(detslice_html(builder.circuit, operations=stages)).payload()
    plain = _Document(detslice_html(builder.circuit)).payload()
    assert annotated["frames"] == plain["frames"]
    assert _gate_glyphs(_svg(annotated["frames"][first])) == ["H"] * len(system.data_indices)
    assert end == first + 3  # The three SWAP layers complete the d=3 fold.
    assert annotated["operations"] == [{"op": op, "targets": [], "start": first, "end": end}]


@pytest.mark.parametrize(("op", "start", "end"), [("logical_op", 3, 4), ("unitary_block", 4, 5)])
def test_single_unitary_layer_matches_either_count_boundary_inside_repeat(op, start, end):
    circuit = stim.Circuit("REPEAT 2 {\nR 0 1\nTICK\nCX 0 1\nTICK\nM 0 1\nTICK\n}")
    stage = {"op": op, "tick_start": start, "tick_end": end}
    payload = _Document(detslice_html(circuit, operations=[stage])).payload()
    assert payload["operations"] == [{"op": op, "targets": [], "start": 4, "end": 4}]


def test_counts_without_any_unitary_layer_require_explicit_frames():
    circuit = stim.Circuit("R 0\nTICK\nM 0")
    with pytest.raises(ValueError, match="frame_start.*frame_end"):
        detslice_html(circuit, operations=[{"op": "logical_op", "tick_start": 0, "tick_end": 1}])


def test_explicit_frames_follow_the_authors_schedule():
    circuit = stim.Circuit("H 0\nTICK\nM 0")
    stage = {"op": "custom readout", "frame_start": 0, "frame_end": 1}
    payload = _Document(detslice_html(circuit, operations=[stage])).payload()
    assert payload["operations"] == [{"op": "custom readout", "targets": [], "start": 0, "end": 1}]
    for invalid in (dict(stage, frame_end=2), dict(stage, tick_start=0, tick_end=1)):
        with pytest.raises(ValueError):
            detslice_html(circuit, operations=[invalid])


@pytest.mark.parametrize(
    ("text", "glyphs"),
    [
        ("H 0", [["H"]]),
        ("H 0\nTICK", [["H"]]),
        ("REPEAT 2 {\n H 0\n TICK\n}", [["H"], ["H"], []]),
    ],
    ids=["no-tick", "trailing-top-level-tick", "trailing-repeat-tick"],
)
def test_gate_only_circuits_have_the_renderable_stim_layers(text, glyphs):
    circuit = stim.Circuit(text)
    payload = _Document(detslice_html(circuit)).payload()
    frames = [_svg(frame) for frame in payload["frames"]]
    assert [_gate_glyphs(frame) for frame in frames] == glyphs
    assert all(
        "ds-det" not in node.get("class", "").split()
        for frame in frames
        for node in frame.iter()
    )


@pytest.mark.parametrize("as_string", [False, True], ids=["path", "string-path"])
def test_file_input_preserves_its_exact_utf8_comments_crlf_and_filename(tmp_path, as_string):
    source = tmp_path / "memory preview.stim"
    original = "# Circuit notes: |Y⟩\r\nR 0\r\nTICK\r\nM 0\r\nDETECTOR rec[-1]\r\n".encode()
    source.write_bytes(original)
    payload = _Document(detslice_html(str(source) if as_string else source)).payload()
    assert payload["filename"] == source.name
    assert payload["circuit"].encode() == original
    assert stim.Circuit(payload["circuit"]) == stim.Circuit("R 0\nTICK\nM 0\nDETECTOR rec[-1]")


def test_view_draws_noiseless_ticks_and_keeps_the_noisy_file_for_download(tmp_path):
    original = (
        b"# Noisy measurement and reset remain in the downloaded circuit\r\n"
        b"QUBIT_COORDS(0, 0) 0\r\n"
        b"RX 0\r\n"
        b"DEPOLARIZE1(0.02) 0\r\n"
        b"TICK\r\n"
        b"MRX(0.05) 0\r\n"
        b"DETECTOR rec[-1]\r\n"
        b"TICK\r\n"
        b"MX(0.1) 0\r\n"
        b"DETECTOR rec[-1]\r\n"
    )
    source = tmp_path / "noisy.stim"
    source.write_bytes(original)
    circuit = stim.Circuit(original.decode())
    payload = _Document(detslice_html(source)).payload()
    noiseless = _Document(detslice_html(circuit.without_noise())).payload()

    assert payload["frames"] == noiseless["frames"]
    frames = [_svg(frame) for frame in payload["frames"]]
    assert [_gate_glyphs(frame) for frame in frames] == [["R"], ["MR"], ["M"]]
    assert [
        sum("ds-det" in node.get("class", "").split() for node in frame.iter())
        for frame in frames
    ] == [1, 1, 0]
    assert payload["filename"] == source.name
    assert payload["circuit"].encode() == original
    assert stim.Circuit(payload["circuit"]) == circuit


def test_saved_view_and_notebook_embed_preserve_escaped_standalone_document(tmp_path):
    title = 'literal __TITLE__ & </title><img src=x onerror="alert(1)">'
    circuit = stim.Circuit("H 0")
    view = visualize_detslice(circuit, title=title, show_credit=False)
    assert "<footer" not in view.html
    document = _Document(view.html)
    output = tmp_path / "nested" / "detector slices.html"
    assert view.save_html(output) == output
    assert output.read_text(encoding="utf-8") == view.html
    assert title in "".join(document.titles)
    assert title not in view.html
    assert all(url.startswith("data:") for url in document.resource_urls)

    notebook = _Document(view._repr_html_())
    (iframe,) = notebook.iframes
    assert iframe["srcdoc"] == view.html
    assert _Document(iframe["srcdoc"]).payload() == document.payload()

    exported = export_detslice_html(circuit, tmp_path / "export.html", title=title)
    payload = _Document(exported.read_text(encoding="utf-8")).payload()
    assert payload["circuit"] == str(circuit)
    assert [_gate_glyphs(_svg(frame)) for frame in payload["frames"]] == [["H"]]


@pytest.mark.parametrize(
    "make_link", [None, Path.hardlink_to, Path.symlink_to], ids=["same-path", "hardlink", "symlink"],
)
def test_export_rejects_outputs_that_alias_the_source(tmp_path, make_link):
    source = tmp_path / "input.stim"
    original = b"# Original circuit\r\nH 0\r\n"
    source.write_bytes(original)
    output = source
    if make_link is not None:
        output = tmp_path / "output.html"
        make_link(output, source)

    with pytest.raises(ValueError, match="output path must differ"):
        export_detslice_html(source, output)

    assert source.read_bytes() == original


@pytest.mark.parametrize(("namespace", "credit_args"), [("visualize", ["--no-credit"]), ("frontend", [])])
def test_cli_writes_portable_export_with_original_circuit(tmp_path, namespace, credit_args):
    source = tmp_path / "test.stim"
    source.write_bytes(b"# Input from the CLI\r\nH 0\r\n")
    output = tmp_path / "nested" / "detslice.html"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            f"lightstim.{namespace}.detslice_html",
            str(source),
            "--output",
            str(output),
            "--title",
            "CLI example <1>",
            *credit_args,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert "RuntimeWarning" not in result.stderr
    html = output.read_text(encoding="utf-8")
    assert ("<footer" in html) == (not credit_args)
    document = _Document(html)
    payload = document.payload()
    assert "CLI example <1>" in "".join(document.titles)
    assert payload["filename"] == source.name
    assert payload["circuit"].encode() == source.read_bytes()
    assert len(payload["frames"]) == 1
    assert all(url.startswith("data:") for url in document.resource_urls)


def test_cli_accepts_stage_list_and_preserves_generic_half_open_window(tmp_path):
    source = tmp_path / "logical.stim"
    source.write_text("H 0\nTICK\nH 0\nTICK\nM 0\n", encoding="utf-8")
    stages = [
        {"op": "prepare", "targets": ["a"], "tick_start": 0, "tick_end": 2},
        {"op": "mid_data_readout", "targets": ["a"], "tick_start": 1, "tick_end": 2},
    ]
    sidecar = tmp_path / "stages.json"
    sidecar.write_text(json.dumps(stages), encoding="utf-8")
    output = tmp_path / "viewer.html"
    subprocess.run(
        [sys.executable, "-m", "lightstim.visualize.detslice_html", str(source),
         "--operations", str(sidecar), "--output", str(output)],
        check=True, capture_output=True, timeout=20,
    )
    payload = _Document(output.read_text(encoding="utf-8")).payload()
    assert payload["operations"] == [
        {"op": "prepare", "targets": ["a"], "start": 0, "end": 1},
        {"op": "mid_data_readout", "targets": ["a"], "start": 2, "end": 2},
    ]


@pytest.mark.parametrize(
    "failure", ["malformed-json", "invalid-bounds", "mismatched-bundle", "alias-circuit", "alias-sidecar"],
)
def test_cli_operation_errors_leave_inputs_and_previous_output_intact(tmp_path, failure):
    source = tmp_path / "input.stim"
    source.write_bytes(b"# Original circuit\r\nR 0\r\nTICK\r\nM 0\r\n")
    sidecar = tmp_path / "bundle.json"
    stage = {"op": "data_readout", "targets": ["a"], "tick_start": 0, "tick_end": 1}
    bundle = {"stages": [stage]}
    if failure == "invalid-bounds":
        stage["tick_end"] = 2
    if failure == "mismatched-bundle":
        bundle["metrics"] = {"ticks": 2}
    sidecar.write_text("{" if failure == "malformed-json" else json.dumps(bundle), encoding="utf-8")
    output = tmp_path / "previous.html"
    output.write_bytes(b"Previous viewer")
    destination = {"alias-circuit": source, "alias-sidecar": sidecar}.get(failure, output)
    original_bytes = {path: path.read_bytes() for path in (source, sidecar, output)}

    result = subprocess.run(
        [sys.executable, "-m", "lightstim.visualize.detslice_html", str(source),
         "--operations", str(sidecar), "--output", str(destination)],
        capture_output=True, text=True, timeout=20,
    )
    assert result.returncode != 0
    assert "error:" in result.stderr
    assert {path: path.read_bytes() for path in original_bytes} == original_bytes
