"""Atomic operation navigation retains Stim's ticks and physical targets."""

import base64
import gzip
from hashlib import sha256
import json
import re
from xml.etree import ElementTree

import pytest

from lightstim.ir.trace import capture_builders
from lightstim.protocols.cnot_ls import CNOTLSExperiment
from lightstim.protocols.fold_transversal import build_gate_verification_circuit
from lightstim.protocols.rotated_logical_s import build_rotated_s_two_way_circuit
from lightstim.qec_code.surface_code.rotated import RotatedSurfaceCode, RotatedSurfaceCodeExtractionBlock
from lightstim.visualize import detslice_data, export_detslice_html, visualize_detslice
from lightstim.visualize._detslice_gates import annotate_detslice_gates


def _payload(view):
    data = re.search(r'<script [^>]*id="detslice-data"[^>]*>([^<]*)</script>', view.html)
    return json.loads(gzip.decompress(base64.b64decode(data[1])))


def _groups(svg):
    return [g for g in ElementTree.fromstring(svg) if "data-gate-id" in g.attrib]


@pytest.fixture(scope="module")
def folded_h():
    with capture_builders() as builders:
        circuit = build_gate_verification_circuit(
            3, ["fold_transversal_hadamard"], "Z", "X", rounds=2,
            code_patch_class=RotatedSurfaceCode, extraction_block_class=RotatedSurfaceCodeExtractionBlock,
        )
    builder, = builders
    return circuit, builder.atomic_operations


def test_shared_tick_fused_reset_and_folded_gate(folded_h, tmp_path):
    circuit, trace = folded_h
    path = tmp_path / "folded.stim"
    original = b"# Example\r\n" + str(circuit).encode()
    path.write_bytes(original)
    view = visualize_detslice(path, trace=trace)
    payload = _payload(view)
    assert payload["circuit"].encode() == original
    assert payload["source"]["circuit_sha256"] == sha256(original).hexdigest()
    assert payload["source"]["clean_sha256"] == payload["source"]["drawing_sha256"]
    assert "srcdoc=" in view._repr_html_()
    frames = payload["frames"]
    assert len(frames) == circuit.num_ticks + 1 == 36
    assert payload["operations"][2]["ticks"] == [16, 17, 18, 19]
    assert payload["operations"][3]["ticks"][0] == 19
    for tick, counts in [(0, {0: 9, 1: 8}), (19, {2: 2, 3: 8})]:
        groups = _groups(frames[tick])
        assert len(groups) == sum(counts.values())
        for owner, count in counts.items():
            matches = [g for g in groups if f"ds-op-{owner}" in g.get("class").split()]
            assert len(matches) == count
            assert [int(g.get("data-gate-id")) for g in matches] == [
                gate.id for gate in trace[owner].gates if gate.tick == tick
            ]
    assert not _groups(_payload(visualize_detslice(circuit))["frames"][19])


def test_unrecognized_or_reversed_pair_disables_highlight(folded_h):
    circuit, trace = folded_h
    frames = detslice_data(circuit, trace=trace).to_dict()["frames"]
    frame = next(f for f in frames if any(g["name"] == "CX" for g in f["glyphs"]))
    svg = str(circuit.diagram("detslice-with-ops-svg", tick=frame["tick"]))
    assert _groups(annotate_detslice_gates(svg, frame["glyphs"]))
    cx = next(g for g in frame["glyphs"] if g["name"] == "CX")
    cx["qubits"].reverse()
    assert annotate_detslice_gates(svg, frame["glyphs"]) == svg


def test_compact_measure_reset_preserves_two_owners_and_download():
    with capture_builders() as builders:
        circuit = build_rotated_s_two_way_circuit(3, rounds=2)
    trace = builders[0].atomic_operations
    normal = _payload(visualize_detslice(circuit, trace=trace))
    compact = _payload(visualize_detslice(circuit, trace=trace, compact=True))
    assert compact["source"]["transform"] == "mr.v1"
    assert compact["circuit"] == normal["circuit"] == str(circuit)
    assert len(compact["frames"]) == len(normal["frames"])
    assert len(_groups(normal["frames"][15])) == 16
    merged = _groups(compact["frames"][15])
    assert len(merged) == 8
    for group in merged:
        assert group.get("class") == "ds-gate ds-op-1 ds-op-2"
        m, r = (trace.gates[int(i)] for i in group.get("data-gate-id").split())
        assert (m.name, r.name) == ("M", "R")
        assert m.qubits == r.qubits
    assert compact["operations"][1]["parts"]["15"] == ["M of MR"]
    assert compact["operations"][2]["parts"]["15"] == ["R of MR"]


def test_state_events_have_no_frames():
    experiment = CNOTLSExperiment({role: {"distance": 3} for role in "act"})
    circuit = experiment.build()
    payload = _payload(visualize_detslice(circuit, trace=experiment.atomic_operations))
    events = [op for op in payload["operations"] if op["op"].endswith("_coupler")]
    assert len(events) == 4
    for event in events:
        assert not event["ticks"]
        assert not any(f'ds-op-{event["id"]}' in g.get("class").split()
                       for g in _groups(payload["frames"][event["anchor"]]))


def test_legacy_metadata_and_mismatched_circuit_are_rejected(folded_h, tmp_path):
    circuit, trace = folded_h
    with pytest.raises(ValueError, match="either trace or legacy"):
        visualize_detslice(circuit, trace=trace, operations=[])
    with pytest.raises(ValueError):
        export_detslice_html(circuit[:-1], tmp_path / "wrong.html", trace=trace)
    assert not (tmp_path / "wrong.html").exists()


@pytest.mark.integration
def test_shared_tick_selection_in_offline_notebook(folded_h):
    playwright = pytest.importorskip("playwright.sync_api")
    circuit, trace = folded_h
    with playwright.sync_playwright() as engine:
        try:
            browser = engine.chromium.launch()
        except playwright.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip("Optional Chromium browser missing")
            raise
        page = browser.new_page(offline=True)
        # Freeze the clock before opening the iframe so browser startup and
        # click latency cannot advance playback beyond a single interval.
        page.clock.install(time=1000)
        page.clock.pause_at(1060)
        page.set_content(visualize_detslice(circuit, trace=trace)._repr_html_())
        frame = page.frame_locator("iframe")
        menu = frame.locator("#operation")
        playwright.expect(menu).to_have_value("0")
        frame.locator("#play").click()
        page.clock.run_for(900)
        playwright.expect(frame.locator("#tick")).to_have_text("1")
        menu.select_option("2")
        playwright.expect(frame.locator("#tick")).to_have_text("16")
        for _ in range(3):
            frame.locator("#next").click()
        for selected, count, dimmed in [(2, 2, 8), (3, 8, 2), (2, 2, 8)]:
            frame.locator("#active-operations button").nth(selected - 2).click()
            playwright.expect(frame.locator("#tick")).to_have_text("19")
            playwright.expect(menu).to_have_value(str(selected))
            graphic = frame.locator("#canvas .diagram:not(.outgoing)")
            playwright.expect(graphic.locator(".ds-gate:not([opacity])")).to_have_count(count)
            playwright.expect(graphic.locator(".ds-gate[opacity]")).to_have_count(dimmed)
        menu.select_option("")
        playwright.expect(graphic.locator(".ds-gate:not([opacity])")).to_have_count(10)
        browser.close()
