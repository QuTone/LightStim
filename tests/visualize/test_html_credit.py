"""Both standalone HTML exporters share the same optional attribution."""

from xml.etree import ElementTree

import pytest
import stim

from lightstim.qec_code.surface_code.rotated import RotatedSurfaceCode
from lightstim.visualize.detslice_html import detslice_html, export_detslice_html, visualize_detslice
from lightstim.visualize.patch_html import export_patch_html, patch_html


@pytest.mark.parametrize(("subject", "render", "export"), [
    (stim.Circuit("H 0"), detslice_html, export_detslice_html),
    (RotatedSurfaceCode(distance=3), patch_html, export_patch_html),
], ids=["detslice", "patch"])
def test_standalone_credit_follows_diagram_and_can_be_omitted(subject, render, export, tmp_path):
    document = render(subject)
    assert document.count("<footer") == 1
    start = document.index("<footer", document.index("</main>"))
    footer = ElementTree.fromstring(document[start:document.index("</footer>", start) + len("</footer>")])
    assert " ".join("".join(footer.itertext()).split()) == "Built with LightStim · QuTone"
    links = footer.findall(".//a")
    assert [(a.text, a.get("href")) for a in links] == [
        ("LightStim", "https://github.com/QuTone/LightStim"),
        ("QuTone", "https://github.com/QuTone"),
    ]
    for link in links:
        assert link.get("target") == "_blank"
        assert {"noopener", "noreferrer"} <= set(link.get("rel", "").split())

    output = export(subject, tmp_path / "plain.html", show_credit=False)
    plain = output.read_text(encoding="utf-8")
    assert "<footer" not in plain
    assert "Built with" not in plain
    assert plain == render(subject, show_credit=False)


@pytest.mark.parametrize("make_view", [
    lambda **opts: visualize_detslice(stim.Circuit("H 0"), **opts),
    lambda **opts: RotatedSurfaceCode(distance=3).visualize(**opts),
], ids=["detslice", "patch"])
def test_notebook_links_are_enabled_by_the_exporter(make_view):
    view = make_view()
    assert "allow-popups" in view._repr_html_()
    assert "allow-popups" not in make_view(show_credit=False)._repr_html_()
    # Wrapping an existing document keeps the original sandbox permissions.
    assert "allow-popups" not in type(view)(view.html)._repr_html_()
