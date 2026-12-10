"""Optional Chromium checks for the standalone DetSlice viewer."""

from pathlib import Path
from zipfile import ZipFile

import pytest
import stim

from lightstim.visualize import export_detslice_html


playwright = pytest.importorskip("playwright.sync_api")
expect = playwright.expect
pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as engine:
        try:
            browser = engine.chromium.launch()
        except playwright.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip("Optional Chromium browser missing; run python -m playwright install chromium")
            raise

        yield browser
        browser.close()


@pytest.fixture
def page(browser):
    page = browser.new_page(offline=True, accept_downloads=True)
    yield page
    page.close()


@pytest.fixture
def repetition_view(page, tmp_path):
    circuit = stim.Circuit.generated("repetition_code:memory", distance=3, rounds=3)
    path = export_detslice_html(circuit, tmp_path / "detslice.html")
    page.goto(path.as_uri())
    expect(page.get_by_role("img", name="Detector slice at tick 0", exact=True)).to_be_visible()
    return page


def test_step_grid_and_filmstrip_share_the_selected_tick(repetition_view):
    page = repetition_view
    expect(page.get_by_role("combobox", name="Atomic operation")).to_have_count(0)
    step = page.get_by_role("button", name="Step", exact=True)
    grid_button = page.get_by_role("button", name="Grid", exact=True)
    filmstrip = page.get_by_role("group", name="Detector slice timeline")
    grid = page.get_by_role("group", name="Detector slice grid")
    expect(step).to_have_attribute("aria-pressed", "true")

    grid_button.click()
    grid.get_by_role("button", name="Tick 2", exact=True).click()
    expect(grid_button).to_have_attribute("aria-pressed", "true")
    expect(filmstrip.get_by_role("button", name="Tick 2", exact=True)).to_have_attribute(
        "aria-current", "step"
    )

    zoom = page.get_by_role("slider", name="Zoom", exact=True)
    zoom.press("End")
    large_tiles = grid.evaluate("grid => getComputedStyle(grid).gridTemplateColumns")
    zoom.press("Home")
    small_tiles = grid.evaluate("grid => getComputedStyle(grid).gridTemplateColumns")
    assert len(small_tiles.split()) > len(large_tiles.split())
    page.get_by_role("button", name="Fit", exact=True).click()
    expect(zoom).to_have_value("100")
    expect(grid.get_by_role("button", name="Tick 2", exact=True)).to_have_attribute(
        "aria-current", "step"
    )

    filmstrip.get_by_role("button", name="Tick 1", exact=True).click()
    expect(grid.get_by_role("button", name="Tick 1", exact=True)).to_have_attribute(
        "aria-current", "step"
    )

    grid.get_by_role("button", name="Tick 3", exact=True).dblclick()
    expect(step).to_have_attribute("aria-pressed", "true")
    expect(grid).to_be_hidden()
    expect(page.get_by_role("img", name="Detector slice at tick 3", exact=True)).to_be_visible()


def test_playback_shortcuts_work_after_fresh_open(repetition_view):
    page = repetition_view
    expect(page.locator("body")).to_be_focused()
    page.keyboard.press("ArrowRight")
    expect(page.locator("#tick")).to_have_text("1")
    page.keyboard.press("Space")
    expect(page.get_by_role("button", name="Pause", exact=True)).to_be_visible()
    page.keyboard.press("Space")
    expect(page.get_by_role("button", name="Play", exact=True)).to_be_visible()


def _credit_contrast(ink, paper, opacity):
    """Contrast of the rendered text after alpha compositing in sRGB."""
    def channels(css_rgb):
        return [int(value) / 255 for value in css_rgb.removeprefix("rgb(").removesuffix(")").split(",")]

    def luminance(rgb):
        linear = [c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4 for c in rgb]
        return sum(weight * c for weight, c in zip((.2126, .7152, .0722), linear))

    background = channels(paper)
    text = [fg * opacity + bg * (1 - opacity) for fg, bg in zip(channels(ink), background)]
    darker, lighter = sorted((luminance(background), luminance(text)))
    return (lighter + .05) / (darker + .05)


def test_credit_sits_below_viewer_and_adapts_to_color_scheme(repetition_view):
    page = repetition_view
    footer = page.get_by_role("contentinfo")
    line = footer.locator(".lightstim-credit-line")
    expect(footer).to_have_text("Built with LightStim · QuTone")
    main = page.get_by_role("main").bounding_box()
    assert footer.bounding_box()["y"] >= main["y"] + main["height"]
    assert 11 <= footer.evaluate("node => parseFloat(getComputedStyle(node).fontSize)") <= 12
    expect(footer).to_have_css("border-top-width", "1px")
    expect(line).to_have_css("opacity", "0.55")
    for theme, background in [("light", "rgb(245, 242, 234)"), ("dark", "rgb(11, 18, 21)")]:
        page.emulate_media(color_scheme=theme)
        expect(footer).to_have_css("background-color", background)
        ink = footer.evaluate("node => getComputedStyle(node).color")
        expect(footer.get_by_role("link", name="LightStim")).to_have_css("color", ink)
        opacity = line.evaluate("node => Number(getComputedStyle(node).opacity)")
        assert _credit_contrast(ink, background, opacity) >= 4.5
    footer.get_by_role("link", name="QuTone").hover()
    expect(line).to_have_css("opacity", "0.9")


def test_atomic_operation_navigation_and_overlapping_readout(page, tmp_path):
    circuit = stim.Circuit("R 0 1\nTICK\nCX 0 1\nTICK\nM 1\nTICK\nM 0\nDETECTOR rec[-1]")
    circuit += stim.Circuit("TICK\nH 0") * 8 + stim.Circuit("TICK\nM 0")
    path = export_detslice_html(circuit, tmp_path / "annotated.html", operations=[
        {"op": "syndrome_extraction", "targets": ["memory"], "tick_start": 1, "tick_end": 2},
        {"op": "mid_data_readout", "targets": ["ancilla"], "tick_start": 1, "tick_end": 2},
        {"op": "data_readout", "targets": ["memory"], "tick_start": 11, "tick_end": 12},
    ])
    page.set_viewport_size({"width": 375, "height": 700})
    page.clock.install()
    page.goto(path.as_uri())
    menu = page.get_by_role("combobox", name="Atomic operation")
    timeline = page.get_by_role("group", name="Atomic operation timeline")
    extraction = timeline.get_by_role("button", name="1. syndrome_extraction · memory · ticks 1–2")
    readout = timeline.get_by_role("button", name="2. mid_data_readout · ancilla · tick 2")
    filmstrip = page.get_by_role("group", name="Detector slice timeline")
    active = page.get_by_role("group", name="Operations at this tick")
    expect(active).to_contain_text("No annotated operation")
    menu.press("ArrowDown")
    expect(menu.locator("option:checked")).to_contain_text("syndrome_extraction · memory · ticks 1–2")
    expect(page.locator("#tick")).to_have_text("1")
    expect(extraction).to_have_attribute("aria-pressed", "true")
    expect(page.locator(".frame[data-in-range]")).to_have_count(2)
    first = filmstrip.get_by_role("button", name="Tick 1", exact=True).bounding_box()
    span = extraction.bounding_box()
    assert abs(span["x"] - first["x"]) <= 2
    assert abs(span["width"] - 2 * first["width"]) <= 2
    assert readout.bounding_box()["y"] >= span["y"] + span["height"]

    page.get_by_role("button", name="Play", exact=True).click()
    page.clock.run_for(900)
    expect(page.locator("#tick")).to_have_text("2")
    expect(active).to_contain_text("syndrome_extraction · memory")
    expect(active).to_contain_text("mid_data_readout · ancilla")
    page.clock.run_for(900)
    expect(page.locator("#tick")).to_have_text("1")

    readout.click()
    expect(menu.locator("option:checked")).to_contain_text("mid_data_readout")
    expect(extraction).to_have_attribute("aria-pressed", "false")
    expect(page.get_by_role("button", name="Play", exact=True)).to_be_visible()
    expect(page.locator(".frame[data-in-range]")).to_have_count(1)
    readout.press("ArrowRight")
    last = timeline.get_by_role("button", name="3. data_readout · memory · tick 12")
    expect(last).to_be_focused()
    expect(page.locator("#tick")).to_have_text("12")
    assert filmstrip.evaluate("el => el.scrollLeft") > 0
    tick12 = filmstrip.get_by_role("button", name="Tick 12", exact=True)
    assert abs(last.bounding_box()["x"] - tick12.bounding_box()["x"]) <= 2
    menu.select_option(label="2. mid_data_readout · ancilla · tick 2")
    page.get_by_role("button", name="Next tick").click()
    expect(page.locator("#tick")).to_have_text("3")
    expect(menu).to_have_value("")
    expect(page.locator(".frame[data-in-range]")).to_have_count(0)
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


def test_detector_chip_focus_tracks_the_tick(repetition_view):
    page = repetition_view
    chips = page.get_by_role("group", name="Detectors for this tick")
    detector = chips.get_by_role("button", name="D0", exact=True)
    detector.click()
    expect(detector).to_be_focused()
    for tick in (1, 2):
        page.keyboard.press("ArrowRight")
        expect(page.locator("#tick")).to_have_text(str(tick))
        expect(detector).to_be_focused()
        expect(detector).to_have_attribute("aria-pressed", "true")

    page.keyboard.press("ArrowRight")
    expect(page.locator("#tick")).to_have_text("3")
    expect(detector).to_have_count(0)
    expect(page.get_by_role("main", name="Detector slice viewer")).to_be_focused()
    page.keyboard.press("ArrowRight")
    expect(page.locator("#tick")).to_have_text("4")


def test_ops_only_hides_nondeterministic_detector_marker_in_step_and_exports(page, tmp_path):
    circuit = stim.Circuit("R 0\nTICK\nMX 0\nDETECTOR rec[-1]")
    path = export_detslice_html(circuit, tmp_path / "nondeterministic.html")
    page.goto(path.as_uri())
    graphic = page.get_by_role("img", name="Detector slice at tick 0", exact=True)
    marker = graphic.locator('circle[stroke="magenta"]')
    reset = graphic.get_by_text("R", exact=True)
    expect(marker).to_have_count(1)
    expect(reset).to_be_visible()
    page.get_by_role("switch", name="Detector regions").click()
    expect(marker).to_have_count(0)
    expect(reset).to_be_visible()

    for mode, label in (("Step", "Download ZIP"), ("Grid", "Download SVG")):
        page.get_by_role("button", name="Export SVG", exact=True).click()
        dialog = page.get_by_role("dialog", name="Export SVG")
        dialog.get_by_role("button", name=mode, exact=True).click()
        with page.expect_download() as pending:
            dialog.get_by_role("button", name=label, exact=True).click()
        download = pending.value.path()
        if mode == "Step":
            with ZipFile(download) as archive:
                svg = archive.read("tick_000.svg").decode("utf-8")
        else:
            svg = Path(download).read_text(encoding="utf-8")
        assert 'stroke="magenta"' not in svg
        assert ">R</text>" in svg
