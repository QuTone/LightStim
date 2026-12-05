"""Optional Chromium check for the standalone viewer's tick navigation."""

import pytest
import stim

from lightstim.frontend.detslice_html import export_detslice_html


playwright = pytest.importorskip("playwright.sync_api")
expect = playwright.expect
pytestmark = pytest.mark.integration


def test_step_grid_and_filmstrip_share_the_selected_tick(tmp_path):
    circuit = stim.Circuit.generated("repetition_code:memory", distance=3, rounds=3)
    path = export_detslice_html(circuit, tmp_path / "detslice.html")

    with playwright.sync_playwright() as engine:
        try:
            browser = engine.chromium.launch()
        except playwright.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip("Optional Chromium browser missing; run python -m playwright install chromium")
            raise

        try:
            page = browser.new_page(offline=True)
            page.goto(path.as_uri())
            step = page.get_by_role("button", name="Step", exact=True)
            grid_button = page.get_by_role("button", name="Grid", exact=True)
            filmstrip = page.get_by_role("group", name="Detector slice timeline")
            grid = page.get_by_role("group", name="Detector slice grid")
            expect(step).to_have_attribute("aria-pressed", "true")
            expect(page.get_by_role("img", name="Detector slice at tick 0", exact=True)).to_be_visible()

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
        finally:
            browser.close()
