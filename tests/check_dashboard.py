"""Optional Playwright check. Run with the local dashboard already running."""

import argparse
import csv
import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def exercise(page, url, width):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on(
        "console",
        lambda event: errors.append(event.text) if event.type == "error" else None,
    )
    page.set_viewport_size({"width": width, "height": 920})
    page.goto(url)
    expect(page.locator("#prediction")).to_have_text("Baseline")
    assert page.evaluate("document.documentElement.scrollWidth") == width
    page.locator("#next").click()
    expect(page.locator("#subject")).to_have_value("05")
    page.locator("#previous").click()
    expect(page.locator("#subject")).to_have_value("04")
    page.get_by_role("button", name="Arithmetic", exact=True).click()
    expect(page.locator("#match")).to_have_text("Misclassified")
    page.locator("#channels").select_option("Temporal")
    page.locator("#start").press("End")
    expect(page.locator("#start")).to_have_value("4")
    page.get_by_role("button", name="8 s").click()
    expect(page.locator("#start")).to_be_disabled()
    expect(page.locator("#start")).to_have_value("0")
    for plot in ["#trace", "#spectrum"]:
        page.locator(plot).hover()
        expect(page.locator(plot + " output")).to_contain_text("µV")
    page.locator("#open-map").click()
    page.locator("#map-band").select_option("beta")
    page.locator("#map-channel").select_option("Fp1")
    expect(page.locator("#map-baseline-value")).to_contain_text("Fp1")
    assert page.locator("#map-arithmetic circle").count() == 22
    page.keyboard.press("Escape")
    page.locator("#methods").click()
    page.locator("#go-evaluation").click()
    expect(page.locator("#accuracy")).to_have_text("75.0%")
    assert page.evaluate("document.documentElement.scrollWidth") == width
    page.locator('[data-cell="10"]').click()
    expect(page.locator("#rows tr")).to_have_count(2)
    page.locator("#filter").select_option("wrong")
    expect(page.locator("#rows tr")).to_have_count(6)
    page.locator("#rows button").last.click()
    expect(page.locator("#match")).to_have_text("Misclassified")
    page.locator("nav a[href='#evaluation']").click()
    page.locator("#effect").select_option("none")
    expect(page.locator("#accuracy")).to_have_text("50.0%")
    page.locator("#effect").select_option("strong")
    expect(page.locator("#accuracy")).to_have_text("91.7%")
    with page.expect_download() as event:
        page.locator("#csv").click()
    with Path(event.value.path()).open() as file:
        rows = list(csv.DictReader(file))
        assert (
            len(rows) == 24
            and sum(r["condition"] == r["prediction"] for r in rows) == 22
        )
    with page.expect_download() as event:
        page.locator("#json").click()
    assert json.loads(Path(event.value.path()).read_text())["effect"] == "strong"
    assert not errors, errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=4230)
    parser.add_argument("--chromium")
    args = parser.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.chromium)
        for size in [1350, 390, 320]:
            page = browser.new_page()
            exercise(page, f"http://127.0.0.1:{args.port}/simulator/", size)
            page.close()
            print(f"Passed at {size}px")
        browser.close()
