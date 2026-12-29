"""Exercise the portable study without a network and the hosted version if supplied."""

import argparse
import csv
import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def inspect(page, url, width):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on(
        "console", lambda msg: errors.append(msg.text) if msg.type == "error" else None
    )
    page.set_viewport_size({"width": width, "height": 860})
    page.goto(url)
    el = page.locator
    expect(el("#headline")).to_contain_text("45 / 72")
    expect(el("#number")).to_have_text("00")
    expect(el("#pair")).to_contain_text("43.56%")
    expect(el("#pair")).to_contain_text("26.40%")
    expect(el("#scatter circle")).to_have_count(37)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    el("#trace").hover()
    expect(el("#readout")).to_contain_text("µV")
    el("#trace").click()
    expect(el("#channel")).not_to_have_value("all")
    el("#overlay").check()
    el("#zoom").select_option("2")
    el("#time").press("End")
    expect(el("#time")).to_have_value("6")
    el("#zoom").select_option("8")
    expect(el("#time")).to_be_disabled()
    expect(el("#time")).to_have_value("0")
    el("#next").click()
    expect(el("#pair")).to_contain_text("50.02%")
    el("#error").click()
    expect(el("#pair tr[aria-current=true] td").last).to_have_text("No")
    el("#subject").select_option("35")
    el("#next").click()
    expect(el("#number")).to_have_text("00")
    el("input[value=baseline]").check()
    expect(el("#equation")).to_contain_text("26.40%")
    page.reload()
    expect(el("input[value=baseline]")).to_be_checked()
    el('nav a[href="#results"]').click()
    expect(el("#records tbody tr")).to_have_count(72)
    el("#filter").select_option("errors")
    expect(el("#records tbody tr")).to_have_count(27)
    el("#sort").select_option("close")
    expect(el("#records tbody tr").first).to_contain_text("50.02%")
    el("#matrix button").nth(2).click()
    expect(el("#records tbody tr")).to_have_count(15)
    el("#cutoff").press("End")
    expect(el("#summary")).to_contain_text("36 / 72")
    expect(el("#records tbody tr")).to_have_count(36)
    for control in ["csv", "report"]:
        with page.expect_download() as event:
            el("#" + control).click()
        path = Path(event.value.path())
        if control == "csv":
            with path.open() as f:
                scores = list(csv.DictReader(f))
            assert (
                len(scores) == 72 and sum(r["correct"] == "true" for r in scores) == 45
            )
        else:
            assert json.loads(path.read_text())["pairs"]["both"] == 11
    el("#reset").click()
    expect(el("#summary")).to_contain_text("45 / 72")
    el("#records tbody a").first.click()
    expect(el("#record-view")).to_be_visible()
    el('nav a[href="#method"]').click()
    expect(el("#story")).to_contain_text("43.56%")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not errors, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url")
    parser.add_argument("--file", type=Path, default=ROOT / "dist/index.html")
    args = parser.parse_args()
    with sync_playwright() as browser_api:
        browser = browser_api.chromium.launch()
        for width in (1366, 390, 320):
            page = browser.new_page()
            page.context.set_offline(True)
            inspect(page, args.file.resolve().as_uri(), width)
            page.close()
            print(f"Offline study passed at {width}px")
        if args.url:
            page = browser.new_page()
            inspect(page, args.url, 1280)
            page.locator("#simulator").click()
            expect(page.locator("#prediction")).to_have_text("Baseline")
            page.locator('nav a[href="#evaluation"]').click()
            page.locator("#effect").select_option("strong")
            expect(page.locator("#accuracy")).to_have_text("91.7%")
            print("Hosted study and simulator passed")
        browser.close()


if __name__ == "__main__":
    main()
