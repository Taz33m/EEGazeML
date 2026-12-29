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
    compare_models(page)
    compare_cohorts(page)
    assert not errors, errors


def compare_models(page):
    el = page.locator
    page.evaluate("location.hash = '#models/00/arithmetic/mdm'")
    expect(el("#models-table tr")).to_have_count(6)
    expect(el("#changes tbody a")).to_have_count(72)
    expect(el('#changes [data-outcome="fixed"]')).to_have_count(18)
    expect(el('#changes [data-outcome="lost"]')).to_have_count(9)
    expect(el("#why-case")).to_contain_text("4.8019")
    expect(el("#case-diff")).to_contain_text("corrects")
    expect(el("#pair-stats tr").first).to_contain_text("0.942")
    expect(el("#pair-stats tr").nth(1)).to_contain_text("0.750")
    el("#inspect-pair").click()
    expect(el("#map-title")).to_be_focused()
    canvas = el("#map-arithmetic")
    size = canvas.bounding_box()["width"]
    canvas.click(position={"x": size * 20.5 / 21, "y": size * 19.5 / 21})
    expect(el("#pair-label")).to_have_text("O1 × O2")
    el("#map-col").select_option(label="O1")
    expect(el("#pair-stats tr").first.locator("td").last).to_have_text("1.000")
    page.reload()
    expect(el("#pair-label")).to_have_text("O1 × O1")
    el("#jump-loss").click()
    selected = el("#changes a[aria-current]")
    expect(selected).to_have_attribute("data-outcome", "lost")
    selection = el("#case-name").text_content()
    el("#see-record").click()
    expect(el("#record-view")).to_be_visible()
    expect(el("#number")).to_have_text(selection.split()[1])
    el("#compare-record").click()
    expect(el("#case-name")).to_have_text(selection)
    el("#jump-fix").click()
    expect(selected).to_have_attribute("data-outcome", "fixed")
    el("#models-table").get_by_text("Electrode power", exact=True).click()
    expect(el("#why-case button")).to_have_count(95)
    first = el("#why-case button").first
    first.click()
    expect(el("#term-detail")).to_have_text(first.get_attribute("aria-label"))
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    el("#models-table").get_by_text("Three votes", exact=True).click()
    expect(el("#why-case li")).to_have_count(3)
    el("#follow-up summary").click()
    el("#variants-table").get_by_text("Unit trace", exact=True).click()
    expect(el("#why-heading")).to_have_text("Unit trace")
    page.reload()
    expect(el("#variants-table tr[data-current]")).to_contain_text("57/72")
    el("#controls summary").click()
    expect(el("#timing tr")).to_have_count(4)
    expect(el("#timing tr").last).to_contain_text("34/36")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    with page.expect_download() as event:
        el("#download-methods").click()
    with Path(event.value.path()).open() as f:
        decisions = list(csv.DictReader(f))
    assert len(decisions) == 720
    models = json.loads((ROOT / "study/comparison.json").read_text())["models"]
    for model in models.values():
        rows = [r for r in decisions if r["method"] == model["name"]]
        assert len(rows) == 72
        assert sum(r["correct"] == "true" for r in rows) == model["correct"]
        assert [float(r["margin"]) for r in rows] == model["margins"]


def compare_cohorts(page):
    el = page.locator
    el('#models-view a[href="#replication"]').first.click()
    expect(el("#cohorts tr")).to_have_count(3)
    expect(el("#cohorts tr").nth(1)).to_contain_text("957/1740")
    expect(el("#calibration tr").last).to_contain_text("665/1160")
    expect(el("#calibration tr").last).to_contain_text("3/29")
    expect(el("#repeat-table tbody tr")).to_have_count(29)
    expect(el("#repeat-diff")).to_contain_text("12 scores")
    el("#repeat-class").select_option("1")
    el("#repeat-sort").select_option("id")
    expect(el("#repeat-diff")).to_contain_text("30 trials each")
    expect(el("#repeat-table tbody tr").first.locator("td").nth(3)).to_have_text("23")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    with page.expect_download() as event:
        el("#download-counts").click()
    with Path(event.value.path()).open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 58
    assert sum(int(r["unit_trace_correct"]) for r in rows) == 938
    assert sum(int(r["later_aligned_correct"]) for r in rows) == 665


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
            page.locator("#film").click()
            expect(page.locator("#play")).to_be_visible()
            expect(page.locator("#chapters button")).to_have_count(7)
            expect(page.locator("video")).to_have_attribute("preload", "none")
            expect(page.locator("track")).to_have_attribute("kind", "captions")
            for width in (1280, 390, 320):
                page.set_viewport_size({"width": width, "height": 860})
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            page.set_viewport_size({"width": 1280, "height": 860})
            page.locator('.links a[href*="Fp1/Fp2"]').click()
            expect(page.locator("#map-title")).to_be_visible()
            page.locator("#simulator").click()
            expect(page.locator("#prediction")).to_have_text("Baseline")
            page.locator('nav a[href="#evaluation"]').click()
            page.locator("#effect").select_option("strong")
            expect(page.locator("#accuracy")).to_have_text("91.7%")
            print("Hosted study and simulator passed")
        browser.close()


if __name__ == "__main__":
    main()
