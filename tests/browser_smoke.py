"""Exercise the running dashboard in Chromium via Playwright."""
import argparse
import csv
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from PIL import Image
from playwright.sync_api import expect, sync_playwright

from ml.data import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8501")
    parser.add_argument("--browser", default="C:/Program Files/Google/Chrome/Application/chrome.exe")
    args = parser.parse_args()
    artifacts = ROOT / "results"
    done = []
    png = BytesIO()
    Image.new("L", (128, 64), 130).save(png, format="PNG")

    with sync_playwright() as playwright, TemporaryDirectory() as scratch:
        browser = playwright.chromium.launch(executable_path=args.browser)
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, accept_downloads=True)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))

        def download(label, filename):
            with page.expect_download() as request:
                page.get_by_role("link", name=label).click()
            destination = Path(scratch) / filename
            request.value.save_as(destination)
            return destination.read_text(encoding="utf-8")

        page.goto(args.url)
        expect(page.get_by_role("heading", name="Inspection overview")).to_be_visible()
        expect(page.get_by_role("radio", name="RTL simulation")).to_be_checked()
        page.get_by_role("button", name="Start inspection").click()
        expect(page.locator("#frame-label")).to_have_text("Sheet 006 · Scratch", timeout=15_000)
        page.get_by_role("button", name="Pause", exact=True).click()
        expect(page.locator("#line-status")).to_have_text("Line paused")
        expect(page.locator("#decision")).to_have_text("REJECT")
        page.get_by_role("button", name=re.compile(r"Tile 1, REJECT")).click()
        expect(page.locator("#tile-detail")).to_contain_text("8,105")
        page.get_by_role("button", name="Tile overlay").click()
        expect(page.locator("#tiles")).to_be_hidden()
        page.get_by_role("button", name="Tile overlay").click()
        page.get_by_role("button", name=re.compile(r"Tile 1, REJECT")).click()
        page.screenshot(path=artifacts / "dashboard.png", full_page=True)
        done.append("Start and pause actual RTL, inspect a tile, and toggle its overlay")

        page.get_by_role("link", name="Hardware", exact=True).click()
        expect(page.get_by_text("8,105", exact=True)).to_be_visible()
        page.get_by_role("button", name="Run RTL verification").click()
        expect(page.get_by_text("Verified 64 tiles in this session.", exact=True)).to_be_visible(timeout=20_000)
        assert "$timescale" in download("Download waveform (VCD)", "inspection.vcd")[:1000]
        assert "SteelVision-SoC engineering report" in download("Download engineering report", "report.md")
        done.append("Run verification and download the actual VCD and engineering report")

        page.get_by_role("link", name="Performance", exact=True).click()
        expect(page.get_by_text("INT8 defect recall", exact=True)).to_be_visible()
        page.get_by_role("link", name="Event log", exact=True).click()
        page.locator("#history-filter").select_option("REJECT")
        expect(page.locator("#all-events tbody tr")).to_have_count(1)
        rows = list(csv.DictReader(StringIO(download("Download CSV", "inspection.csv"))))
        assert len(rows) >= 16 and all(row["mode"] == "RTL" and row["cycles"] == "8105" for row in rows)
        done.append("Load performance, filter the event log, and download measured RTL records")

        page.get_by_role("link", name="Overview", exact=True).click()
        page.get_by_role("button", name="Reset", exact=True).click()
        page.get_by_role("radio", name="Software reference").check()
        page.get_by_role("button", name="Manage").click()
        page.locator("#upload").set_input_files(
            {"name": "camera-test.png", "mimeType": "image/png", "buffer": png.getvalue()})
        expect(page.get_by_role("checkbox", name="Upload · camera-test.png")).to_be_checked()
        page.get_by_role("button", name="Apply sources").click()
        page.get_by_role("button", name="Start inspection").click()
        expect(page.locator("#frame-label")).to_have_text("Upload · camera-test.png", timeout=10_000)
        expect(page.locator("#frame-id")).to_contain_text("Software")
        page.get_by_role("button", name="Pause", exact=True).click()
        expect(page.locator("#line-status")).to_have_text("Line paused")
        done.append("Reset, switch to the software reference, and inspect a PNG upload")

        if (ROOT / "models/steelblastqc/int8.json").is_file():
            page.get_by_role("button", name="Reset", exact=True).click()
            page.locator("#model").select_option("shotblast")
            page.get_by_role("radio", name="RTL simulation").check()
            page.get_by_role("button", name="Manage").click()
            page.get_by_role("checkbox", name="Upload · camera-test.png").uncheck()
            page.get_by_role("button", name="Apply sources").click()
            page.get_by_role("button", name="Start inspection").click()
            expect(page.locator("#frame-id")).to_contain_text("RTL · Shot-blast quality", timeout=15_000)
            expect(page.locator("#frame-label")).to_contain_text(".png")
            page.get_by_role("button", name="Pause", exact=True).click()
            expect(page.locator("#line-status")).to_have_text("Line paused")
            done.append("Switch to the real-image model and simulate a SteelBlastQC source")

        page.reload()
        expect(page.locator("#line-status")).to_have_text("Line paused")
        expect(page.locator("#total")).not_to_have_text("0")
        expect(page.locator("#notice")).to_be_hidden()
        assert not errors, errors

        mobile = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
        mobile.goto(args.url)
        expect(mobile.locator("#line-status")).to_have_text("Line paused")
        assert mobile.evaluate("document.documentElement.scrollWidth === innerWidth")
        mobile.get_by_role("button", name="Start inspection").click()
        expect(mobile.locator("#frame-id")).to_contain_text("RTL", timeout=15_000)
        mobile.get_by_role("button", name="Pause", exact=True).click()
        expect(mobile.locator("#line-status")).to_have_text("Line paused")
        mobile.get_by_role("button", name="Manage").click()
        expect(mobile.get_by_role("dialog")).to_be_visible()
        mobile.get_by_role("button", name="Close").click()
        mobile.screenshot(path=artifacts / "dashboard-mobile.png", full_page=True)
        done.append("Verify session persistence and mobile layout without page overflow")
        browser.close()

    summary = {"status": "PASS", "checks": done}
    (artifacts / "browser-smoke.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
