"""
Web UI end-to-end in a headless browser against scripts/mock_api.py (canned universal-pipeline result).

Browser: Microsoft Edge on Windows (always installed there), Playwright's bundled Chromium
elsewhere (run `python -m playwright install chromium` once). Override with BILL_TEST_BROWSER=
msedge | chrome | chromium.
"""
import json
import os
import sys

import pytest
from playwright.sync_api import expect

from conftest import ROOT

pw = pytest.importorskip("playwright.sync_api")
sys.path.insert(0, str(ROOT / "scripts"))
import mock_api  # noqa: E402

PORT = 8766
PDF = {"name": "bill.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-1.7 made-up bill"}


@pytest.fixture(scope="module")
def server():
    srv = mock_api.serve(PORT)
    yield f"http://127.0.0.1:{PORT}"
    srv.shutdown()


@pytest.fixture(scope="module")
def browser():
    with pw.sync_playwright() as p:
        channel = os.environ.get("BILL_TEST_BROWSER") or ("msedge" if sys.platform == "win32" else "chromium")
        b = p.chromium.launch(channel=None if channel == "chromium" else channel, headless=True)
        yield b
        b.close()


@pytest.fixture
def page(browser, server):
    ctx = browser.new_context(accept_downloads=True)
    pg = ctx.new_page()
    pg.add_init_script("window.BILL_POLL_MS = 200;")
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(server)
    yield pg
    ctx.close()
    assert not errors, errors


def rows(page, table):
    r = page.locator(f"#{table} tbody tr")
    return [r.nth(i).locator("td").all_inner_texts() for i in range(r.count())]


def upload(page, file=PDF):
    page.set_input_files("#file", files=[file])
    page.click("#submit")


def test_pdf_result_shows_header_lines_extras_checks(page):
    upload(page)
    page.wait_for_selector("#results:not([hidden])", timeout=15000)
    header = dict(rows(page, "header"))
    assert len(header) == 21 and header["Currency"] == "USD"
    assert header["Supplier"] == "Acme Property Fund" and header["Customer"] == "Our Towers (Pty) Ltd"
    assert header["Total due"] == "1,230.00"
    assert header["Due date"] == "—"
    lines = rows(page, "lines")
    assert len(lines) == 1 and lines[0][1] == "Electricity 150 kWh" and lines[0][2] == "electricity"
    assert rows(page, "taxes") == [["VAT", "15", "200.00", "30.00"]]
    assert rows(page, "extra") == [["Meter no.", "M-778", "1"]]
    checks = page.locator("#checks li.pass").all_inner_texts()
    assert len(checks) == 3 and "opening + lines = total due" in checks[0]
    assert "Pages" in page.inner_text("#stats") and "4100 / 1300" in page.inner_text("#stats")
    assert page.inner_text("#status").startswith("Done")
    page.click("#ocr summary")
    assert "TAX INVOICE" in page.inner_text("#ocr-text")


def test_non_pdf_refused_before_upload(page):
    page.set_input_files("#file", files=[{"name": "bill.png", "mimeType": "image/png", "buffer": b"\x89PNG"}])
    assert page.inner_text("#status") == "Please choose a PDF file."
    assert page.locator("#submit").is_disabled()


def test_server_error_shown(page):
    upload(page, {"name": "bill.pdf", "mimeType": "application/pdf", "buffer": b"not really a pdf"})
    page.wait_for_selector("#status.error", timeout=15000)
    assert "Only PDF bills are accepted" in page.inner_text("#status")
    assert page.locator("#results").is_hidden()


def test_downloads(page, tmp_path):
    upload(page)
    page.wait_for_selector("#results:not([hidden])", timeout=15000)
    with page.expect_download() as d:
        page.click("#download-json")
    data = json.loads(open(d.value.path(), encoding="utf-8").read())
    assert data["header"]["total_due"] == 1230.0 and len(data["line_items"]) == 1
    with page.expect_download() as d:
        page.click("#download-csv")
    csv = open(d.value.path(), encoding="utf-8-sig").read()
    assert '"Bill details","Supplier","Acme Property Fund"' in csv and '"Other values","Meter no.","M-778"' in csv


@pytest.mark.parametrize("worker,popup,notice", [
    ({"state": "running", "problems": []}, None, "All services are running."),
    ({"state": "stopped", "problems": ["The EC2 reader is stopped"]}, "The EC2 reader is stopped", None),
])
def test_service_checks_while_reading(page, monkeypatch, worker, popup, notice):
    monkeypatch.setattr(mock_api, "WORKER", worker)
    monkeypatch.setattr(mock_api, "PROCESSING_POLLS", 15)                         # ~3 s of "processing"
    page.add_init_script("window.BILL_HEALTH_FIRST_MS = 100; window.BILL_HEALTH_EVERY_MS = 300;")
    page.reload()
    upload(page)
    if popup:                                       # a failed service fails the job: no waiting in the queue
        expect(page.locator("#health")).to_be_visible()
        expect(page.locator("#health-problems")).to_have_text(popup)
        expect(page.locator("#health-note")).to_contain_text("will not be read")
        expect(page.locator("#health-start")).to_be_visible()
        expect(page.locator("#status")).to_contain_text(popup, timeout=5000)
        expect(page.locator("#status")).to_contain_text("upload it again")
        page.wait_for_timeout(700)                                                 # checks stopped: pop-up stays
        expect(page.locator("#health")).to_be_visible()
        page.click("#health-close")
        expect(page.locator("#health")).to_be_hidden()
        return
    else:
        expect(page.locator("#notice")).to_contain_text(notice)
        expect(page.locator("#health")).to_be_hidden()
    expect(page.locator("#status")).to_contain_text("Done", timeout=15000)
    expect(page.locator("#notice")).to_be_hidden()
