"""Universal pipeline (any-format bill PDF): handler, company config, checks. Fake S3/Bedrock, stubbed OCR."""
import importlib.util
import io
import json

import pytest

from conftest import ROOT
from universal import extract as ux

# every Lambda handler is called app.py - load this one under its own name
_spec = importlib.util.spec_from_file_location("universal_app", ROOT / "container" / "universal" / "app.py")
uapp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(uapp)

# made-up bill: no real supplier data in the repo
ANSWER = {
    "header": {"supplier_name": "Our Towers (Pty) Ltd", "supplier_vat_no": "4999999999",
               "customer_name": "Acme Property Fund", "customer_vat_no": "4111111111",
               "opening_balance": "1 000.00", "arrears": 1000, "current_charges": 230,
               "total_due": "1,230.00"},
    "line_items": [{"description": "Electricity", "category": "electricity",
                    "amount_excl_vat": 200, "vat": 30, "amount_incl_vat": 230}],
    "taxes": [{"type": "VAT", "rate": 15, "taxable_amount": 200, "amount": 30}],
    "extra": [{"label": "Meter", "value": "M1", "page": 1}],
}


class FakeBedrock:
    def __init__(self, text):
        self.text, self.calls = text, []

    def converse(self, **kw):
        self.calls.append(kw)
        return {"output": {"message": {"content": [{"text": self.text}]}},
                "usage": {"inputTokens": 4000, "outputTokens": 1300}, "stopReason": "end_turn"}


class FakeS3:
    def __init__(self, objects):
        self.objects = dict(objects)

    def get_object(self, Bucket, Key):
        data = self.objects[Bucket, Key]
        return {"Body": io.BytesIO(data), "ContentLength": len(data)}

    def put_object(self, Bucket, Key, Body, ContentType):
        self.objects[Bucket, Key] = Body


class FakeImg:
    size = (1700, 2200)


class Ctx:
    def __init__(self, ms):
        self.ms = ms

    def get_remaining_time_in_millis(self):
        return self.ms


@pytest.fixture
def stubbed(monkeypatch):
    bed = FakeBedrock("<think></think>```json\n" + json.dumps(ANSWER) + "\n```")
    monkeypatch.setattr(uapp, "pages", lambda data, max_dpi: [FakeImg(), FakeImg()])
    monkeypatch.setattr(uapp, "ocr_paddle", lambda img, det_max_side: {
        "rows": [{"text": "TOTAL DUE 1 230.00", "score": 0.99, "x1": 100, "y1": 50, "x2": 400, "y2": 70}],
        "width": 1700})
    monkeypatch.setattr(uapp, "_bedrock", bed)
    monkeypatch.setattr(uapp, "KNOWN_CUSTOMERS", ux.parse_known("Our Towers|4999999999"))
    return bed


def test_pdf_read_all_pages_swapped_and_checked(stubbed):
    r = uapp.process(b"%PDF-1.7 fake")
    prompt = stubbed.calls[0]["messages"][0]["content"][0]["text"]
    assert "===== PAGE 2 =====" in prompt and "TOTAL DUE 1 230.00" in prompt and "13. Never calculate" in prompt
    assert stubbed.calls[0]["inferenceConfig"]["temperature"] == 0
    assert r["taxes"] == [{"type": "VAT", "rate": 15, "taxable_amount": 200, "amount": 30}]
    h = r["header"]
    assert h["supplier_name"] == "Acme Property Fund" and h["customer_name"] == "Our Towers (Pty) Ltd"
    assert h["supplier_vat_no"] == "4111111111" and h["customer_vat_no"] == "4999999999"
    assert r["checks"] == {"opening + lines = total due": True, "arrears + current = total due": True,
                           "each row: excl + VAT = incl": True}
    assert len(r["timings"]["ocr_s_per_page"]) == 2 and r["llm"]["output_tokens"] == 1300
    assert r["extra"][0]["label"] == "Meter" and len(r["pages"]) == 2 and "TOTAL DUE" in r["ocr_text"]


def test_non_pdf_rejected(stubbed):
    with pytest.raises(ValueError, match="Only PDF"):
        uapp.process(b"\x89PNG....")


def test_out_of_time_stops_before_next_page(stubbed):
    with pytest.raises(TimeoutError, match="page 1 of 2"):
        uapp.process(b"%PDF-1.7", Ctx(30_000))


def test_unusable_model_reply_is_an_error(stubbed):
    stubbed.text = "sorry, no"
    with pytest.raises(ValueError, match="usable JSON"):
        uapp.process(b"%PDF-1.7")


def test_handler_writes_result_and_error(stubbed, monkeypatch):
    s3 = FakeS3({("b", "uploads/j1.pdf"): b"%PDF-1.7", ("b", "uploads/j2.pdf"): b"not a pdf"})
    monkeypatch.setattr(uapp, "_s3", s3)
    ev = lambda k: {"Records": [{"s3": {"bucket": {"name": "b"}, "object": {"key": k}}}]}
    uapp.handler(ev("uploads/j1.pdf"), Ctx(900_000))
    uapp.handler(ev("uploads/j2.pdf"), Ctx(900_000))
    ok = json.loads(s3.objects["b", "results/j1.json"])
    bad = json.loads(s3.objects["b", "results/j2.json"])
    assert ok["status"] == "done" and ok["result"]["header"]["total_due"] == "1,230.00"
    assert bad["status"] == "error" and "Only PDF" in bad["error"]


def test_company_config_leaves_correct_answer_alone():
    a = {"header": {"supplier_name": "Acme", "customer_name": "Our Towers Ltd", "supplier_vat_no": "4111111111"}}
    ux.apply_company_config(a, ux.parse_known("Our Towers|4999999999"))
    assert a["header"]["supplier_name"] == "Acme" and a["header"]["customer_name"] == "Our Towers Ltd"
    assert ux.parse_known("") == []


def test_checks_flag_wrong_total():
    c = ux.checks({"header": {"opening_balance": 0, "total_due": 999},
                   "line_items": [{"amount_incl_vat": "500.00-"}, {"amount_incl_vat": 1000}]})
    assert c == {"opening + lines = total due": False}


def test_company_config_fills_our_name_when_text_names_us():
    a = {"header": {"supplier_name": "Acme", "customer_name": "Acme Fund (bank account holder)"}}
    ux.apply_company_config(a, ux.parse_known("Our Towers|4999999999"), "TENANT OUR TOWERS (PTY) LTD ...")
    assert a["header"]["customer_name"] == "Our Towers"
    b = {"header": {"supplier_name": "Acme", "customer_name": "Someone"}}
    ux.apply_company_config(b, ux.parse_known("Our Towers|4999999999"), "no mention of us")
    assert b["header"]["customer_name"] == "Someone"
