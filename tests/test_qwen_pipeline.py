"""Pipeline 2 (Qwen on Bedrock) with a fake Bedrock client - no AWS calls."""
import importlib.util
import io
import json

import pytest

from billocr.ocr import read_csv
from conftest import ROOT, SAMPLES
from pipeline2 import qwen_extract as q

# both Lambda handlers are called app.py - load this one under its own name
_spec = importlib.util.spec_from_file_location("qwen_app", ROOT / "container" / "qwen" / "app.py")
qapp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qapp)


def expected_display(expected):
    out = {}
    for s, f, v in expected["fields"]:
        if hasattr(v, "day"):
            v = f"{v.day}-{v:%b-%Y}"
        elif isinstance(v, float) and v.is_integer():
            v = int(v)
        out[f] = v
    return out


class FakeBedrock:
    """Answers in turn from `answers` (one string = the same answer every call)."""
    def __init__(self, answers):
        self.answers = [answers] if isinstance(answers, str) else list(answers)
        self.calls = []
        import threading
        self.lock = threading.Lock()

    def converse(self, **kw):
        with self.lock:
            text = self.answers[len(self.calls) % len(self.answers)]
            self.calls.append(kw)
        return {"output": {"message": {"content": [{"text": text}]}},
                "usage": {"inputTokens": 6123, "outputTokens": 1456, "totalTokens": 7579},
                "metrics": {"latencyMs": 41234}, "stopReason": "end_turn"}


@pytest.fixture(scope="module")
def rows():
    return read_csv(SAMPLES / "ocr_result.csv")


@pytest.fixture
def messy_answer(expected):
    """What a model might plausibly return: right values, other formats, thinking + code fence."""
    ans = {}
    for f, v in expected_display(expected).items():
        if f == "Bill Date":
            v = "01-Sep-2025"
        elif f == "Total Payable Amount":
            v = "16,599"
        elif f == "Energy Charges - Gross":
            v = "5540.35"
        elif f == "Account Number":
            v = 1257530000
        ans[f] = v
    return "<think>\n</think>\n```json\n" + json.dumps(ans) + "\n```"


def test_prompt_lists_all_fields_and_ocr_lines(rows):
    p = q.build_prompt(rows)
    assert len(q.FIELDS) == 69
    for _, f in q.FIELDS:
        assert f'"{f}"' in p
    assert "A blank cell is not zero" in p
    # layout text: a charges row with a blank Subsidy cell keeps the gap between Gross and Net
    green = next(l for l in q.ocr_layout(rows).splitlines() if "Green Energy Charges" in l)
    minim = next(l for l in q.ocr_layout(rows).splitlines() if "Minim Charges" in l)
    gross_end = minim.index("0.00") + 4
    assert green[gross_end - 4:gross_end] == "0.00"                     # Gross column lines up
    assert green[gross_end:minim.rindex("0.00")].strip() == ""          # Subsidy cell is blank
    assert p.startswith("/no_think")


def test_answer_parsed_normalised_and_matches_sample(rows, messy_answer, expected):
    fake = FakeBedrock(messy_answer)
    out = q.extract_with_qwen(rows, client=fake)
    got = {f["field"]: f["value"] for f in out["fields"]}
    assert got == expected_display(expected)
    assert [f["field"] for f in out["fields"]] == [f for _, f, _ in expected["fields"]]
    call = fake.calls[0]
    assert call["modelId"] == q.MODEL_ID and call["inferenceConfig"]["temperature"] == 0


def test_token_usage_reported(rows, messy_answer):
    out = q.extract_with_qwen(rows, client=FakeBedrock(messy_answer), votes=1)
    llm = out["llm"]
    assert (llm["input_tokens"], llm["output_tokens"], llm["total_tokens"]) == (6123, 1456, 7579)
    assert llm["latency_ms"] == 41234 and llm["model_id"] == q.MODEL_ID and llm["calls"] == 1


def test_votes_sum_tokens_and_take_majority(rows):
    a = json.dumps({"Bill Date": "1-Sep-2025", "Demand Charges - Subsidy": 0})
    b = json.dumps({"Bill Date": "1-Sep-2025", "Demand Charges - Subsidy": None})   # the odd one out
    fake = FakeBedrock([a, b, a])
    out = q.extract_with_qwen(rows, client=fake, votes=3)
    got = {f["field"]: f["value"] for f in out["fields"]}
    assert got["Demand Charges - Subsidy"] == 0 and got["Bill Date"] == "1-Sep-2025"
    assert len(fake.calls) == 3
    llm = out["llm"]
    assert (llm["calls"], llm["usable_answers"]) == (3, 3)
    assert (llm["input_tokens"], llm["output_tokens"]) == (3 * 6123, 3 * 1456)
    assert llm["latency_ms"] == 41234                       # parallel calls: the slowest one


def test_unusable_reply_is_outvoted(rows):
    good = json.dumps({"Bill Date": "1-Sep-2025"})
    out = q.extract_with_qwen(rows, client=FakeBedrock([good, "Sorry.", good]), votes=3)
    assert out["llm"]["usable_answers"] == 2
    assert {f["field"]: f["value"] for f in out["fields"]}["Bill Date"] == "1-Sep-2025"


@pytest.mark.parametrize("field,raw,want", [
    ("Consumer Name", "Mrs.RANJANA GUPTA", "Mrs. RANJANA GUPTA"),
    ("Husband/Father Name", "W/O.SUNIL KUMAR GUPTA", "W/O. SUNIL KUMAR GUPTA"),
    ("Sanctioned Load", "7kW", "7 KW"),
    ("Connection Type / Tariff", "LMV1 KE Residential / Domestic...", "LMV1 KE Residential / Domestic"),
    ("Billing Period Start", "01-AUG-2025 00:00", "1-Aug-2025"),
    ("Bill Date", "2025-09-01", "1-Sep-2025"),
    ("Total Payable Amount", "₹ 16,599.00", 16599),
    ("Green Energy Charges - Subsidy", None, None),
    ("Consumer Address", "KALYANPUR", "KALYANPUR"),        # content is never corrected
])
def test_normalise_formats_only(field, raw, want):
    assert q.normalise(field, raw) == want


def test_missing_keys_become_null(rows):
    out = q.extract_with_qwen(rows, client=FakeBedrock('{"Bill Date": "1-Sep-2025"}'))
    assert out["summary"]["values_filled"] == 1


def test_non_json_answer_raises(rows):
    with pytest.raises(ValueError):
        q.extract_with_qwen(rows, client=FakeBedrock("Sorry, I cannot help with that."))


# ---- Lambda handler (fake S3, stubbed OCR + Qwen) -------------------------------------
class FakeS3:
    def __init__(self, objects):
        self.objects = dict(objects)

    def get_object(self, Bucket, Key):
        data = self.objects[Bucket, Key]
        return {"Body": io.BytesIO(data), "ContentLength": len(data)}

    def put_object(self, Bucket, Key, Body, ContentType):
        self.objects[Bucket, Key] = Body


def test_handler_writes_result_with_tokens(monkeypatch):
    s3 = FakeS3({("b", "uploads/j1.png"): b"img", ("b", "uploads/j2.png"): b"bad"})
    monkeypatch.setattr(qapp, "_s3", s3)

    def fake_process(data):
        if data == b"bad":
            raise ValueError("The model did not return a JSON object")
        return {"fields": [], "summary": {"values_filled": 0}, "llm": {"input_tokens": 1, "output_tokens": 2},
                "ocr_seconds": 3.0}
    monkeypatch.setattr(qapp, "process", fake_process)
    ev = lambda k: {"Records": [{"s3": {"bucket": {"name": "b"}, "object": {"key": k}}}]}
    qapp.handler(ev("uploads/j1.png"))
    qapp.handler(ev("uploads/j2.png"))
    ok = json.loads(s3.objects["b", "results/j1.json"])
    bad = json.loads(s3.objects["b", "results/j2.json"])
    assert ok["status"] == "done" and ok["result"]["llm"]["output_tokens"] == 2
    assert bad["status"] == "error" and "JSON" in bad["error"]


# ---------------------------------------------------------------- pipeline 3: self-hosted LLM
class FakeServer:
    """Stands in for urllib.request.urlopen talking to the PC server behind ngrok (async job pattern).
    POST /qwen/chat -> 202 {job_id}; GET /qwen/jobs/<id> -> done with the OpenAI-shape result."""
    def __init__(self, answer=None, error=None):
        self.answer, self.error, self.requests = answer, error, []

    def __call__(self, req, timeout=None):
        self.requests.append(req)
        if self.error:
            raise self.error
        url = req.full_url
        if url.endswith("/v1/models"):
            return io.BytesIO(json.dumps({"data": [{"id": "qwen3-vl"}]}).encode())
        if url.endswith("/qwen/chat"):
            return io.BytesIO(b'{"job_id": "job1", "status": "processing"}')
        # /qwen/jobs/<id>
        return io.BytesIO(json.dumps({"status": "done", "result": {
            "choices": [{"message": {"content": self.answer}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5100, "completion_tokens": 1300, "total_tokens": 6400}}}).encode())


@pytest.fixture
def self_hosted(monkeypatch):
    monkeypatch.setattr(q, "LLM_BASE_URL", "https://llm.example.ngrok-free.dev")
    monkeypatch.setattr(q, "LLM_API_KEY", "sk-test")
    monkeypatch.setattr(q, "MODEL_ID", "qwen3-vl")
    monkeypatch.setattr("time.sleep", lambda *_: None)   # don't sleep 15 s between polls in tests
    def use(server):
        monkeypatch.setattr("urllib.request.urlopen", server)
        return server
    return use


def test_self_hosted_llm_gets_same_prompt_and_bearer_key(rows, messy_answer, expected, self_hosted):
    server = self_hosted(FakeServer(messy_answer))
    out = q.extract_with_qwen(rows, votes=1)
    assert {f["field"]: f["value"] for f in out["fields"]} == expected_display(expected)
    urls = [r.full_url for r in server.requests]
    assert "https://llm.example.ngrok-free.dev/qwen/chat" in urls          # async POST
    assert "https://llm.example.ngrok-free.dev/qwen/jobs/job1" in urls     # poll
    chat_req = next(r for r in server.requests if r.full_url.endswith("/qwen/chat"))
    assert chat_req.get_header("Authorization") == "Bearer sk-test"
    sent = json.loads(chat_req.data)
    assert sent["model"] == "qwen3-vl" and sent["temperature"] == 0
    assert sent["messages"][1]["content"] == q.build_prompt(rows)
    llm = out["llm"]
    assert (llm["model_id"], llm["input_tokens"], llm["output_tokens"], llm["calls"]) == ("qwen3-vl", 5100, 1300, 1)


def test_offline_ngrok_tunnel_gives_clear_error(self_hosted):
    import urllib.error
    page = io.BytesIO(b"<html>... ERR_NGROK_3200 ...</html>")
    self_hosted(FakeServer(error=urllib.error.HTTPError("u", 404, "Not Found", {}, page)))
    with pytest.raises(RuntimeError, match="offline"):
        q.check_llm()


def test_rejected_key_gives_clear_error(self_hosted):
    import urllib.error
    self_hosted(FakeServer(error=urllib.error.HTTPError("u", 401, "Unauthorized", {}, io.BytesIO(b""))))
    with pytest.raises(RuntimeError, match="refused the API key"):
        q.check_llm()


def test_check_llm_does_nothing_for_bedrock(monkeypatch):
    monkeypatch.setattr(q, "LLM_BASE_URL", "")
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: pytest.fail("no HTTP call expected"))
    q.check_llm()


# ---------------------------------------------------------------- pipeline 4: OCR_ENGINE=surya forwards to the PC
def test_ocr_engine_surya_posts_and_polls(monkeypatch, self_hosted):
    """OCR_ENGINE=surya: Lambda POSTs to /surya/extract, polls /surya/jobs/<id>, returns result."""
    import base64
    monkeypatch.setattr(qapp, "OCR_ENGINE", "surya")
    monkeypatch.setattr("time.sleep", lambda *_: None)                      # no polling delay in tests
    monkeypatch.setattr("billocr.ocr.run_ocr", lambda *a, **k: pytest.fail("PaddleOCR must not run in pipeline 4"))

    class SuryaFake:
        """POST /surya/extract -> job_id; first GET -> processing; second GET -> done."""
        def __init__(self):
            self.requests, self.get_count = [], 0

        def __call__(self, req, timeout=None):
            self.requests.append(req)
            url = req.full_url
            if url.endswith("/v1/models"):
                return io.BytesIO(b'{"data":[{"id":"qwen3-vl"}]}')
            if url.endswith("/surya/extract"):
                return io.BytesIO(b'{"job_id": "abc123", "status": "processing"}')
            assert url.endswith("/surya/jobs/abc123")
            self.get_count += 1
            if self.get_count == 1:
                return io.BytesIO(b'{"status": "processing"}')
            return io.BytesIO(json.dumps({"status": "done", "result": {
                "fields": [{"section": "A", "field": "x", "value": "hi"}],
                "summary": {"values_filled": 1}, "ocr_seconds": 90.0,
                "llm": {"model_id": "qwen3:4b", "input_tokens": 6491, "output_tokens": 1010, "seconds": 296.3}}}).encode())

    fake = self_hosted(SuryaFake())
    result = qapp.process(b"IMAGEBYTES")
    assert result["summary"]["values_filled"] == 1 and result["ocr_seconds"] == 90.0

    urls = [r.full_url for r in fake.requests]
    assert urls.count("https://llm.example.ngrok-free.dev/v1/models") == 1
    assert urls.count("https://llm.example.ngrok-free.dev/surya/extract") == 1
    assert urls.count("https://llm.example.ngrok-free.dev/surya/jobs/abc123") == 2        # one processing, one done
    extract_req = next(r for r in fake.requests if r.full_url.endswith("/surya/extract"))
    sent = json.loads(extract_req.data)
    assert base64.b64decode(sent["image_b64"]) == b"IMAGEBYTES"
    assert extract_req.get_header("Authorization") == "Bearer sk-test"


def test_ocr_engine_surya_surfaces_server_error(monkeypatch, self_hosted):
    """A failed job (status=error) is surfaced as a RuntimeError the UI can show."""
    monkeypatch.setattr(qapp, "OCR_ENGINE", "surya")
    monkeypatch.setattr("time.sleep", lambda *_: None)

    class SuryaFake:
        def __call__(self, req, timeout=None):
            if req.full_url.endswith("/v1/models"):
                return io.BytesIO(b'{"data":[]}')
            if req.full_url.endswith("/surya/extract"):
                return io.BytesIO(b'{"job_id": "abc", "status": "processing"}')
            return io.BytesIO(b'{"status": "error", "error": "GPU out of memory"}')

    self_hosted(SuryaFake())
    with pytest.raises(RuntimeError, match="GPU out of memory"):
        qapp.process(b"IMG")


def test_ocr_engine_default_is_paddle():
    """Default (no OCR_ENGINE set) keeps pipelines 2 and 3 on PaddleOCR."""
    assert qapp.OCR_ENGINE == "paddle"
