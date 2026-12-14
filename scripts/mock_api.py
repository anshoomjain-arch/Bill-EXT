"""
Local stand-in for the EC2 pipeline (API + S3 + queue + EC2 worker), to try the web UI without AWS.

    python scripts/mock_api.py            # instant canned result (made-up bill)
    python scripts/mock_api.py --real     # real PaddleOCR + real Qwen3 32B on Bedrock (container/universal/app.py)
Then open http://localhost:8765
"""
import json
import sys
import threading
import uuid
from email.parser import BytesParser
from email.policy import HTTP
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PORT = 8765
REAL = "--real" in sys.argv
PROCESSING_POLLS = 1           # polls answered "processing" before the canned result appears
jobs = {}                      # job_id -> {"polls", "result"}

# made-up bill: no real supplier data in the repo
CANNED = {
    "header": {"supplier_name": "Acme Property Fund", "supplier_vat_no": "4111111111",
               "customer_name": "Our Towers (Pty) Ltd", "customer_vat_no": "4999999999",
               "document_number": "INV-0001", "account_number": "ACC001", "document_date": "2026-03-31",
               "billing_month": "2026-03", "due_date": None, "currency": "USD", "opening_balance": 1000.0, "arrears": 1000.0,
               "current_charges": 230.0, "amount_excl_vat": 200.0, "vat_total": 30.0, "total_due": 1230.0,
               "kwh_consumed": 150, "bank_name": "Example Bank", "bank_account_no": "123456789",
               "payment_reference": "ACC001"},
    "line_items": [{"date": "2026-03-31", "description": "Electricity 150 kWh", "category": "electricity",
                    "quantity": 150, "amount_excl_vat": 200.0, "vat": 30.0, "amount_incl_vat": 230.0}],
    "taxes": [{"type": "VAT", "rate": 15, "taxable_amount": 200.0, "amount": 30.0}],
    "extra": [{"label": "Meter no.", "value": "M-778", "page": 1}],
    "checks": {"opening + lines = total due": True, "arrears + current = total due": True,
               "each row: excl + VAT = incl": True},
    "pages": [{"size": [1700, 2200], "lines": 42}],
    "ocr_text": "===== PAGE 1 =====\n[y=50] (x=100-400) TAX INVOICE",
    "timings": {"render_s": 0.2, "ocr_s_per_page": [60.0], "qwen_s": 3.1},
    "llm": {"model": "qwen.qwen3-32b-v1:0", "input_tokens": 4100, "output_tokens": 1300, "stop": "end_turn"},
}


def process(job_id, data):
    try:
        if REAL:
            import importlib.util
            spec = importlib.util.spec_from_file_location("universal_app", ROOT / "container" / "universal" / "app.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            result = mod.process(data)
        else:
            if not data.startswith(b"%PDF"):          # same check as the real reader
                raise ValueError("Only PDF bills are accepted")
            result = CANNED
        jobs[job_id]["result"] = {"job_id": job_id, "status": "done", "result": result, "seconds": 1.0}
    except Exception as e:
        jobs[job_id]["result"] = {"job_id": job_id, "status": "error", "error": str(e)}


# GET /worker answer; tests set it. None: the route 404s (panel hidden, checks skipped).
WORKER = None

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(ROOT / "web"), **k)

    def log_message(self, *a):
        pass

    def send_json(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path == "/jobs":
            ct = json.loads(body or b"{}").get("content_type")
            if ct != "application/pdf":
                return self.send_json(400, {"error": "Only PDF files are accepted"})
            job_id = uuid.uuid4().hex
            jobs[job_id] = {"polls": 0, "result": None}
            return self.send_json(201, {"job_id": job_id, "upload": {
                "url": f"http://{self.headers['Host']}/mock-s3",
                "fields": {"key": f"uploads/{job_id}.pdf", "Content-Type": ct, "policy": "mock"}}})
        if self.path.startswith("/jobs/") and self.path.endswith("/fail"):
            job = jobs.get(self.path.split("/")[2])
            if not job:
                return self.send_json(404, {"error": "Unknown job"})
            reason = json.loads(body or b"{}").get("error") or "The bill reader failed"   # same text as api/app.py
            job["failed"] = {"status": "error",
                             "error": f"{reason}. The bill was not kept: upload it again once this is fixed."}
            return self.send_json(200, job["failed"])
        if self.path == "/mock-s3":
            msg = BytesParser(policy=HTTP).parsebytes(
                b"Content-Type: " + self.headers["Content-Type"].encode() + b"\r\n\r\n" + body)
            parts = {p.get_param("name", header="content-disposition"): p for p in msg.iter_parts()}
            if list(parts)[-1] != "file":
                self.send_response(400)   # S3 ignores fields after the file
                return self.end_headers()
            job_id = parts["key"].get_content().split("/")[1].split(".")[0]
            threading.Thread(target=process, args=(job_id, parts["file"].get_payload(decode=True)),
                             daemon=True).start()
            self.send_response(204)
            return self.end_headers()
        self.send_json(404, {"error": "Not found"})

    def do_GET(self):
        if self.path.startswith("/worker") and WORKER is not None:
            return self.send_json(200, WORKER)
        if self.path.startswith("/jobs/"):
            job = jobs.get(self.path.split("/")[2])
            if not job:
                return self.send_json(404, {"error": "Unknown job"})
            job["polls"] += 1
            if job.get("failed"):
                return self.send_json(200, job["failed"])
            if job["result"] is None or job["polls"] <= PROCESSING_POLLS:
                return self.send_json(200, {"status": "processing"})
            return self.send_json(200, job["result"])
        if self.path.startswith("/config.js"):
            data = b'window.BILL_API_URL = "";\n'
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            return self.wfile.write(data)
        super().do_GET()


def serve(port=PORT):
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":
    print(f"Mock API ({'real OCR + Qwen' if REAL else 'canned result'}) on http://localhost:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
