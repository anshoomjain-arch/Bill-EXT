"""
Send the Phase 0 bills to the deployed universal pipeline (stack bill-ocr-universal) and save each answer
where phase0.py can score it:   out/extract_lambda/paddle200-lines__<bill>__r0.json

    python experiments/phase0/lambda_test.py <api url>
    PHASE0_PROMPT=lambda python experiments/phase0/phase0.py score

The API refuses a 3rd job while 2 run, so bills go 2 at a time.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phase0 import BILLS, OUT  # noqa: E402


def run(api, pdf):
    job = requests.post(f"{api}/jobs", json={"content_type": "application/pdf"}, timeout=30)
    job.raise_for_status()
    job = job.json()
    up = job["upload"]
    r = requests.post(up["url"], data=up["fields"],
                      files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")}, timeout=300)
    r.raise_for_status()
    t = time.time()
    while time.time() - t < 1000:
        time.sleep(10)
        try:
            body = requests.get(f"{api}/jobs/{job['job_id']}", timeout=30).json()
        except requests.RequestException as e:   # flaky Wi-Fi: keep polling
            print("poll retry:", e)
            continue
        if body.get("status") != "processing":
            return body
    return {"status": "error", "error": "no result after 1000 s"}


def save(pdf, body):
    dest = OUT / "extract_lambda" / f"paddle200-lines__{pdf.stem}__r0.json"
    dest.parent.mkdir(exist_ok=True)
    res = body.get("result", {})
    ans = ({"header": res["header"], "line_items": res["line_items"], "extra": res["extra"],
            "ocr_text": res.get("ocr_text")}
           if body.get("status") == "done" else {"_error": body.get("error")})
    llm, tm = res.get("llm", {}), res.get("timings", {})
    dest.write_text(json.dumps({"answer": ans, "usage": {"in": llm.get("input_tokens"), "out": llm.get("output_tokens"),
                                "seconds": tm.get("qwen_s", 0), "stop": llm.get("stop")},
                                "timings": tm, "total_s": body.get("seconds")}, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print(f"{pdf.name[:40]:40} {body.get('status')} total {body.get('seconds')}s timings {tm} "
          f"{body.get('error', '')}", flush=True)


if __name__ == "__main__":
    api = sys.argv[1].rstrip("/")
    done = {f.stem.split("__")[1] for f in (OUT / "extract_lambda").glob("*.json")}
    pdfs = [p for p in sorted(BILLS.glob("*.pdf")) if p.stem not in done]   # rerun only missing bills
    with ThreadPoolExecutor(2) as ex:
        for pdf, body in zip(pdfs, ex.map(lambda p: run(api, p), pdfs)):
            save(pdf, body)
