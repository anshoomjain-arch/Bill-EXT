"""
Read one bill PDF with the universal pipeline API and print the result as JSON.

    python scripts/call_api.py bill.pdf [api url] > result.json

Steps: POST /jobs (get a job id + upload form) -> upload the PDF to S3 -> poll GET /jobs/<id>.
Needs only the requests package.
"""
import json
import sys
import time

import requests

API = "https://k8tuyvbyy5.execute-api.ap-southeast-2.amazonaws.com"


def read_bill(pdf_path, api=API):
    job = requests.post(f"{api}/jobs", json={"content_type": "application/pdf"}, timeout=30)
    if not job.ok:
        sys.exit(f"POST /jobs failed ({job.status_code}): {job.text}")
    job = job.json()
    print(f"1. job {job['job_id']}", file=sys.stderr)
    up = job["upload"]
    with open(pdf_path, "rb") as f:
        r = requests.post(up["url"], data=up["fields"], files={"file": ("bill.pdf", f, "application/pdf")}, timeout=300)
    if not r.ok:
        sys.exit(f"upload failed ({r.status_code}): {r.text[:300]}")
    print("2. uploaded, reading (about 1-2 min per page)...", file=sys.stderr)
    started = time.time()
    while time.time() - started < 1000:
        time.sleep(10)
        try:
            body = requests.get(f"{api}/jobs/{job['job_id']}", timeout=30).json()
        except requests.RequestException:     # flaky network: keep polling
            continue
        if body.get("status") != "processing":
            print(f"3. {body.get('status')} after {round(time.time() - started)} s", file=sys.stderr)
            return body
    sys.exit("no result after 1000 s")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    print(json.dumps(read_bill(sys.argv[1], *(sys.argv[2:3] or [API])), indent=2, ensure_ascii=False))
