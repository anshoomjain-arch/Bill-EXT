"""
Pipeline 2 OCR Lambda (container image): PaddleOCR (same as pipeline 1) + Qwen3 32B on Bedrock.

Triggered by S3 when a bill is uploaded to   uploads/<job_id>.<ext>
Writes the result (or the error) to          results/<job_id>.json
    {"job_id", "status": "done", "result": {fields, summary, llm: {input_tokens, output_tokens, ...},
                                            ocr_seconds}}
    {"job_id", "status": "error", "error": "..."}

Direct invocation for local testing:  {"image_b64": "..."}  -> result dict, no S3
"""
import base64
import json
import os
import time
from urllib.parse import unquote_plus

from billocr.ocr import load_image, run_ocr
from pipeline2.qwen_extract import LLM_BASE_URL, _llm_request, check_llm, extract_with_qwen

RESULTS_PREFIX = os.environ.get("RESULTS_PREFIX", "results/")
MAX_BYTES = 10 * 1024 * 1024
OCR_ENGINE = os.environ.get("OCR_ENGINE", "paddle").lower()
# Allowed: "paddle" (pipelines 2,3-old) | "surya" (pipeline 4-old) |
#          "surya-rules" (pipeline 3-new: Surya 2x + rules, no LLM) |
#          "surya-hybrid" (pipeline 4-new: Surya 2x + rules + Qwen 4B hybrid)

_s3 = None


def s3():
    global _s3
    if _s3 is None:
        import boto3
        _s3 = boto3.client("s3")
    return _s3


def process(data):
    check_llm()   # pipelines 3 & 4: fail fast if the self-hosted server is offline (also /surya/* is there)
    if OCR_ENGINE == "surya":
        return _process_via_surya_server(data, "/surya/extract", None)
    if OCR_ENGINE == "surya-rules":
        return _process_via_surya_server(data, "/surya-v2/extract", "rules")
    if OCR_ENGINE == "surya-hybrid":
        return _process_via_surya_server(data, "/surya-v2/extract", "hybrid")
    started = time.time()
    img = load_image(data)
    rows = run_ocr(img)
    ocr_seconds = round(time.time() - started, 1)
    result = extract_with_qwen(rows)
    result["ocr_seconds"] = ocr_seconds
    return result


def _process_via_surya_server(data, endpoint, mode):
    """Pipelines 3-new / 4-old / 4-new: POST the image to <endpoint>, then poll /surya/jobs/<id>.
    Short per-request calls so ngrok's ~5 min read timeout doesn't drop the job."""
    start = time.time()
    poll_interval = int(os.environ.get("SURYA_POLL_SECONDS", "15"))
    deadline = int(os.environ.get("SURYA_DEADLINE_SECONDS", "840"))   # under Lambda's 900 s cap
    body = {"image_b64": base64.b64encode(data).decode()}
    if mode:
        body["mode"] = mode
    resp = _llm_request(endpoint, body, timeout=60)
    job_id = resp.get("job_id")
    if not job_id:
        raise RuntimeError(f"Surya server returned an unexpected shape: {str(resp)[:200]}")
    while True:
        time.sleep(poll_interval)
        if time.time() - start > deadline:
            raise RuntimeError(f"Surya job {job_id} did not finish within {deadline}s")
        status = _llm_request(f"/surya/jobs/{job_id}", timeout=30)
        if status.get("status") == "done":
            result = status["result"]
            if "fields" not in result:
                raise RuntimeError(f"Surya server result was missing fields: {str(result)[:200]}")
            return result
        if status.get("status") == "error":
            raise RuntimeError(f"Surya pipeline failed: {status.get('error')}")
        if status.get("status") != "processing":
            raise RuntimeError(f"Surya server returned unexpected status: {status!r}")


def job_id_from_key(key):
    return key.rsplit("/", 1)[-1].rsplit(".", 1)[0]


def handle_upload(bucket, key):
    job_id = job_id_from_key(key)
    started = time.time()
    try:
        obj = s3().get_object(Bucket=bucket, Key=key)
        if obj["ContentLength"] > MAX_BYTES:
            raise ValueError("Image is larger than 10 MB")
        body = {"job_id": job_id, "status": "done", "result": process(obj["Body"].read())}
    except Exception as e:   # the UI shows this message instead of polling forever
        print(f"job {job_id} failed: {type(e).__name__}: {e}")
        body = {"job_id": job_id, "status": "error", "error": str(e) or type(e).__name__}
    body["seconds"] = round(time.time() - started, 1)
    s3().put_object(Bucket=bucket, Key=f"{RESULTS_PREFIX}{job_id}.json",
                    Body=json.dumps(body).encode(), ContentType="application/json")
    llm = body.get("result", {}).get("llm", {})
    print(f"job {job_id}: {body['status']} in {body['seconds']}s, "
          f"tokens in/out {llm.get('input_tokens')}/{llm.get('output_tokens')}")
    return body


def handler(event, context=None):
    if "image_b64" in event:
        return process(base64.b64decode(event["image_b64"]))
    return [handle_upload(r["s3"]["bucket"]["name"], unquote_plus(r["s3"]["object"]["key"]))
            for r in event.get("Records", [])]
