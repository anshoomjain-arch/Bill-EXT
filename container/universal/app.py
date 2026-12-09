"""
Universal pipeline Lambda (container image): any-format supplier bill PDF -> header, line items, extras, checks.

All pages rendered at up to 200 dpi -> PP-OCRv6 medium on ONNX Runtime -> OCR as lines with x/y ->
one Qwen3 32B call on Bedrock -> company config swap -> arithmetic checks. Same code that Phase 0 scored
(universal/extract.py).

Triggered by S3 when a bill is uploaded to   uploads/<job_id>.pdf
Writes the result (or the error) to          results/<job_id>.json
    {"job_id", "status": "done", "result": {header, line_items, extra, checks, pages, timings, llm}}
    {"job_id", "status": "error", "error": "..."}

Direct invocation for local testing:  {"pdf_b64": "..."}  -> result dict, no S3
"""
import base64
import json
import os
import time
from urllib.parse import unquote_plus

from universal.extract import (MAX_DPI, MODEL_ID, apply_company_config, bill_text, build_prompt, call_qwen,
                               checks, ocr_onnx, pages, parse_known)

RESULTS_PREFIX = os.environ.get("RESULTS_PREFIX", "results/")
MAX_BYTES = 10 * 1024 * 1024
MAX_PAGES = int(os.environ.get("MAX_PAGES", "4"))
KNOWN_CUSTOMERS = parse_known(os.environ.get("KNOWN_CUSTOMERS"))
QWEN_MODEL_ID = os.environ.get("QWEN_MODEL_ID", MODEL_ID)
BEDROCK_REGION = os.environ.get("BEDROCK_REGION", "ap-southeast-2")
DET_MAX_SIDE = int(os.environ.get("DET_MAX_SIDE", "1280")) or None
RESERVE_MS = 60_000   # time kept back for the Qwen call and writing the result

_s3 = _bedrock = None


def s3():
    global _s3
    if _s3 is None:
        import boto3
        _s3 = boto3.client("s3")
    return _s3


def bedrock():
    global _bedrock
    if _bedrock is None:
        import boto3
        from botocore.config import Config
        _bedrock = boto3.client("bedrock-runtime", region_name=BEDROCK_REGION,
                                config=Config(read_timeout=120, retries={"max_attempts": 3}))
    return _bedrock


def process(data, context=None):
    if not data.startswith(b"%PDF"):
        raise ValueError("Only PDF bills are accepted")
    t = time.time()
    imgs = pages(data, max_dpi=MAX_DPI)
    if len(imgs) > MAX_PAGES:
        raise ValueError(f"The PDF has {len(imgs)} pages; at most {MAX_PAGES} are read")
    timings = {"render_s": round(time.time() - t, 1), "ocr_s_per_page": []}
    ocr_pages = []
    for i, img in enumerate(imgs, 1):
        # A Lambda killed at its timeout writes no result and the page would poll forever: stop early instead.
        last = timings["ocr_s_per_page"][-1] if timings["ocr_s_per_page"] else 0
        if context and context.get_remaining_time_in_millis() < last * 1200 + RESERVE_MS:
            raise TimeoutError(f"Out of time before page {i} of {len(imgs)} "
                               f"(OCR took {timings['ocr_s_per_page']} s per page at {MAX_DPI} dpi)")
        t = time.time()
        ocr_pages.append(ocr_onnx(img, DET_MAX_SIDE))
        timings["ocr_s_per_page"].append(round(time.time() - t, 1))
    text = bill_text(ocr_pages)
    answer, usage = call_qwen(build_prompt(text), bedrock(), QWEN_MODEL_ID)
    timings["qwen_s"] = usage["seconds"]
    if "_error" in answer:
        raise ValueError(f"The model did not return usable JSON ({answer['_error']})")
    answer = apply_company_config(answer, KNOWN_CUSTOMERS, text)
    return {"header": answer.get("header", {}), "line_items": answer.get("line_items", []),
            "extra": answer.get("extra", []), "checks": checks(answer),
            "pages": [{"size": list(im.size), "lines": len(p["rows"])} for im, p in zip(imgs, ocr_pages)],
            "ocr_text": text,   # what Qwen saw: lets a person check every value
            "timings": timings, "llm": {"model": QWEN_MODEL_ID, "input_tokens": usage["in"],
                                        "output_tokens": usage["out"], "stop": usage["stop"]}}


def job_id_from_key(key):
    return key.rsplit("/", 1)[-1].rsplit(".", 1)[0]


def handle_upload(bucket, key, context=None):
    job_id = job_id_from_key(key)
    started = time.time()
    try:
        obj = s3().get_object(Bucket=bucket, Key=key)
        if obj["ContentLength"] > MAX_BYTES:
            raise ValueError("The PDF is larger than 10 MB")
        body = {"job_id": job_id, "status": "done", "result": process(obj["Body"].read(), context)}
    except Exception as e:   # the UI shows this message instead of polling forever
        print(f"job {job_id} failed: {type(e).__name__}: {e}")
        body = {"job_id": job_id, "status": "error", "error": str(e) or type(e).__name__}
    body["seconds"] = round(time.time() - started, 1)
    s3().put_object(Bucket=bucket, Key=f"{RESULTS_PREFIX}{job_id}.json",
                    Body=json.dumps(body, ensure_ascii=False).encode(), ContentType="application/json")
    print(f"job {job_id}: {body['status']} in {body['seconds']}s, "
          f"timings {body.get('result', {}).get('timings')}")
    return body


def diagnose(event):
    """Why is OCR slow here? CPU features, thread counts, per-stage OCR time (direct invoke only)."""
    import onnxruntime
    flags, model = set(), ""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("flags") and not flags:
                flags = set(line.split(":", 1)[1].split())
            elif line.startswith("model name") and not model:
                model = line.split(":", 1)[1].strip()
    except OSError:
        pass
    out = {"cpu_model": model, "os_cpu_count": os.cpu_count(),
           "usable_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
           "flags": sorted(f for f in flags if f.startswith(("avx", "fma", "sse4", "f16c", "amx"))),
           "onnxruntime": onnxruntime.__version__, "providers": onnxruntime.get_available_providers(),
           "ocr_threads_env": os.environ.get("OCR_THREADS")}
    if event.get("pdf_b64"):
        img = pages(base64.b64decode(event["pdf_b64"]), max_dpi=MAX_DPI)[0]
        for run in (1, 2):
            t = time.time()
            rows = ocr_onnx(img, DET_MAX_SIDE)["rows"]
            out[f"run{run}"] = {"seconds": round(time.time() - t, 1), "lines": len(rows), **ocr_onnx.last}
    return out


def handler(event, context=None):
    if event.get("diagnose"):
        return diagnose(event)
    if "pdf_b64" in event:
        return process(base64.b64decode(event["pdf_b64"]), context)
    return [handle_upload(r["s3"]["bucket"]["name"], unquote_plus(r["s3"]["object"]["key"]), context)
            for r in event.get("Records", [])]
