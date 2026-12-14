"""
API Lambda (zip, behind API Gateway HTTP API) of the EC2 pipeline (template-ec2.yaml).

POST /jobs              {"content_type": "application/pdf"}
    -> 201 {"job_id": ..., "upload": {"url": ..., "fields": {...}}}
       The browser uploads the bill straight to S3 with that presigned POST form
       (max 10 MB, enforced by S3). S3 queues it (SQS) for the EC2 worker.
GET  /jobs/{job_id}
    -> 200 {"job_id": ..., "status": "processing"}         until the EC2 worker finishes
    -> 200 contents of results/<job_id>.json                status "done" or "error"
POST /jobs/{job_id}/fail  {"error": "..."}
    -> 200 error result. The page's service checks found the reader down: the bill is dropped, not kept waiting.
GET  /worker[?job=<job_id>]  -> 200 {"state": ...}; with job also {"services": {...}, "problems": [...]}
POST /worker/start|stop      -> 200 {"state": ...}
"""
import json
import os
import re
import uuid
from datetime import datetime, timedelta, timezone

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

BUCKET = os.environ.get("BUCKET", "")
MAX_BYTES = 10 * 1024 * 1024
UPLOAD_TTL = 600   # seconds the upload form stays valid
TYPES = {"application/pdf": "pdf"}
JOB_ID = re.compile(r"[0-9a-f]{32}")
# The EC2 worker reads one bill at a time (up to 15 min each): new jobs are refused while this many are unread.
MAX_ACTIVE_JOBS = int(os.environ.get("MAX_ACTIVE_JOBS", "2"))
ACTIVE_WINDOW = timedelta(minutes=16)
WORKER_INSTANCE_ID = os.environ.get("WORKER_INSTANCE_ID")   # the EC2 reader the page turns on/off
QUEUE_URL = os.environ.get("QUEUE_URL")                     # the queue the worker reads
# health checks must fit the 20 s API timeout even when one service hangs
FAST = Config(connect_timeout=2, read_timeout=4, retries={"max_attempts": 1})
WORKER_GRACE = timedelta(seconds=90)    # boot + worker container start before a quiet queue is a problem
QWEN_CACHE = timedelta(minutes=5)       # one 1-token Qwen call per 5 min, not one per page check
BEAT_STALE = timedelta(seconds=90)      # worker writes health/worker.json every 30 s
STUCK_AFTER = timedelta(seconds=960)    # one bill's budget is 900 s; longer means the worker hangs
_qwen = {"at": None, "ok": None}

_s3 = None


def s3():
    global _s3
    if _s3 is None:
        # Regional endpoint: the global one 307-redirects for new non-us-east-1 buckets, and that
        # redirect has no CORS headers, so browser uploads fail with "Failed to fetch".
        region = os.environ.get("AWS_REGION")   # always set on Lambda
        _s3 = boto3.client("s3", endpoint_url=f"https://s3.{region}.amazonaws.com" if region else None,
                           config=Config(s3={"addressing_style": "virtual"}))
    return _s3


def response(status, body):
    return {"statusCode": status, "headers": {"Content-Type": "application/json"}, "body": json.dumps(body)}


def result_exists(job_id):
    try:
        s3().head_object(Bucket=BUCKET, Key=f"results/{job_id}.json")
        return True
    except ClientError as e:
        if e.response["Error"]["Code"] in ("NoSuchKey", "404", "NotFound"):
            return False
        raise


def active_jobs():
    """Uploads from the last 16 minutes that have no result yet (= OCR still running)."""
    since = datetime.now(timezone.utc) - ACTIVE_WINDOW
    recent = s3().list_objects_v2(Bucket=BUCKET, Prefix="uploads/").get("Contents", [])
    ids = [o["Key"].rsplit("/", 1)[-1].rsplit(".", 1)[0] for o in recent if o["LastModified"] >= since]
    return sum(1 for j in ids if not result_exists(j))


def qwen_ok():
    now = datetime.now(timezone.utc)
    if _qwen["at"] is None or now - _qwen["at"] > QWEN_CACHE:
        try:
            boto3.client("bedrock-runtime", region_name=os.environ.get("BEDROCK_REGION"), config=FAST).converse(
                modelId=os.environ.get("QWEN_MODEL_ID", ""), messages=[{"role": "user", "content": [{"text": "ok"}]}],
                inferenceConfig={"maxTokens": 1})
            _qwen["ok"] = True
        except Exception:
            _qwen["ok"] = False
        _qwen["at"] = now
    return _qwen["ok"]


def heartbeat():
    """The EC2 worker's health/worker.json: {"at", "job", "since"}, or None if missing/unreadable."""
    try:
        hb = json.loads(s3().get_object(Bucket=BUCKET, Key="health/worker.json")["Body"].read())
        return {**hb, "at": datetime.fromisoformat(hb["at"]),
                "since": hb.get("since") and datetime.fromisoformat(hb["since"])}
    except Exception:
        return None


def health(job_id, inst):
    """Per-service status of one waiting bill: "ok", "starting", or the problem in plain words."""
    state = inst["State"]["Name"]
    booting = state == "pending" or (state == "running" and
                                     datetime.now(timezone.utc) - inst["LaunchTime"] < WORKER_GRACE)
    s = {"api": "ok",
         "ec2": "ok" if state == "running" else "starting" if state == "pending" else f"The EC2 reader is {state}"}
    try:
        found = s3().list_objects_v2(Bucket=BUCKET, Prefix=f"uploads/{job_id}.").get("Contents")
        s["storage"] = "ok" if found else "The bill was not found in storage (S3)"
    except Exception:
        s["storage"] = "Storage (S3) did not answer"
    now = datetime.now(timezone.utc)
    hb = heartbeat()
    alive = hb is not None and now - hb["at"] < BEAT_STALE
    current = hb["job"] if alive else None       # the bill the worker says it is reading
    try:
        a = boto3.client("sqs", config=FAST).get_queue_attributes(
            QueueUrl=QUEUE_URL, AttributeNames=["ApproximateNumberOfMessages",
                                                "ApproximateNumberOfMessagesNotVisible"])["Attributes"]
        waiting, reading = int(a["ApproximateNumberOfMessages"]), int(a["ApproximateNumberOfMessagesNotVisible"])
        if result_exists(job_id):
            s["queue"] = s["worker"] = "ok"
        elif current == job_id:     # the heartbeat names this bill: exact, while the SQS counters lag up to ~1 min
            s["queue"] = "ok"
            s["worker"] = ("The worker is stuck on this bill. Please upload it again"
                           if hb["since"] and now - hb["since"] > STUCK_AFTER else "ok")
        elif reading:
            s["queue"] = "ok"
            # one bill at a time: a message in flight that the worker is not reading was dropped by a crash
            dropped = reading - (1 if current else 0)
            if dropped > 0 and alive:
                s["worker"] = "The worker crashed while reading a bill. Please upload it again"
            else:
                s["worker"] = "ok"
        elif waiting:
            s["queue"] = "ok"
            s["worker"] = ("ok" if state != "running" else "starting" if booting
                           else "The worker on the EC2 reader is not picking up bills")
        else:
            s["queue"] = "The bill never reached the queue (SQS)"
            s["worker"] = "ok"
    except Exception:
        s["queue"] = "The queue (SQS) did not answer"
        s.setdefault("worker", "ok")
    if state == "running" and not booting and not alive:
        s["worker"] = "The worker on the EC2 reader is not running"
    s["qwen"] = "ok" if qwen_ok() else "The Qwen model (Bedrock) did not answer"
    return s


def worker(action=None, job_id=None):
    """GET /worker: state of the EC2 reader (+ per-service checks for ?job=); POST /worker/start|stop turns it
    on/off."""
    if not WORKER_INSTANCE_ID or action not in (None, "start", "stop"):
        return response(404, {"error": "Not found"})
    ec2 = boto3.client("ec2", config=FAST)
    try:
        if action == "start":
            ec2.start_instances(InstanceIds=[WORKER_INSTANCE_ID])
        elif action == "stop":
            ec2.stop_instances(InstanceIds=[WORKER_INSTANCE_ID])
    except ClientError as e:            # e.g. start while it is still stopping
        return response(409, {"error": e.response["Error"].get("Message", "Try again in a minute")})
    inst = ec2.describe_instances(InstanceIds=[WORKER_INSTANCE_ID])["Reservations"][0]["Instances"][0]
    out = {"state": inst["State"]["Name"]}
    if action is None and JOB_ID.fullmatch(job_id or ""):
        out["services"] = health(job_id, inst)
        out["problems"] = [v for v in out["services"].values() if v not in ("ok", "starting")]
    return response(200, out)


def create_job(event):
    try:
        body = json.loads(event.get("body") or "{}")
    except json.JSONDecodeError:
        return response(400, {"error": "Body must be JSON"})
    content_type = body.get("content_type")
    if content_type not in TYPES:
        return response(400, {"error": "Only PDF files are accepted"})
    if active_jobs() >= MAX_ACTIVE_JOBS:
        return response(429, {"error": f"{MAX_ACTIVE_JOBS} bills are already being read. "
                                       "Please try again in a few minutes."})
    job_id = uuid.uuid4().hex
    upload = s3().generate_presigned_post(
        Bucket=BUCKET,
        Key=f"uploads/{job_id}.{TYPES[content_type]}",
        Fields={"Content-Type": content_type},
        Conditions=[{"Content-Type": content_type}, ["content-length-range", 1, MAX_BYTES]],
        ExpiresIn=UPLOAD_TTL,
    )
    return response(201, {"job_id": job_id, "upload": upload})


def fail_job(job_id, event):
    """The page's checks confirmed a failed service: end the job now. The error result stops the page waiting and
    the PDF is deleted, so the bill no longer counts as active and the worker skips it if it starts later."""
    if not JOB_ID.fullmatch(job_id or ""):
        return response(404, {"error": "Unknown job"})
    if result_exists(job_id):
        return response(409, {"error": "The bill already has a result"})
    try:
        reason = str(json.loads(event.get("body") or "{}").get("error") or "")[:500].strip().rstrip(".")
    except (json.JSONDecodeError, AttributeError):
        reason = ""
    body = {"job_id": job_id, "status": "error",
            "error": f"{reason or 'The bill reader failed'}. The bill was not kept: upload it again once this is fixed."}
    s3().put_object(Bucket=BUCKET, Key=f"results/{job_id}.json", Body=json.dumps(body).encode(),
                    ContentType="application/json")
    for o in s3().list_objects_v2(Bucket=BUCKET, Prefix=f"uploads/{job_id}.").get("Contents", []):
        s3().delete_object(Bucket=BUCKET, Key=o["Key"])
    return response(200, body)


def upload_is_stale(job_id):
    """Upload older than the reader's longest run (15 min) and still no result."""
    ups = s3().list_objects_v2(Bucket=BUCKET, Prefix=f"uploads/{job_id}.").get("Contents", [])
    return bool(ups) and ups[0]["LastModified"] < datetime.now(timezone.utc) - ACTIVE_WINDOW


def get_job(job_id):
    if not JOB_ID.fullmatch(job_id or ""):
        return response(404, {"error": "Unknown job"})
    try:
        obj = s3().get_object(Bucket=BUCKET, Key=f"results/{job_id}.json")
    except ClientError as e:
        if e.response["Error"]["Code"] in ("NoSuchKey", "404"):
            if upload_is_stale(job_id):   # reader crashed (e.g. out of memory) and wrote no result
                return response(200, {"job_id": job_id, "status": "error",
                                      "error": "The bill could not be read (the reader stopped without a result)."})
            return response(200, {"job_id": job_id, "status": "processing"})
        raise
    return response(200, json.loads(obj["Body"].read()))


def handler(event, context=None):
    route = event.get("routeKey", "")
    if route == "POST /jobs":
        return create_job(event)
    if route == "GET /jobs/{job_id}":
        return get_job((event.get("pathParameters") or {}).get("job_id"))
    if route == "POST /jobs/{job_id}/fail":
        return fail_job((event.get("pathParameters") or {}).get("job_id"), event)
    if route == "GET /worker":
        return worker(job_id=(event.get("queryStringParameters") or {}).get("job"))
    if route == "POST /worker/{action}":
        return worker((event.get("pathParameters") or {}).get("action"))
    return response(404, {"error": "Not found"})
