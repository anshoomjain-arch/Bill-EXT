"""EC2 worker for the bill-ocr-ec2 API: the same handler as the Lambda, fed from SQS instead of S3 -> Lambda.

S3 upload (uploads/<job>.pdf) -> SQS message -> handle_upload() -> results/<job>.json, which GET /jobs/{id} reads.
Runs inside the Lambda container image (docker run --entrypoint python ... /w/worker.py), one bill at a time.
Env: QUEUE_URL, AWS_REGION, KNOWN_CUSTOMERS_PARAM (SSM parameter holding the company config),
HEARTBEAT_BUCKET (the jobs bucket: health/worker.json, read by GET /worker?job= to catch a dead or crashed worker).
"""
import json
import os
import threading
import time
import traceback
from datetime import datetime, timezone
from urllib.parse import unquote_plus

import boto3
from botocore.exceptions import ClientError

REGION = os.environ["AWS_REGION"]
if os.environ.get("KNOWN_CUSTOMERS_PARAM"):          # set before app reads it at import
    os.environ["KNOWN_CUSTOMERS"] = boto3.client("ssm", region_name=REGION).get_parameter(
        Name=os.environ["KNOWN_CUSTOMERS_PARAM"])["Parameter"]["Value"].strip()

import app  # noqa: E402

QUEUE_URL = os.environ["QUEUE_URL"]
sqs = boto3.client("sqs", region_name=REGION)
s3 = boto3.client("s3", region_name=REGION)
HEARTBEAT_BUCKET = os.environ.get("HEARTBEAT_BUCKET")
BEAT_S = 30
busy = {"job": None, "since": None}      # the bill being read now, for the heartbeat
_beat_lock = threading.Lock()


def beat():
    """health/worker.json = alive now + which bill it is reading since when. A worker that dies mid-bill stops
    beating, and after its restart beats with job None while the dropped bill's message is still in flight."""
    if not HEARTBEAT_BUCKET:
        return
    with _beat_lock:
        body = {"at": datetime.now(timezone.utc).isoformat(), **busy}
        try:
            s3.put_object(Bucket=HEARTBEAT_BUCKET, Key="health/worker.json", Body=json.dumps(body),
                          ContentType="application/json")
        except Exception:
            traceback.print_exc()


def beat_forever():
    while True:
        beat()
        time.sleep(BEAT_S)


class Deadline:
    """Stands in for the Lambda context: the same 900 s budget, so the page guard in app.process works."""
    def __init__(self, seconds=900):
        self.end = time.time() + seconds

    def get_remaining_time_in_millis(self):
        return int((self.end - time.time()) * 1000)


def uploaded(bucket, key):
    """False when the page's service checks already failed this bill (POST /jobs/{id}/fail deletes the PDF)."""
    try:
        s3.head_object(Bucket=bucket, Key=key)
    except ClientError as e:
        if e.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
            return False
        traceback.print_exc()          # unsure: try reading it, handle_upload writes an error result if it fails
    return True


def keys(message):
    """(bucket, key) pairs of an S3 event; the s3:TestEvent sent when the queue is wired has none."""
    return [(r["s3"]["bucket"]["name"], unquote_plus(r["s3"]["object"]["key"]))
            for r in json.loads(message["Body"]).get("Records", [])]


def main():
    threading.Thread(target=beat_forever, daemon=True).start()
    print("worker ready", flush=True)
    while True:
        for m in sqs.receive_message(QueueUrl=QUEUE_URL, WaitTimeSeconds=20,
                                     MaxNumberOfMessages=1).get("Messages", []):
            try:
                for bucket, key in keys(m):
                    if not uploaded(bucket, key):
                        print(f"skipped {key}: failed earlier by the service checks", flush=True)
                        continue
                    busy.update(job=app.job_id_from_key(key), since=datetime.now(timezone.utc).isoformat())
                    beat()
                    app.handle_upload(bucket, key, Deadline())   # writes the result or an error result
            except Exception:
                traceback.print_exc()
            # deleted even after a failure: like the Lambda (no retries), a bad bill is not read twice
            sqs.delete_message(QueueUrl=QUEUE_URL, ReceiptHandle=m["ReceiptHandle"])
            # cleared only after the delete: until then the message still counts as "being read"
            busy.update(job=None, since=None)
            beat()


if __name__ == "__main__":
    main()
