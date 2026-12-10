"""EC2 worker for the bill-ocr-ec2 API: the same handler as the Lambda, fed from SQS instead of S3 -> Lambda.

S3 upload (uploads/<job>.pdf) -> SQS message -> handle_upload() -> results/<job>.json, which GET /jobs/{id} reads.
Runs inside the Lambda container image (docker run --entrypoint python ... /w/worker.py), one bill at a time.
Env: QUEUE_URL, AWS_REGION, KNOWN_CUSTOMERS_PARAM (SSM parameter holding the company config).
"""
import json
import os
import time
import traceback
from urllib.parse import unquote_plus

import boto3

REGION = os.environ["AWS_REGION"]
if os.environ.get("KNOWN_CUSTOMERS_PARAM"):          # set before app reads it at import
    os.environ["KNOWN_CUSTOMERS"] = boto3.client("ssm", region_name=REGION).get_parameter(
        Name=os.environ["KNOWN_CUSTOMERS_PARAM"])["Parameter"]["Value"].strip()

import app  # noqa: E402

QUEUE_URL = os.environ["QUEUE_URL"]
IDLE_STOP_S = int(os.environ.get("IDLE_STOP_S", "600"))   # stop the instance after 10 min without jobs
INSTANCE_ID = os.environ.get("INSTANCE_ID")
sqs = boto3.client("sqs", region_name=REGION)


class Deadline:
    """Stands in for the Lambda context: the same 900 s budget, so the page guard in app.process works."""
    def __init__(self, seconds=900):
        self.end = time.time() + seconds

    def get_remaining_time_in_millis(self):
        return int((self.end - time.time()) * 1000)


def keys(message):
    """(bucket, key) pairs of an S3 event; the s3:TestEvent sent when the queue is wired has none."""
    return [(r["s3"]["bucket"]["name"], unquote_plus(r["s3"]["object"]["key"]))
            for r in json.loads(message["Body"]).get("Records", [])]


def main():
    print("worker ready", flush=True)
    last_job = time.time()                   # counts from boot: started but unused also stops
    while True:
        for m in sqs.receive_message(QueueUrl=QUEUE_URL, WaitTimeSeconds=20,
                                     MaxNumberOfMessages=1).get("Messages", []):
            try:
                for bucket, key in keys(m):
                    app.handle_upload(bucket, key, Deadline())   # writes the result or an error result
            except Exception:
                traceback.print_exc()
            # deleted even after a failure: like the Lambda (no retries), a bad bill is not read twice
            sqs.delete_message(QueueUrl=QUEUE_URL, ReceiptHandle=m["ReceiptHandle"])
            last_job = time.time()
        if INSTANCE_ID and time.time() - last_job > IDLE_STOP_S:
            print("idle, stopping instance", flush=True)
            boto3.client("ec2", region_name=REGION).stop_instances(InstanceIds=[INSTANCE_ID])
            time.sleep(300)                  # the instance shuts down during this sleep


if __name__ == "__main__":
    main()
