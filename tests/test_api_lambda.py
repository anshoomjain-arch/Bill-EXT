"""API (EC2 pipeline) with a fake S3 for results and real (offline) presigning with dummy credentials."""
import importlib.util
import json

from datetime import datetime, timedelta, timezone

import boto3
import pytest
from botocore.exceptions import ClientError

NOW = datetime.now(timezone.utc)

from conftest import ROOT

spec = importlib.util.spec_from_file_location("api_app", ROOT / "api" / "app.py")
api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)


class FakeS3:
    """Presigning is done by a real boto3 client (pure local signing, no network)."""
    def __init__(self, objects):
        self.objects = objects
        self.real = boto3.client("s3", region_name="us-east-1", aws_access_key_id="AKIAFAKE",
                                 aws_secret_access_key="fake")

    def generate_presigned_post(self, **kw):
        return self.real.generate_presigned_post(**kw)

    def get_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        import io
        return {"Body": io.BytesIO(self.objects[Bucket, Key])}

    def head_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {}

    def put_object(self, Bucket, Key, Body, **kw):
        self.objects[Bucket, Key] = Body

    def delete_object(self, Bucket, Key):
        self.objects.pop((Bucket, Key), None)

    def list_objects_v2(self, Bucket, Prefix):
        return {"Contents": [{"Key": k, "LastModified": self.modified.get(k, NOW)}
                             for b, k in self.objects if b == Bucket and k.startswith(Prefix)]}

    modified = {}


@pytest.fixture
def fake(monkeypatch):
    s3 = FakeS3({})
    monkeypatch.setattr(api, "_s3", s3)
    monkeypatch.setattr(api, "BUCKET", "bills-bucket")
    return s3


def call(route, body=None, job_id=None):
    r = api.handler({"routeKey": route, "body": json.dumps(body) if body is not None else None,
                     "pathParameters": {"job_id": job_id} if job_id else None})
    return r["statusCode"], json.loads(r["body"])


def test_create_job_returns_presigned_post(fake):
    code, body = call("POST /jobs", {"content_type": "application/pdf"})
    assert code == 201
    job_id, up = body["job_id"], body["upload"]
    assert api.JOB_ID.fullmatch(job_id)
    assert up["url"].startswith("https://bills-bucket.s3.amazonaws.com")
    assert up["fields"]["key"] == f"uploads/{job_id}.pdf"
    assert up["fields"]["Content-Type"] == "application/pdf"
    policy = json.loads(__import__("base64").b64decode(up["fields"]["policy"]))
    assert ["content-length-range", 1, 10 * 1024 * 1024] in policy["conditions"]


@pytest.mark.parametrize("body", [{"content_type": "image/png"}, {}, None])
def test_create_job_rejects_other_types(fake, body):
    assert call("POST /jobs", body)[0] == 400


def test_bad_json_rejected(fake):
    r = api.handler({"routeKey": "POST /jobs", "body": "{nope"})
    assert r["statusCode"] == 400


def test_get_job_processing_then_done(fake):
    jid = "a" * 32
    assert call("GET /jobs/{job_id}", job_id=jid) == (200, {"job_id": jid, "status": "processing"})
    fake.objects["bills-bucket", f"results/{jid}.json"] = json.dumps(
        {"job_id": jid, "status": "done", "result": {"fields": []}}).encode()
    code, body = call("GET /jobs/{job_id}", job_id=jid)
    assert code == 200 and body["status"] == "done"


@pytest.mark.parametrize("jid", ["../secret", "UPLOADS", "a" * 31, "results/x"])
def test_get_job_rejects_bad_ids(fake, jid):
    assert call("GET /jobs/{job_id}", job_id=jid)[0] == 404


def test_busy_when_two_jobs_running(fake):
    for j in ("a" * 32, "b" * 32):
        fake.objects["bills-bucket", f"uploads/{j}.pdf"] = b"x"
    code, body = call("POST /jobs", {"content_type": "application/pdf"})
    assert code == 429 and "try again" in body["error"]


def test_finished_and_old_uploads_do_not_count(fake):
    fake.objects["bills-bucket", f"uploads/{'a' * 32}.pdf"] = b"x"            # running
    fake.objects["bills-bucket", f"uploads/{'b' * 32}.pdf"] = b"x"            # finished
    fake.objects["bills-bucket", f"results/{'b' * 32}.json"] = b"{}"
    fake.objects["bills-bucket", f"uploads/{'c' * 32}.pdf"] = b"x"            # older than 16 min
    fake.modified = {f"uploads/{'c' * 32}.pdf": NOW - timedelta(minutes=30)}
    assert call("POST /jobs", {"content_type": "application/pdf"})[0] == 201


def test_unknown_route(fake):
    assert call("DELETE /jobs")[0] == 404


def test_upload_url_is_regional(monkeypatch):
    """Global s3.amazonaws.com 307-redirects new non-us-east-1 buckets without CORS -> browser 'Failed to fetch'."""
    for k, v in (("AWS_REGION", "ap-southeast-2"), ("AWS_ACCESS_KEY_ID", "AKIAFAKE"), ("AWS_SECRET_ACCESS_KEY", "fake")):
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(api, "_s3", None)
    url = api.s3().generate_presigned_post("bills-bucket", "uploads/x.pdf")["url"]
    assert url == "https://bills-bucket.s3.ap-southeast-2.amazonaws.com/"


def test_only_pdf_accepted(fake):
    code, body = call("POST /jobs", {"content_type": "image/png"})
    assert code == 400 and body["error"] == "Only PDF files are accepted"


def test_crashed_reader_reported_as_error(fake, monkeypatch):
    jid, old = "b" * 32, "c" * 32
    fake.objects["bills-bucket", f"uploads/{jid}.pdf"] = b"%PDF"
    fake.objects["bills-bucket", f"uploads/{old}.pdf"] = b"%PDF"
    monkeypatch.setattr(FakeS3, "modified", {f"uploads/{old}.pdf": NOW - api.timedelta(minutes=20)})
    assert call("GET /jobs/{job_id}", job_id=jid)[1]["status"] == "processing"
    code, body = call("GET /jobs/{job_id}", job_id=old)
    assert code == 200 and body["status"] == "error" and "without a result" in body["error"]


def test_worker_routes(monkeypatch):
    calls = []

    class FakeEc2:
        def start_instances(self, InstanceIds):
            calls.append(("start", InstanceIds))

        def stop_instances(self, InstanceIds):
            calls.append(("stop", InstanceIds))
            raise ClientError({"Error": {"Code": "IncorrectInstanceState", "Message": "busy"}}, "StopInstances")

        def describe_instances(self, InstanceIds):
            return {"Reservations": [{"Instances": [{"State": {"Name": "pending"}}]}]}

    monkeypatch.setattr(api.boto3, "client", lambda name, **kw: FakeEc2())
    route = lambda key, action=None: api.handler({"routeKey": key, "pathParameters": {"action": action}})
    monkeypatch.setattr(api, "WORKER_INSTANCE_ID", None)
    assert route("GET /worker")["statusCode"] == 404                     # no instance configured
    monkeypatch.setattr(api, "WORKER_INSTANCE_ID", "i-123")
    r = route("POST /worker/{action}", "start")
    assert r["statusCode"] == 200 and json.loads(r["body"]) == {"state": "pending"}
    assert route("POST /worker/{action}", "stop")["statusCode"] == 409   # AWS refusal reported, not a crash
    assert route("POST /worker/{action}", "reboot")["statusCode"] == 404
    assert calls == [("start", ["i-123"]), ("stop", ["i-123"])]


JOB = "a" * 32
OTHER = "b" * 32
IDLE = (10, None, None)          # heartbeat: seconds old, bill being read, reading it for how many seconds


@pytest.mark.parametrize("state,booted_s,waiting,reading,uploaded,result,qwen,hb,problems", [
    ("running", 600, 0, 1, True, False, True, (10, JOB, 30), []),                 # being read: all fine
    ("stopped", 600, 1, 0, True, False, True, None, ["The EC2 reader is stopped"]),
    ("pending", 0, 1, 0, True, False, True, None, []),                           # turning on: not a problem
    ("running", 30, 1, 0, True, False, True, None, []),                          # worker still starting
    ("running", 600, 1, 0, True, False, True, IDLE, ["The worker on the EC2 reader is not picking up bills"]),
    ("running", 600, 0, 0, True, False, True, IDLE, ["The bill never reached the queue (SQS)"]),
    ("running", 600, 0, 0, True, True, True, IDLE, []),                          # just finished
    ("running", 600, 0, 1, False, False, True, (10, JOB, 30), ["The bill was not found in storage (S3)"]),
    ("running", 600, 0, 1, True, False, False, (10, JOB, 30), ["The Qwen model (Bedrock) did not answer"]),
    # heartbeat rules
    ("running", 600, 0, 1, True, False, True, None, ["The worker on the EC2 reader is not running"]),
    ("running", 600, 0, 1, True, False, True, (200, JOB, 30), ["The worker on the EC2 reader is not running"]),
    ("running", 600, 0, 1, True, False, True, IDLE,                               # crashed, restarted idle
     ["The worker crashed while reading a bill. Please upload it again"]),
    ("running", 600, 0, 2, True, False, True, (10, OTHER, 30),                    # crashed on this, reads next
     ["The worker crashed while reading a bill. Please upload it again"]),
    ("running", 600, 0, 2, True, False, True, (10, JOB, 30), []),                 # older drop, this one fine
    ("running", 600, 1, 1, True, False, True, (10, OTHER, 30), []),               # waits behind another bill
    ("running", 600, 0, 1, True, False, True, (10, JOB, 1000),
     ["The worker is stuck on this bill. Please upload it again"]),
    ("running", 600, 0, 0, True, False, True, (10, JOB, 5), []),                  # counters lag: heartbeat wins
])
def test_worker_health(monkeypatch, fake, state, booted_s, waiting, reading, uploaded, result, qwen, hb, problems):
    if uploaded:
        fake.objects["bills-bucket", f"uploads/{JOB}.pdf"] = b"%PDF"
    if result:
        fake.objects["bills-bucket", f"results/{JOB}.json"] = b"{}"
    if hb:
        age, job, busy_s = hb
        fake.objects["bills-bucket", "health/worker.json"] = json.dumps({
            "at": (NOW - timedelta(seconds=age)).isoformat(), "job": job,
            "since": job and (NOW - timedelta(seconds=busy_s)).isoformat()}).encode()

    class Fake:
        def describe_instances(self, InstanceIds):
            return {"Reservations": [{"Instances": [{"State": {"Name": state},
                                                     "LaunchTime": NOW - timedelta(seconds=booted_s)}]}]}

        def get_queue_attributes(self, QueueUrl, AttributeNames):
            return {"Attributes": {"ApproximateNumberOfMessages": str(waiting),
                                   "ApproximateNumberOfMessagesNotVisible": str(reading)}}

        def converse(self, **kw):
            assert kw["inferenceConfig"]["maxTokens"] == 1
            if not qwen:
                raise ClientError({"Error": {"Code": "ServiceUnavailable"}}, "Converse")

    monkeypatch.setattr(api.boto3, "client", lambda name, **kw: Fake())
    monkeypatch.setattr(api, "WORKER_INSTANCE_ID", "i-123")
    monkeypatch.setattr(api, "_qwen", {"at": None, "ok": None})
    r = api.handler({"routeKey": "GET /worker", "queryStringParameters": {"job": JOB}})
    body = json.loads(r["body"])
    assert r["statusCode"] == 200 and body["state"] == state and body["problems"] == problems
    assert set(body["services"]) == {"api", "ec2", "storage", "queue", "worker", "qwen"}
    plain = json.loads(api.handler({"routeKey": "GET /worker"})["body"])
    assert plain == {"state": state}                                            # panel poll stays light


def test_qwen_check_is_cached(monkeypatch):
    n = []

    class Fake:
        def converse(self, **kw):
            n.append(1)

    monkeypatch.setattr(api.boto3, "client", lambda name, **kw: Fake())
    monkeypatch.setattr(api, "_qwen", {"at": None, "ok": None})
    assert api.qwen_ok() and api.qwen_ok() and len(n) == 1


def test_fail_job_drops_the_bill(fake):
    """A confirmed failed service ends the job: error result written, PDF deleted, no longer counted as active."""
    jid = "a" * 32
    fake.objects["bills-bucket", f"uploads/{jid}.pdf"] = b"%PDF"
    r = api.handler({"routeKey": "POST /jobs/{job_id}/fail", "pathParameters": {"job_id": jid},
                     "body": json.dumps({"error": "The EC2 reader is stopped"})})
    assert r["statusCode"] == 200
    assert ("bills-bucket", f"uploads/{jid}.pdf") not in fake.objects
    code, body = call("GET /jobs/{job_id}", job_id=jid)
    assert body["status"] == "error" and body["error"].startswith("The EC2 reader is stopped. The bill was not kept")
    assert api.active_jobs() == 0
    again = api.handler({"routeKey": "POST /jobs/{job_id}/fail", "pathParameters": {"job_id": jid}, "body": None})
    assert again["statusCode"] == 409                                    # a result is never overwritten


@pytest.mark.parametrize("jid", ["../x", "a" * 31])
def test_fail_job_rejects_bad_ids(fake, jid):
    assert api.handler({"routeKey": "POST /jobs/{job_id}/fail", "pathParameters": {"job_id": jid}})["statusCode"] == 404
