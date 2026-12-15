# Bill Extractor

Upload a supplier bill PDF (any layout, any country, any currency, any tax) and get structured data back:
header fields (supplier, customer, tax numbers, dates, totals, currency, bank details), a taxes list,
line items, every other labelled value, and arithmetic checks.

Reading is done by **PaddleOCR** (CPU) on an **EC2 instance** and **Qwen3 32B** on Amazon Bedrock. A web
page on Amplify Hosting uploads the bill, turns the EC2 reader on and off, shows the result and warns
when a service is down.

---

## Contents

1. [How it works](#1-how-it-works)
2. [Repository layout](#2-repository-layout)
3. [Run it locally](#3-run-it-locally)
4. [Deploy and update on AWS](#4-deploy-and-update-on-aws)
5. [Things that will bite you](#5-things-that-will-bite-you)
6. [Cost, security and data retention](#6-cost-security-and-data-retention)
7. [Tear down](#7-tear-down)

---

## 1. How it works

```
Web page (Amplify)
  | Turn on / off   -> POST /worker/start|stop
  | Upload          -> POST /jobs (presigned form) -> PDF straight to S3 uploads/<job>.pdf
  | Wait            -> GET /jobs/<job> every 5 s
  | Service checks  -> GET /worker?job=<job> 1 min after upload, then every 30 s
  v
API Lambda (api/app.py, behind API Gateway)
S3 uploads/ --(event)--> SQS queue --> EC2 worker (container/ec2/worker.py, in Docker)
                                         PDF -> pages (200 dpi) -> PaddleOCR -> text lines with x/y
                                         -> Qwen3 32B (one call, universal/extract.py prompt) -> JSON
                                         -> company config swap -> arithmetic checks
                                         -> S3 results/<job>.json            (the page shows it)
                                         -> S3 health/worker.json every 30 s (heartbeat)
```

- **Turning on/off.** The instance bills per second while running. Turn it on before uploading: a bill
  uploaded while it is off is failed by the first service check (1 min after upload).
- **Service checks.** `GET /worker?job=` checks EC2 state, the upload in S3, the queue counters, the
  worker heartbeat and Qwen (a 1-token call, cached 5 min). The page shows a small "please wait" notice,
  or a pop-up naming the problem (EC2 off, worker not running / crashed / stuck, bill not queued, Qwen
  down). EC2 off counts at once; other problems must repeat on two checks. A confirmed problem **fails the
  bill** (`POST /jobs/{id}/fail`): error result written, PDF deleted, pop-up names the problem (with Turn on
  when EC2 is off). The worker skips queue messages whose PDF is gone, so a failed bill is never read later.
- **Company config** (`KnownCustomers`, `Name|VAT;Name|VAT`): the companies whose bills are processed.
  If Qwen puts one of them in the supplier slot, supplier and customer are swapped. Stored in SSM
  (`/bill-ocr-ec2/known-customers`), read by the worker at start.
- **Limits.** PDF only, max 10 MB, first 4 pages, 900 s per bill, at most 2 unread bills at a time.

## 2. Repository layout

| Path | Purpose |
|---|---|
| `universal/extract.py` | The core: prompt and schema, OCR text layout, Qwen call, number parsing, checks |
| `container/universal/app.py` | Bill reader: `handle_upload()` (S3 -> result) and `process()` (bytes -> result) |
| `billocr/ocr.py` | PaddleOCR wrapper |
| `container/ec2/worker.py` | EC2 worker loop: SQS -> reader -> result; heartbeat |
| `container/universal/Dockerfile.paddle-code` | **Worker image build**: pinned Paddle base in `billocrdemo-bench` + current code |
| `container/universal/Dockerfile.paddle` | Full Paddle image from scratch (rebuilds the base; needs `scripts/copy_models.py`) |
| `container/universal/Dockerfile`, `build_check.py` | ONNX Runtime variant (faster only on many cores) |
| `template-ec2.yaml` | AWS stack `bill-ocr-ec2`: EC2, IAM, bucket, queue, API, SSM config |
| `scripts/ec2_worker_setup.sh` | Installs and starts the worker container on the instance |
| `api/app.py` | API: jobs, results, EC2 on/off, service checks |
| `web/` | The page (`index.html`, `app.js`, `style.css`; `config.js` is replaced on deploy) |
| `scripts/deploy_web.py` | Publishes `web/` to Amplify with the API URL |
| `scripts/call_api.py` | Send a PDF to the API from the command line |
| `scripts/mock_api.py` | Local fake API for trying the page without AWS (`--real`: real OCR + Qwen) |
| `experiments/phase0/` | Offline prompt/OCR scoring on the sample bills (see its README) |
| `tests/` | API, reader and browser tests |

Not in git: `samconfig.toml` (holds the company config), `samples/New bills/` (real bills and
`ground_truth.json`), `models/`, `.aws-sam*` build folders.

## 3. Run it locally

**Python 3.11** (PaddlePaddle 3.4.0 has no 3.12+ wheels here).

```bash
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1     macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt \
    --extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cpu/
python -m playwright install chromium     # macOS/Linux only; Windows uses the installed Edge

pytest                                    # ~50 tests, ~20 s: API, reader (fake S3/Bedrock), web page
python scripts/mock_api.py                # page with a canned result: http://localhost:8765
python scripts/mock_api.py --real         # real OCR + real Qwen (needs AWS credentials)
python experiments/phase0/phase0.py ...   # prompt scoring, see experiments/phase0/README.md
```

## 4. Deploy and update on AWS

Account `bill-ext` profile, region `ap-southeast-2`. Log in first: `aws login --profile bill-ext`.
Tools: AWS CLI v2, SAM CLI, Docker. On Windows Git Bash prefix SSM parameter paths with `MSYS_NO_PATHCONV=1`.

### 4.1 Stack (template, API, permissions)

`samconfig.toml` section `[ec2]` holds the stack settings and the company config (`KnownCustomers`).

```bash
B=bill-ocr-ec2-bills-182243447281
aws s3 cp container/ec2/worker.py        s3://$B/ec2test/worker.py        --profile bill-ext
aws s3 cp scripts/ec2_worker_setup.sh    s3://$B/ec2test/ec2_worker_setup.sh --profile bill-ext
sam build --config-env ec2 && sam deploy --config-env ec2
```

Read the change set before confirming: **`Instance ... Replacement True` terminates the instance**
(changing `LatestAmi` or `InstanceType` does that). `UserData` changes stop and start it.

### 4.2 Worker code or prompt change (new image)

```bash
R=182243447281.dkr.ecr.ap-southeast-2.amazonaws.com; TAG=paddle-<short git sha>
aws ecr get-login-password --profile bill-ext | docker login -u AWS --password-stdin $R
docker build -f container/universal/Dockerfile.paddle-code -t $R/billocrdemo-bench:$TAG .
docker push $R/billocrdemo-bench:$TAG
```

Then, with the instance running, reinstall the worker with the new tag (SSM Run Command):

```bash
aws ssm send-command --profile bill-ext --instance-ids i-0466ddf88a7c9b002 --document-name AWS-RunShellScript \
  --parameters 'commands=["aws s3 cp --quiet s3://bill-ocr-ec2-bills-182243447281/ec2test/ec2_worker_setup.sh /root/s.sh && bash /root/s.sh bill-ocr-ec2-bills-182243447281 <queue url> '$TAG'"]'
```

Set `WorkerImageTag`'s default in `template-ec2.yaml` to the new tag, so a replaced instance installs it.
Only `worker.py` changed? Copy it to `ec2test/` (4.1) and run the same command with the current tag.

### 4.3 Web page

```bash
BILL_AWS_ACCOUNT=182243447281 AWS_PROFILE=bill-ext \
  python scripts/deploy_web.py https://t2puhqxtoj.execute-api.ap-southeast-2.amazonaws.com d16jwp4thgf3h
```

## 5. Things that will bite you

| Symptom | Cause | Fix |
|---|---|---|
| Deploy terminated the instance | A new AMI (or instance type) replaces it | `LatestAmi` is pinned; change it only on purpose |
| `sam deploy` used an old parameter value | SAM reuses the stack's previous values | Values live in `samconfig.toml [ec2]` |
| Instance type refused | The account is on the Free Tier plan | m7i-flex.large (used), c7i-flex.large, t3/t8i micro/small |
| ECR pull "no basic auth" on Windows | Broken Docker credential store | Temporary `DOCKER_CONFIG` folder with an inline `auths` entry |
| SSM path "not found" in Git Bash | MSYS path conversion | `MSYS_NO_PATHCONV=1` |
| Base image gone from ECR | A keep-N lifecycle rule | `billocrdemo-bench` has none; keep the base digest there |

**Why not Lambda** (the earlier pipeline, removed): this account caps Lambda memory at 3008 MB
(~1.7 vCPU) and concurrency at 10; raising either needs an AWS Support case from the console. On
Lambda, PaddleOCR took 50-115 s per page; on EC2 m7i-flex.large 28-66 s. ONNX Runtime was slower on
2 vCPU (recognition dominates) and only pays off on multi-core machines.

## Monitoring (CloudWatch, free tier only)

Everything is in `template-ec2.yaml` (section "CloudWatch") and `scripts/ec2_worker_setup.sh`:

| What | Where | Free-tier use |
|---|---|---|
| Dashboard `bill-ocr-ec2` | CloudWatch → Dashboards: alarms, EC2 CPU/memory/disk, worker errors, queue, API function, API Gateway, Qwen calls/tokens, page, S3 size | 1 of 3 dashboards |
| Worker logs | Log group `/bill-ocr-ec2/worker` (7 days); `docker logs billworker` still works on the instance | small part of 5 GB/month |
| API logs | Log group `/aws/lambda/bill-ocr-ec2-ApiFunction-…` (7 days) | as above |
| Agent metrics | CloudWatch agent on EC2, config in SSM `AmazonCloudWatch-bill-ocr-ec2`: memory and root disk, every 5 min | 2 of 10 custom metrics |
| Worker errors | Metric filters on the worker logs (`failed:`, or a Python `Traceback` but not Paddle's `C++ Traceback` printed on every EC2 stop) → `BillOcr/WorkerErrors` | 1 of 10 custom metrics |
| 9 alarms | API errors, API 5xx, bill stuck in queue > 16 min, EC2 status check, **EC2 idle 30 min → turns EC2 off**, memory > 90%, disk > 85%, worker errors, page 5xx | 9 of 10 alarms |

No alarm sends email (no SNS topic). To add email: create an SNS topic with an email subscription and add
its ARN to each alarm's `AlarmActions`. Deliberately not used (paid, or would store bill text): EC2 detailed
monitoring, S3 request metrics, Bedrock invocation logging, anomaly detection, Logs Insights queries in the
dashboard, Application Insights (removed 2026-12-15: its alarms, OpsCenter and agent config exceeded the free
tier).

## 6. Cost, security and data retention

- **Cost.** EC2 m7i-flex.large while running (free-tier credits on this account), EBS 30 GB, ECR images,
  Qwen tokens (~4k in / ~1.4k out per bill), a few cents of S3/SQS/API. Turn the reader off when idle.
- **Network.** The instance has no inbound ports; it is reached only through SSM.
- **Data.** Uploads and results are deleted after 1 day (S3 lifecycle); bucket private and encrypted.
  Logs (job id, status, timings, token counts; no bill content) are kept 7 days.
- **Never commit** `samconfig.toml`, real bills, `.env*`, AWS credentials.

## 7. Tear down

```bash
aws amplify delete-app --app-id d16jwp4thgf3h --profile bill-ext
aws s3 rm s3://bill-ocr-ec2-bills-182243447281 --recursive --profile bill-ext
sam delete --stack-name bill-ocr-ec2 --profile bill-ext
aws ecr delete-repository --repository-name billocrdemo-bench --force --profile bill-ext   # kept by the stack
```
