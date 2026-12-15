# Handover: Bill Extractor (EC2 pipeline)

Reads **any supplier bill PDF** (any layout, country, currency, tax) and returns structured data: header
fields, a taxes list, line items, every other labelled value, and arithmetic checks. Built and tested on
South African tower-site invoices.

- **Status (2026-12-14):** working on AWS; EC2 is the only pipeline. The earlier Lambda pipeline and the
  "pipeline 1 / 2" prototypes were removed (still in git history).
- **Flow charts:** [pipeline-flow.png](pipeline-flow.png) (technical, every file and service) and
  [pipeline-flow-simple.png](pipeline-flow-simple.png) (for presentations).
- **Setup and deploy commands:** [README.md](README.md). This document explains *what* and *why*, and what
  to change for a different approach.

---

## 1. Quick facts

| What | Value |
|---|---|
| Web page | https://main.d16jwp4thgf3h.amplifyapp.com (Amplify app `bill-ocr-demo`, id `d16jwp4thgf3h`) |
| API | https://t2puhqxtoj.execute-api.ap-southeast-2.amazonaws.com |
| AWS account / region | `182243447281` / `ap-southeast-2` (Sydney). CLI profile `bill-ext`, login `aws login --profile bill-ext` |
| CloudFormation stack | `bill-ocr-ec2` (from `template-ec2.yaml`) |
| EC2 instance | `i-0466ddf88a7c9b002`, m7i-flex.large (2 vCPU, 8 GB), AMI pinned `ami-052592480e545694f` |
| S3 bucket | `bill-ocr-ec2-bills-182243447281` |
| SQS queue | `bill-ocr-ec2-JobQueue-DRK238zYHbSG` |
| Company config | SSM parameter `/bill-ocr-ec2/known-customers` (value also in git-ignored `samconfig.toml`) |
| Worker image | ECR `billocrdemo-bench:paddle-generic-ed7535a` |
| LLM | Qwen3 32B on Amazon Bedrock, `qwen.qwen3-32b-v1:0` (one call per bill) |
| Monitoring | CloudWatch dashboard `bill-ocr-ec2`, worker logs `/bill-ocr-ec2/worker` |
| Git | branch `universal-phase0` of `github.com/anshoomjain-arch/Bill-EXT` |

**Account constraints that shaped the design:** Free Tier plan (only some instance types allowed); Lambda
capped at 3008 MB memory and 10 concurrent runs (raising needs an AWS Support case); us-east-1 and
**Amazon Textract are blocked** by an organisation policy (SCP); the LLM budget allows Qwen3 32B only.

---

## 2. What happens to one bill

1. **Pick the PDF** (web page). The page calls `POST /jobs`; the API checks it is a PDF and that fewer than 2
   bills are unread, then returns a job id and a signed S3 upload form (valid 10 min).
2. **Upload** straight from the browser to S3 `uploads/<job_id>.pdf` (max 10 MB; S3 enforces it).
3. **Queue:** S3 sends an event for `uploads/` to the SQS queue.
4. **Worker** (`container/ec2/worker.py` in Docker on EC2) long-polls the queue (20 s), takes one bill,
   checks the PDF still exists (a failed bill is skipped), and marks itself busy in its heartbeat.
5. **Reader** (`container/universal/app.py` `handle_upload`) downloads the PDF (max 4 pages, 900 s budget).
6. **Pages to images:** `universal/extract.py` `pages()` renders each page with pypdfium2 at up to 200 dpi.
7. **OCR:** `ocr_paddle()` → `billocr/ocr.py` PaddleOCR on the CPU: text boxes with positions
   (28–66 s per page on this instance: the slow step).
8. **Text layout:** `ocr_lines()` + `bill_text()` turn boxes into lines with x/y positions.
9. **LLM:** `build_prompt()` (schema + rules) → `call_qwen()` (Bedrock Converse) → `parse_json()`.
10. **Post-processing:** `apply_company_config()` swaps supplier/customer when one of *our* companies landed in
    the supplier slot; `checks()` runs arithmetic checks (opening + lines = total due, excl + VAT = incl, ...).
11. **Result:** written to S3 `results/<job_id>.json` (`status: done` or `status: error` with the message);
    then the queue message is deleted.
12. **Show:** the page polls `GET /jobs/{id}` every 5 s and renders header, taxes, line items, other values
    and checks, with CSV/JSON download.

**While waiting — service checks:** 1 minute after upload, then every 30 s, the page calls
`GET /worker?job=<id>`. The API checks EC2 state, the upload in S3, the queue counters, the worker
heartbeat (`health/worker.json`, written every 30 s) and Qwen (a 1-token call, cached 5 min).
EC2 off counts at once; other problems must appear on 2 checks in a row. A confirmed problem **fails the
bill**: the page calls `POST /jobs/{id}/fail`, the API writes an error result and deletes the PDF, and the
pop-up names the problem. Bills are **not** kept waiting: turn the reader on before uploading.

**On/off:** the page's buttons call `POST /worker/start|stop` (EC2 Start/StopInstances). EC2 bills per
second while running. After "running" the worker needs ~30 s before it reads bills.

---

## 3. AWS services and their purpose

| Service | Resource | Purpose | Where to look |
|---|---|---|---|
| **Amplify Hosting** | app `bill-ocr-demo` | Serves the static web page (`web/`) | Amplify console → app → Deployments / Access logs |
| **API Gateway (HTTP API)** | `bill-ocr-ec2` (`t2puhqxtoj`) | Public URL for the 5 routes, CORS | CloudWatch metrics `AWS/ApiGateway` (access logs off) |
| **Lambda** | `bill-ocr-ec2-ApiFunction-…` | Runs `api/app.py` (20 s timeout): jobs, results, on/off, checks, fail | CloudWatch log group `/aws/lambda/bill-ocr-ec2-ApiFunction-iywxhv9OsNiT` (7 days) |
| **S3** | `bill-ocr-ec2-bills-…` | `uploads/` bills, `results/` results, `health/` heartbeat, `ec2test/` worker files. uploads/results deleted after 1 day | S3 console |
| **SQS** | `JobQueue` | Hands bills to the worker one at a time (visibility 960 s, retention 1 day) | SQS console → Monitoring |
| **EC2** | `i-0466ddf88a7c9b002` | Runs the worker container (OCR + Qwen call). No inbound ports | EC2 console; logs: Session Manager → `sudo docker logs --tail 100 -f billworker` |
| **Systems Manager** | Session Manager, Run Command, Parameter Store | Shell access and remote commands without SSH; holds the company config | SSM console |
| **ECR** | `billocrdemo-bench` | Worker images and the Paddle base image (no lifecycle rule; kept if the stack is deleted) | ECR console |
| **Bedrock** | Qwen3 32B | Turns OCR text into JSON | CloudWatch metrics `AWS/Bedrock` (invocation logging off: it would store bill text) |
| **IAM** | 2 roles in the stack | Worker role (S3/SQS/SSM/Bedrock/ECR pull) and API role (S3/EC2/SQS/Bedrock) | IAM console |
| **CloudFormation** | `bill-ocr-ec2` | Creates and updates everything above except Amplify | Stack → Events / Change sets |
| **CloudWatch** | dashboard `bill-ocr-ec2`, 9 alarms, 2 log groups, agent | Free-tier monitoring of every service; the idle alarm turns EC2 off after 30 min (README "Monitoring") | CloudWatch → Dashboards → `bill-ocr-ec2` |

Also present: `aws-sam-cli-managed-default` stack and its bucket (SAM's deploy artifacts; leave them).

---

## 4. Every file and its purpose

### Runs for every bill
| File | Purpose |
|---|---|
| `web/index.html` | Page layout: upload form, EC2 on/off panel, results tables, service-check pop-up |
| `web/app.js` | Page logic: upload, polling, rendering, CSV/JSON download, on/off, service checks, failing the job |
| `web/style.css` | Page styles |
| `web/config.js` | API URL for the page; replaced on deploy by `scripts/deploy_web.py` (empty = same origin, local mock) |
| `api/app.py` | The API Lambda: `POST /jobs`, `GET /jobs/{id}`, `POST /jobs/{id}/fail`, `GET /worker`, `POST /worker/{start,stop}`; service checks (`health()`) |
| `container/ec2/worker.py` | Worker loop on EC2: queue → reader → result; heartbeat; skips failed bills; 900 s deadline |
| `container/universal/app.py` | Bill reader: `handle_upload()` (S3 → result) and `process()` (bytes → result); limits (pages, size, time) |
| `universal/extract.py` | **The core.** Page rendering, OCR wrappers (Paddle and ONNX), text layout, the **prompt** (`SCHEMA`, `SYSTEM`, `RULES`), Qwen call, JSON parsing, company config, checks |
| `billocr/ocr.py` | PaddleOCR engine setup and run (model choice, threads) |
| `billocr/__init__.py`, `universal/__init__.py` | Package markers |

### Infrastructure and deployment
| File | Purpose |
|---|---|
| `template-ec2.yaml` | CloudFormation/SAM template: EC2, roles, bucket, queue, API + routes, SSM parameter, ECR repo |
| `scripts/ec2_worker_setup.sh` | Installs/reinstalls the worker container on the instance (first boot via UserData, or via SSM) |
| `container/universal/Dockerfile.paddle-code` | **Normal worker image build:** pinned Paddle base from ECR + current code (~3 GB local disk) |
| `container/universal/Dockerfile.paddle` | Full Paddle image from scratch (needs `models/` from `copy_models.py`, ~5 GB disk); rebuilds the base |
| `container/universal/Dockerfile` + `build_check.py` | ONNX Runtime OCR variant (no PaddlePaddle). Slower than Paddle on 2 vCPU; worth it only on many cores |
| `scripts/copy_models.py` | Copies local Paddle model files into `models/` for the full Paddle build |
| `scripts/deploy_web.py` | Zips `web/` and deploys it to Amplify with the API URL |
| `scripts/aws_env.py` | Shared AWS session for the helper scripts; refuses to run unless `BILL_AWS_ACCOUNT` matches |
| `samconfig.toml` (not in git) | SAM deploy settings, section `[ec2]`, including the company config |
| `.dockerignore`, `.gitignore`, `.gitattributes` | What Docker/git include; line endings |

### Tools, tests and docs
| File | Purpose |
|---|---|
| `scripts/call_api.py` | Upload a PDF to the API from the terminal and print the result (like the Postman test) |
| `scripts/mock_api.py` | Local fake API for the page (`--real`: real OCR + real Qwen on your PC) |
| `experiments/phase0/phase0.py` | Offline scoring of OCR/prompt options against hand-made ground truth on the sample bills |
| `experiments/phase0/README.md` | Scoring results and history (Lambda timings, prompt versions) |
| `tests/test_api_lambda.py` | API tests with fake S3/EC2/SQS (routes, limits, service-check rules, fail route) |
| `tests/test_universal.py` | Reader tests with fake S3/Bedrock (result/error writing, company config, checks) |
| `tests/test_web_ui.py` | Browser tests (Playwright + Edge) of the page against `mock_api.py` |
| `tests/conftest.py`, `pytest.ini` | Test setup |
| `requirements.txt` / `requirements-dev.txt` / `requirements-lock.txt` | Runtime deps / test deps / full frozen versions |
| `README.md` | Setup, deploy, update and troubleshooting commands |
| `HANDOVER.md` | This document |
| `pipeline-flow*.png` / `.svg` | Flow charts (the `.svg` files are editable) |

Not in git: `samples/New bills/` (the 4 real test bills and `ground_truth.json`), `experiments/phase0/out/`,
`models/`, `.aws-sam*` build folders. **Never commit real bills or `samconfig.toml`.**

---

## 5. Day-to-day operations

| Task | How |
|---|---|
| Turn the reader on/off | Page buttons. CLI: `curl -X POST <API>/worker/start` (or `/stop`) |
| Read a bill without the page | `python scripts/call_api.py bill.pdf` (or Postman: `POST /jobs` → upload form to S3 → `GET /jobs/{id}`) |
| See worker logs | CloudWatch → Log groups → `/bill-ocr-ec2/worker` (7 days), or on the instance `sudo docker logs --tail 100 -f billworker` |
| See everything at once | CloudWatch → Dashboards → `bill-ocr-ec2` |
| See API logs | `aws logs tail /aws/lambda/bill-ocr-ec2-ApiFunction-iywxhv9OsNiT --since 1h --follow --profile bill-ext --region ap-southeast-2` |
| Run tests | `pytest` (52 tests, ~20 s) |
| Deploy the stack | README 4.1: copy `worker.py` + setup script to `ec2test/`, then `sam build --config-env ec2 && sam deploy --config-env ec2`; **read the change set** |
| Ship new reader code / prompt | README 4.2: build `Dockerfile.paddle-code`, push to `billocrdemo-bench`, reinstall via SSM, update `WorkerImageTag` default |
| Ship only `worker.py` | Copy it to `s3://…/ec2test/worker.py`, then on the instance: copy to `/opt/billworker/worker.py` and `docker restart billworker` |
| Deploy the page | README 4.3 (needs `BILL_AWS_ACCOUNT=182243447281 AWS_PROFILE=bill-ext`) |

**Safety rules for deploys:**
- A change set line `Instance … Replacement True` **terminates the instance**: stop and rethink.
- A `UserData` change stops and starts the instance (bills in progress are cut off: check the queue is empty first).
- The company config must stay the same: compare the SSM value's fingerprint (sha256, first 12 chars) before and after.
- Bills read with a new prompt can differ: re-score with `experiments/phase0` before shipping.

---

## 6. What to change for a different approach

| If you want… | Change | Watch out for |
|---|---|---|
| **Different or extra fields** | `SCHEMA` and `RULES` in `universal/extract.py`; the tables in `web/app.js` (`render`) and CSV export; `checks()` if new totals | Re-score with `experiments/phase0` (4 bills is a small set); new image needed (§5) |
| **A better / different prompt** | `SYSTEM`, `RULES`, `build_prompt()` in `universal/extract.py` | Judge over several runs (min/mean), never one run |
| **Another Bedrock model** | `QWEN_MODEL_ID` in `scripts/ec2_worker_setup.sh` (worker) and in `template-ec2.yaml` (API check); widen both roles' `bedrock:InvokeModel` (currently `qwen.*` only) | Budget; the JSON must still match `SCHEMA`; `qwen_ok()` in `api/app.py` tests the model named in the template |
| **An LLM outside AWS** | Replace `call_qwen()`; worker needs network access and an API key (store it in SSM SecureString, not in code) | Bill data would leave the account: get approval first |
| **Different OCR (ONNX)** | In `container/universal/app.py` use `ocr_onnx` instead of `ocr_paddle`; build `container/universal/Dockerfile` | Measured slower on 2 vCPU; only faster on 8+ cores |
| **Textract or another cloud OCR** | New `ocr_*()` returning the same row format as `ocr_paddle()` | Textract is blocked by the account's SCP |
| **Faster reading** | Bigger `InstanceType` in `template-ec2.yaml` (more vCPU helps OCR most); or lower `MAX_DPI` | Free Tier plan limits types; changing type **replaces** the instance; lower dpi loses small text |
| **GPU OCR** | GPU instance + Paddle GPU image (new Dockerfile) | Not available on the Free Tier plan; cost per hour |
| **More pages / bigger files** | `MAX_PAGES` (setup script env), `MAX_BYTES` (reader and `api/app.py`), 900 s budget (`worker.py` `Deadline`, SQS visibility 960 s, `STUCK_AFTER` in `api/app.py`) | Visibility timeout must stay above the per-bill budget |
| **More bills at once** | `MAX_ACTIVE_JOBS` (API env); more workers = more instances or an Auto Scaling group reading the same queue | Each instance costs; the health checks assume one instance (`WORKER_INSTANCE_ID`) |
| **Bills to wait while the reader is off** | Remove the fail call in `web/app.js` `check()` (the commit "Fail the bill when the service checks confirm a problem" shows the before/after) | Queue retention is 1 day; the page pop-up text assumes failing |
| **Different check timing** | `HEALTH_FIRST_MS`, `HEALTH_EVERY_MS` in `web/app.js`; thresholds `WORKER_GRACE`, `BEAT_STALE`, `STUCK_AFTER` in `api/app.py` | Too-fast checks false-alarm: the SQS counters lag ~1 min |
| **Always-on reader / auto start** | Leave EC2 running, or have `POST /jobs` call `start_instances` | Always-on cost; boot adds ~1.5 min to the first bill |
| **Accept images (PNG/JPG)** | `TYPES` in `api/app.py`, the file input in `web/index.html`/`app.js`, and an image branch in the reader before `pages()` | The S3 event filter is on `uploads/` (fine for any type) |
| **Different companies (config)** | `KnownCustomers` in `samconfig.toml [ec2]` → deploy; worker reads SSM at start (restart the container) | Format `Name|VAT;Name|VAT`; never print it in logs |
| **Keep data longer** | `LifecycleConfiguration` in `template-ec2.yaml`; log retention `RetentionInDays` | Bills contain personal and bank data |
| **Login on the page** | Amazon Cognito + an API Gateway JWT authorizer; restrict `AllowedOrigin` from `*` | See §7: today anyone with the URL can use it |
| **Email alerts** | SNS topic + email subscription; add its ARN to the alarms' `AlarmActions` in `template-ec2.yaml` | Free up to 1,000 emails/month; confirm the subscription email |
| **No auto-stop when idle** | Remove `AlarmActions` from `ReaderIdleAlarm` (or raise `EvaluationPeriods`, 6 x 5 min now) | An idle reader then runs until turned off |
| **More monitoring** | Keep within free tier: 10 custom metrics (3 used), 10 alarms (9 used), 3 dashboards (1 used) | Each extra agent metric or metric filter is a custom metric |
| **Back to Lambda** | Git history has `template-universal.yaml` and the Lambda handler (commit before "Remove the Lambda pipeline") | 3008 MB cap made OCR 50–115 s per page; raising it needs an AWS Support case |
| **Another region** | Region in `samconfig.toml`, the setup script (`ap-southeast-2`, ECR URL), `README.md`; Qwen must be offered there | ECR images and SSM parameter are regional: copy them |

---

## 7. Known risks and limits

- **No authentication.** The API and page are public: anyone with the URL can upload bills, read a result
  by job id (random, unguessable), and turn the EC2 instance on or off. Add Cognito before wider use.
- **Accuracy evidence is small:** 4 bills, and the prompt rules were tuned on the same 4. Expect lower
  accuracy on new suppliers; build a bigger test set (add bills + `ground_truth.json` entries, run phase0).
- **One worker, one bill at a time.** A 4-page bill can take ~4–5 minutes; a second user waits.
- **Idle auto-stop:** the reader turns itself off after 30 minutes under 3% CPU. Someone who turns it on and
  waits longer than that before uploading will find it off again.
- **Alarms notify no one** (no email set up): check the dashboard.
- **Base image pinned by digest** in `Dockerfile.paddle-code`: never delete that image from
  `billocrdemo-bench`; changing Python dependencies or models needs a full `Dockerfile.paddle` build.
- **Rare race:** if a problem is confirmed at the very moment the reader finishes, the page may show the
  failure while a correct result is written just after.
- **Header comment drift:** `container/universal/Dockerfile` says ONNX is ~10x faster; that was on a
  many-core PC. On this 2 vCPU instance it measured slower.

---

## 8. History in one paragraph

Started as an Indian electricity-bill reader with two pipelines (rules, then Qwen) on Lambda. Moved to
"read any bill": PaddleOCR text with x/y positions + one Qwen3 32B call scored 240/240 header fields on the
4 sample bills (`experiments/phase0`). Deployed on Lambda (stack `bill-ocr-universal`), then moved to EC2
because the account's Lambda limits made OCR slow (50–115 s → 28–66 s per page). Added the on/off panel,
a generic any-country prompt with a taxes list, service checks with a pop-up, a worker heartbeat, and failing
bills instead of queueing them. On 2026-12-14 the Lambda stack, its bucket, two old ECR repositories and the
pipeline 1/2 code were deleted.
