#!/bin/bash
# Runs on the EC2 bench instance (template-ec2.yaml) through SSM. Times the same images the Lambda runs:
#   bash ec2_bench.sh <bucket> <paddle image tag in billocrdemo-universal>
# Copies both images into billocrdemo-bench (no lifecycle) so they are kept.
set -euo pipefail
BUCKET=$1; PADDLE_TAG=$2
R=182243447281.dkr.ecr.ap-southeast-2.amazonaws.com
aws ecr get-login-password --region ap-southeast-2 | docker login -u AWS --password-stdin $R >/dev/null
ONNX=$R/billocrdemo-universal:universalfunction-77dc5673213e-v1
PADDLE=$R/billocrdemo-universal:$PADDLE_TAG
for pair in "$ONNX onnx-77dc" "$PADDLE paddle-$PADDLE_TAG"; do
  set -- $pair; docker pull -q $1 >/dev/null; docker tag $1 $R/billocrdemo-bench:$2; docker push -q $R/billocrdemo-bench:$2 >/dev/null
done
echo "images kept in billocrdemo-bench: onnx-77dc paddle-$PADDLE_TAG"
mkdir -p /bench && for b in A B C D; do aws s3 cp --quiet s3://$BUCKET/ec2test/bills/$b.pdf /bench/$b.pdf; done
cat > /bench/run.py <<'PY'
import base64, glob, json, sys, time
import app
def b64(f): return base64.b64encode(open(f, "rb").read()).decode()
for f in sorted(glob.glob("/in/*.pdf")) + ["/in/D.pdf"]:          # D twice: second run is warm
    r = app.handler({"pdf_b64": b64(f)})
    h = r.get("header", {})
    print(json.dumps({"bill": f[4:5], "timings": r.get("timings"), "total_due": h.get("total_due"),
                      "due_date": h.get("due_date"), "currency": h.get("currency"), "error": r.get("error")}))
if sys.argv[1:] == ["diagnose"]:
    print(json.dumps(app.handler({"diagnose": True, "pdf_b64": b64("/in/D.pdf")})))
PY
ENVS="-e PYTHONPATH=/var/task -e QWEN_MODEL_ID=qwen.qwen3-32b-v1:0 -e BEDROCK_REGION=ap-southeast-2 -e AWS_REGION=ap-southeast-2 -e MAX_PAGES=4"
echo "== CPU: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) | avx512: $(grep -c avx512f /proc/cpuinfo) cores"
echo "== ONNX (image 77dc)"
docker run --rm --network host $ENVS -v /bench:/in --entrypoint python $ONNX /in/run.py diagnose
echo "== PADDLE (image $PADDLE_TAG)"
docker run --rm --network host $ENVS -v /bench:/in --entrypoint python $PADDLE /in/run.py
