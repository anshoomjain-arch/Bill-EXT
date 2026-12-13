#!/bin/bash
# Installs the bill-ocr-ec2 worker on the EC2 instance (run through SSM). The container restarts on every boot.
#   bash ec2_worker_setup.sh <bucket holding ec2test/worker.py> <queue url> <image tag in billocrdemo-bench>
set -euo pipefail
SRC=$1; QUEUE=$2; TAG=$3
R=182243447281.dkr.ecr.ap-southeast-2.amazonaws.com
IMG=$R/billocrdemo-bench:$TAG
mkdir -p /opt/billworker && aws s3 cp --quiet s3://$SRC/ec2test/worker.py /opt/billworker/worker.py
aws ecr get-login-password --region ap-southeast-2 | docker login -u AWS --password-stdin $R >/dev/null 2>&1
docker pull -q $IMG >/dev/null
docker rm -f billworker >/dev/null 2>&1 || true
docker run -d --name billworker --restart unless-stopped --network host \
  -e PYTHONPATH=/var/task -e AWS_REGION=ap-southeast-2 -e BEDROCK_REGION=ap-southeast-2 \
  -e QWEN_MODEL_ID=qwen.qwen3-32b-v1:0 -e MAX_PAGES=4 -e QUEUE_URL=$QUEUE \
  -e KNOWN_CUSTOMERS_PARAM=/bill-ocr-ec2/known-customers -e HEARTBEAT_BUCKET=bill-ocr-ec2-bills-${R%%.*} \
  -v /opt/billworker:/w --entrypoint python $IMG /w/worker.py >/dev/null
for i in $(seq 1 30); do docker logs billworker 2>&1 | grep -q "worker ready" && break; sleep 2; done
docker ps --filter name=billworker --format '{{.Names}} {{.Status}}'; docker logs billworker 2>&1 | tail -3
