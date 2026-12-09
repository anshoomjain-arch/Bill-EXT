import json, sys, time, requests

API = "https://k8tuyvbyy5.execute-api.ap-southeast-2.amazonaws.com"

# 1. create job
job = requests.post(f"{API}/jobs", json={"content_type": "application/pdf"}).json()

# 2. upload the PDF to S3 with the returned form
up = job["upload"]
requests.post(up["url"], data=up["fields"], files={"file": open(sys.argv[1], "rb")})

# 3. poll until done
while True:
    time.sleep(10)
    res = requests.get(f"{API}/jobs/{job['job_id']}").json()
    if res["status"] != "processing":
        break

print(json.dumps(res, indent=2))
