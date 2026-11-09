// Base URLs of the HTTP APIs (ApiUrl outputs of the SAM stacks). Filled in by scripts/deploy_web.py.
// BILL_API_URL: pipeline 1 (rules). Empty = same origin (local mock server).
// BILL_QWEN_API_URL: pipeline 2 (Qwen). Empty = pipeline 2 not shown.
// BILL_LOCAL_API_URL: pipeline 3 (self-hosted LLM). Empty = pipeline 3 not shown.
// BILL_SURYA_API_URL: pipeline 4 (Surya OCR + self-hosted LLM). Empty = pipeline 4 not shown.
window.BILL_API_URL = "";
window.BILL_QWEN_API_URL = "";
window.BILL_LOCAL_API_URL = "";
window.BILL_SURYA_API_URL = "";
