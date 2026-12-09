"""
Universal bill extraction: any-format supplier bill (PDF) -> header fields, line items, extras, checks.

Moved out of experiments/phase0/phase0.py, where this exact code scored 240/240 header fields and
57/57 line items (PaddleOCR at 200 dpi, OCR given as lines with x/y, RULES_V2, company config).
Shared by that experiment and the Lambda in container/universal/app.py.
"""
import re
import time

MODEL_ID = "qwen.qwen3-32b-v1:0"
MAX_DPI = 200
CATEGORIES = ["electricity", "water", "gas", "telecom", "rent", "goods", "service", "interest", "admin_fee",
              "deposit", "transfer", "correction", "payment", "vat", "other"]


def png_bytes(img):
    import io
    b = io.BytesIO()
    img.save(b, "PNG", optimize=True)
    return b.getvalue()


# ---------------------------------------------------------------- ingest: PDF -> page images
def pages(pdf, max_dpi=None, width=None):
    """PDF path or bytes -> every page rendered at its scan resolution (no blur from resampling), capped."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw
    out = []
    for p in pdfium.PdfDocument(pdf if isinstance(pdf, (bytes, bytearray)) else str(pdf)):
        w_pt = p.get_size()[0]
        scale = 300 / 72                                     # default if the page has no scan in it
        imgs = list(p.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE]))
        if imgs:
            big = max(imgs, key=lambda o: o.get_px_size()[0] * o.get_px_size()[1])
            l, _, r, _ = big.get_bounds()
            scale = big.get_px_size()[0] / (r - l)           # scan pixels per PDF point
        if max_dpi:
            scale = min(scale, max_dpi / 72)
        scale = min(scale, 3000 / w_pt)
        if width:
            scale = width / w_pt                      # cap ~3000 px wide (Textract/Paddle limits, memory)
        out.append(p.render(scale=scale).to_pil().convert("RGB"))
    return out


def ocr_paddle(img, det_max_side=None):
    """det_max_side: find text boxes on a copy scaled to this longest side (saves memory: a full 200 dpi page
    runs out of Lambda's 3008 MB); text is still read from the full-resolution page. None = full size."""
    import numpy as np
    from billocr.ocr import get_engine
    det = dict(text_det_limit_type="max", text_det_limit_side_len=det_max_side) if det_max_side else {}
    rows = []
    for res in get_engine().predict(np.array(img)[:, :, ::-1], **det):     # BGR, like cv2
        for text, score, box in zip(res["rec_texts"], res["rec_scores"], res["rec_boxes"]):
            x1, y1, x2, y2 = (int(v) for v in box)
            rows.append({"text": text, "score": round(float(score), 3), "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return {"rows": rows, "width": img.width}


_onnx = {}
threads_used = {}


def ocr_onnx(img, det_max_side=1280):
    """Same PP-OCRv6 medium models as ocr_paddle, run by ONNX Runtime through RapidOCR (~10x faster on CPU).
    Same output format as ocr_paddle."""
    import numpy as np
    if det_max_side not in _onnx:
        import os
        from rapidocr import LangDet, LangRec, ModelType, OCRVersion, RapidOCR
        # threads = CPUs this process may use (2 on a 3008 MB Lambda). ONNX Runtime's default counts the
        # host's cores, and too many threads on 2 vCPUs made OCR ~6x slower.
        threads = int(os.environ.get("OCR_THREADS", "0")) or (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else -1)
        threads_used[det_max_side] = threads
        _onnx[det_max_side] = RapidOCR(params={
            "EngineConfig.onnxruntime.intra_op_num_threads": threads,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            "EngineConfig.onnxruntime.enable_cpu_mem_arena": True,   # RapidOCR default off: an allocation per crop
            "Global.use_cls": False, "Global.max_side_len": 4000, "Global.log_level": "warning",
            "Det.ocr_version": OCRVersion.PPOCRV6, "Det.model_type": ModelType.MEDIUM, "Det.lang_type": LangDet.EN,
            "Det.limit_type": "max", "Det.limit_side_len": det_max_side,
            "Rec.ocr_version": OCRVersion.PPOCRV6, "Rec.model_type": ModelType.MEDIUM, "Rec.lang_type": LangRec.EN})
    res = _onnx[det_max_side](np.array(img)[:, :, ::-1].copy())          # BGR, like cv2
    ocr_onnx.last = {"elapse": getattr(res, "elapse_list", None), "threads": threads_used.get(det_max_side)}
    rows = []
    for box, text, score in zip(res.boxes if res.boxes is not None else [], res.txts or [], res.scores or []):
        xs, ys = [int(pt[0]) for pt in box], [int(pt[1]) for pt in box]
        rows.append({"text": text, "score": round(float(score), 3), "x1": min(xs), "y1": min(ys),
                     "x2": max(xs), "y2": max(ys)})
    return {"rows": rows, "width": img.width}


def bill_text(ocr_pages):
    """OCR pages -> one text: each page as lines with x/y positions (the best Phase 0 format)."""
    from pipeline2.qwen_extract import ocr_lines
    parts = []
    for i, pg in enumerate(ocr_pages, 1):
        ppc = max(4, round(pg["width"] / 150))               # ~150 character columns per page width
        parts.append(f"===== PAGE {i} =====\n" + ocr_lines(pg["rows"], ytol=ppc * 1.5))
    return "\n\n".join(parts)


def build_prompt(text, rules=None):
    import json
    return ("/no_think\nSchema (JSON):\n" + json.dumps(SCHEMA, indent=1) + "\n\n" + (rules or RULES_V2) +
            "\n\nOCR text:\n" + text)


SCHEMA = {
    "header": {
        "supplier_name": "company that issued the bill (legal entity or trading name as printed)",
        "supplier_vat_no": "supplier tax registration number (VAT / GST / TIN) as printed, without spaces",
        "customer_name": "billed company (Sold To / Tenant / Consumer)",
        "customer_vat_no": "customer tax registration number (VAT / GST / TIN) as printed, without spaces",
        "document_number": "tax invoice number exactly as printed, without spaces",
        "account_number": "customer account number at the supplier (NOT a bank account); null if none",
        "document_date": "invoice/statement/account date, YYYY-MM-DD",
        "billing_month": "month the bill is for, YYYY-MM",
        "due_date": "date by which payment is due (e.g. 'due date', 'pay by', 'pay on or before'), YYYY-MM-DD; a 'payments up to' / 'payments received up to' date is a statement cut-off, NOT a due date; null if no due date is printed",
        "currency": "currency of the amounts as an ISO 4217 code (e.g. USD, EUR, GBP, INR, ZAR), from a printed code or currency symbol; null if not shown",
        "opening_balance": "balance brought forward / opening balance before this period's payments, number; on a balance b/f row with several columns take its final AMOUNT column, not excl-VAT or VAT",
        "arrears": "arrears / overdue amount as printed in the summary, number; null if not printed",
        "current_charges": "this period's charges including VAT, number",
        "amount_excl_vat": "printed total excluding tax (labelled e.g. 'excl. VAT', 'excl. GST', 'subtotal', 'net amount'), number; null if no such total is printed",
        "vat_total": "total tax (VAT / GST / sales tax), number",
        "total_due": "final amount due / closing balance, number",
        "kwh_consumed": "metered consumption for the period (kWh or units), number; null if none",
        "bank_name": "supplier's bank for payment",
        "bank_account_no": "supplier's bank account number, digits only",
        "payment_reference": "reference to quote when paying; null if none",
    },
    "line_items": [{
        "date": "YYYY-MM-DD or null", "description": "row text",
        "category": "one of: " + ", ".join(CATEGORIES),
        "quantity": "units/kWh on the row or null", "amount_excl_vat": "number or null",
        "vat": "number or null", "amount_incl_vat": "number or null (the row's final amount)"}],
    "extra": [{"label": "any other labelled value on the bill", "value": "...", "page": 1}],
}

SYSTEM = ("You extract structured data from the OCR text of a supplier invoice, bill or account statement "
          "(any country, any currency). Use only values that appear in the text: never compute or guess. "
          "Answer with a single JSON object and nothing else.")

RULES = """Rules:
1. Follow the schema exactly. Use null when a value is not printed.
2. Numbers: plain JSON numbers, no thousands separators; a trailing minus ("500.00-") or brackets mean negative.
3. Line items: one per charge/payment/credit row of the transaction table. Do NOT include balance brought
   forward, subtotal, total, or ageing rows. Payments and credits are negative.
4. A tax row (VAT / GST / sales tax) inside the transaction table is a line item with category "vat".
5. The text may span several pages; summary values (totals, due date) can be on any page.
6. Put every other labelled value (meter readings, ageing buckets, approvals, etc.) in "extra"."""

# v2: general rules from the v1 error review (no bill- or customer-specific hints)
RULES_V2 = RULES + """
7. Supplier vs customer: the SUPPLIER issued the bill and is the one to be paid: the letterhead / logo company,
   the entity whose VAT and registration numbers are printed as the issuer, the principal in "on behalf of X",
   and the account holder of the banking details. The CUSTOMER is the addressee: "Tenant", "Sold To",
   "Consumer", "Bill To", or the postal address block the bill is sent to. A "t/a ..." (trading as) after a
   name belongs to that same party.
8. "Signed by" / DocuSign stamps and their dates are approvals, never the document date or due date: put
   them in "extra".
9. billing_month comes from "Statement for", "For the month", or the document date, not from the
   consumption period of one line item.
10. arrears: the summary value labelled Arrears, Arrears/Prepaid, Overdue, or Previous balance outstanding.
11. Never calculate a value. If a total is not printed as such, use null."""


def call_qwen(prompt, client, model_id=MODEL_ID):
    from pipeline2.qwen_extract import parse_json
    t = time.time()
    r = client.converse(modelId=model_id, system=[{"text": SYSTEM}],
                        messages=[{"role": "user", "content": [{"text": prompt}]}],
                        inferenceConfig={"maxTokens": 8000, "temperature": 0})
    text = "".join(c.get("text", "") for c in r["output"]["message"]["content"])
    u = r.get("usage", {})
    usage = {"in": u.get("inputTokens"), "out": u.get("outputTokens"), "seconds": round(time.time() - t, 1),
             "stop": r.get("stopReason")}
    try:
        return parse_json(text), usage
    except Exception as e:                                   # keep the failure visible in the scores
        return {"_error": f"{type(e).__name__}: {e}", "_raw": text[:2000]}, usage


def num(v):
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace(" ", " ")
    neg = s.endswith("-") or (s.startswith("(") and s.endswith(")")) or s.startswith("-")
    s = re.sub(r"[^\d.]", "", s.replace(" ", ""))
    if not s or s.count(".") > 1:
        return None
    return -float(s) if neg else float(s)


def text_key(v):
    if v is None:
        return None
    s = re.sub(r"\(pty\)|pty|ltd|limited|t/a.*", "", str(v).lower())
    return re.sub(r"[^a-z0-9]", "", s) or None


def checks(ans):
    """Arithmetic checks on an answer alone (no ground truth): what the demo would show as badges."""
    h, lines = ans.get("header", {}), ans.get("line_items", [])
    res = {}
    total, opening = num(h.get("total_due")), num(h.get("opening_balance")) or 0.0
    incl = [num(li.get("amount_incl_vat")) if num(li.get("amount_incl_vat")) is not None
            else (num(li.get("amount_excl_vat")) or 0) + (num(li.get("vat")) or 0) for li in lines]
    if total is not None and lines:
        res["opening + lines = total due"] = abs(opening + sum(incl) - total) < 0.05
    arr, cur = num(h.get("arrears")), num(h.get("current_charges"))
    if total is not None and arr is not None and cur is not None:
        res["arrears + current = total due"] = abs(arr + cur - total) < 0.05
    row = [abs(num(li["amount_excl_vat"]) + num(li["vat"]) - num(li["amount_incl_vat"])) < 0.05 for li in lines
           if all(num(li.get(k)) is not None for k in ("amount_excl_vat", "vat", "amount_incl_vat"))]
    if row:
        res["each row: excl + VAT = incl"] = all(row)
    return res


# Company config: the entities whose supplier bills this system processes (the customer on every bill).
# Format "Name|VAT;Name|VAT". Empty = off. Not bill-specific: it names who "we" are, as any AP system does.
def parse_known(spec):
    return [tuple(x.strip().split("|")) for x in (spec or "").split(";") if x.strip()]


def apply_company_config(ans, known, ocr_text=None):
    """Our own entities are the customer on every bill. If the model put one of them in the supplier slot,
    swap supplier and customer. If it named someone else as customer but the bill text names one of ours
    (e.g. it took "Customer Name:" on a bank deposit slip), use ours."""
    h = ans.get("header", {})
    for name, vat in known:
        if (text_key(h.get("supplier_name")) or "").startswith(text_key(name)) and \
                not (text_key(h.get("customer_name")) or "").startswith(text_key(name)):
            h["supplier_name"], h["customer_name"] = h.get("customer_name"), h.get("supplier_name")
        if re.sub(r"\D", "", str(h.get("supplier_vat_no") or "")) == vat:
            h["supplier_vat_no"], h["customer_vat_no"] = h.get("customer_vat_no"), h.get("supplier_vat_no")
    if ocr_text and known:
        ours = [(n, v) for n, v in known if text_key(n) in (text_key(ocr_text) or "")]
        cust = text_key(h.get("customer_name")) or ""
        if ours and not any(cust.startswith(text_key(n)) for n, _ in known):
            h["customer_name"] = ours[0][0]
    return ans
