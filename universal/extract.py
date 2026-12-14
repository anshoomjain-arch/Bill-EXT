"""
Universal bill extraction: any-format supplier bill (PDF) -> header fields, taxes, line items, extras, checks.

Moved out of experiments/phase0/phase0.py, where it is scored on the sample bills (PaddleOCR at 200 dpi,
OCR given as lines with x/y, RULES_V2, company config). Shared by that experiment and the bill reader
(container/universal/app.py), which the EC2 worker runs.
"""
import json
import re
import time

MODEL_ID = "qwen.qwen3-32b-v1:0"
MAX_DPI = 200
CATEGORIES = ["goods", "service", "rent", "electricity", "water", "gas", "telecom", "transport", "fee",
              "admin_fee", "interest", "discount", "deposit", "transfer", "correction", "payment", "tax", "other"]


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


# OCR boxes -> text lines (moved from pipeline 2)
def ocr_lines(rows, ytol=6):
    """
    Group OCR boxes into visual lines: '[y=458] (x=6-128) Green Energy Charges | (x=232-252) 0.00 | ...'.
    Both edges are given because amounts are right-aligned: columns line up by the right edge.
    """
    boxes = sorted((r for r in rows if r["text"].strip()), key=lambda r: ((r["y1"] + r["y2"]) / 2, r["x1"]))
    lines, cur, cur_y = [], [], None
    for b in boxes:
        cy = (b["y1"] + b["y2"]) / 2
        if cur and abs(cy - cur_y) > ytol:
            lines.append((cur_y, cur))
            cur = []
        if not cur:
            cur_y = cy
        cur.append(b)
    if cur:
        lines.append((cur_y, cur))
    return "\n".join(f"[y={round(y)}] " + " | ".join(f"(x={b['x1']}-{b['x2']}) {b['text'].strip()}"
                                                      for b in sorted(items, key=lambda b: b["x1"]))
                     for y, items in lines)


NUMBER = re.compile(r"-?[\d,]+(\.\d+)?")


def ocr_layout(rows, px_per_char=4, ytol=6):
    """
    Render the OCR boxes as layout-preserving plain text (like `pdftotext -layout`): each visual line
    becomes one text line, and each piece is placed at the character column of its pixel position.
    Numbers are right-aligned at their right edge, text left-aligned at its left edge, so table
    columns line up vertically and an empty cell shows up as blank space.
    """
    boxes = sorted((r for r in rows if r["text"].strip()), key=lambda r: ((r["y1"] + r["y2"]) / 2, r["x1"]))
    lines, cur, cur_y = [], [], None
    for b in boxes:
        cy = (b["y1"] + b["y2"]) / 2
        if cur and abs(cy - cur_y) > ytol:
            lines.append(cur)
            cur = []
        if not cur:
            cur_y = cy
        cur.append(b)
    if cur:
        lines.append(cur)

    out = []
    for items in lines:
        line = ""
        for b in sorted(items, key=lambda b: b["x1"]):
            t = b["text"].strip()
            col = round(b["x2"] / px_per_char) - len(t) if NUMBER.fullmatch(t) else round(b["x1"] / px_per_char)
            col = max(col, len(line) + 1 if line else 0)      # never overwrite the previous piece
            line = line.ljust(col) + t
        out.append(line.rstrip())
    return "\n".join(out)


def parse_json(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("The model did not return a JSON object")
    return json.loads(text[start:end + 1])


def bill_text(ocr_pages):
    """OCR pages -> one text: each page as lines with x/y positions (the best Phase 0 format)."""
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
    # Key names are kept for the page, CSV and checks; "vat" in a key means any tax (VAT, GST, sales tax, ...).
    "header": {
        "document_type": "kind of document: invoice, tax invoice, receipt, credit note, debit note, statement, utility bill, quotation, purchase order, or other",
        "supplier_name": "party that issued the document and is to be paid (legal or trading name as printed)",
        "supplier_vat_no": "supplier tax registration number as printed (VAT, GST/GSTIN, TIN, ABN, EIN, TRN, etc.), without spaces",
        "customer_name": "party the document is addressed to / billed to",
        "customer_vat_no": "customer tax registration number as printed, without spaces; null if none",
        "document_number": "document number as printed (invoice / receipt / statement / credit note no.), without spaces",
        "account_number": "customer account number at the supplier (NOT a bank account); null if none",
        "document_date": "issue date of the document, YYYY-MM-DD",
        "billing_month": "month the document is for, YYYY-MM (see rule 9)",
        "due_date": "date by which payment is due (e.g. 'due date', 'pay by', 'payable before'), YYYY-MM-DD; a 'payments up to' / 'payments received up to' date is a statement cut-off, NOT a due date; null if no due date is printed",
        "currency": "ISO 4217 code of the amounts, from a printed code or symbol (e.g. EUR, GBP, INR, ZAR, JPY); for an ambiguous symbol like $ use the document's country; null if not shown",
        "opening_balance": "balance brought forward / previous balance before this period, number; on a row with several amount columns take its final total column",
        "arrears": "overdue / past-due amount as printed in the summary, number; null if not printed",
        "current_charges": "this period's charges including tax, number",
        "amount_excl_vat": "printed total before tax (e.g. 'subtotal', 'net amount', 'taxable value', 'excl. VAT/GST/tax'), number; null if not printed",
        "vat_total": "printed total of all taxes, number; null if only separate taxes are printed without a total",
        "total_due": "final amount payable / grand total / closing balance, number",
        "kwh_consumed": "metered consumption for the period (kWh, m3, litres or units), number; null if none",
        "bank_name": "supplier's bank for payment; null if none",
        "bank_account_no": "bank account number the payment goes into (banking details or deposit slip), usually digits only, or an IBAN; NOT the customer's account number at the supplier and NOT a payment reference; null if none",
        "payment_reference": "reference to quote when paying; null if none",
    },
    "taxes": [{
        "type": "tax name as printed, e.g. VAT, GST, CGST, SGST, IGST, HST, PST, QST, sales tax, service tax, excise, levy, withholding tax",
        "rate": "percent as a number, or null", "taxable_amount": "amount the tax is charged on, or null",
        "amount": "tax amount, number"}],
    "line_items": [{
        "date": "YYYY-MM-DD or null", "description": "row text",
        "category": "one of: " + ", ".join(CATEGORIES),
        "quantity": "quantity or units on the row, or null", "amount_excl_vat": "row amount before tax, or null",
        "vat": "tax amount on the row (any tax), or null", "amount_incl_vat": "the row's final amount, or null"}],
    "extra": [{"label": "any other labelled value on the document", "value": "...", "page": 1}],
}

SYSTEM = ("You extract structured data from the OCR text of a financial document such as an invoice, receipt, "
          "bill or account statement, from any country, in any language and currency, with any kind of tax. "
          "Use only values that appear in the text: never compute or guess. "
          "Answer with a single JSON object and nothing else.")

RULES = """Rules:
1. Follow the schema exactly. Use null when a value is not printed.
2. Numbers: plain JSON numbers, no thousands separators; a trailing minus ("500.00-") or brackets mean negative.
3. Line items: one per charge/payment/credit row of the transaction table. Do NOT include balance brought
   forward, subtotal, total, or ageing rows. Payments and credits are negative.
4. A tax row (VAT / GST / sales tax) inside the transaction table is a line item with category "vat".
5. The text may span several pages; summary values (totals, due date) can be on any page.
6. Put every other labelled value (meter readings, ageing buckets, approvals, etc.) in "extra"."""

# v2: generic for any country, language and tax (no document-, country- or customer-specific hints)
RULES_V2 = """Rules:
1. Follow the schema exactly. Use null when a value is not printed. Copy names, numbers and references exactly
   as printed: do not translate or correct them.
2. The document can be from any country and in any language: read its labels in that language.
3. Numbers: plain JSON numbers with "." as the decimal point and no thousands separators. Follow the document's
   own format: "1.234,56" and "1 234,56" are 1234.56, "1,23,456.00" is 123456.00. A trailing minus ("500.00-"),
   "CR" or brackets mean negative.
4. Dates: YYYY-MM-DD. If a date such as 03/04/2026 is ambiguous, follow the document's country and its other
   dates.
5. Line items: one per charge, product, service, payment or credit row of the item / transaction table. Do NOT
   include balance brought forward (e.g. "Balance B/F", "Opening balance"), subtotal, total or ageing rows.
   Payments, credits and discounts are negative. A line of text with no amount that continues the row above
   (a wrapped description) belongs to that row, not a new line item.
6. A tax row (VAT, GST, sales tax or any other tax) inside the item / transaction table, e.g. a row "VAT 150.00",
   is a line item with category "tax", even when the same tax is also in the summary. In addition, list every tax in "taxes" as printed, one entry per tax and rate (e.g. CGST 9%
   and SGST 9% are two entries).
7. Supplier vs customer: the SUPPLIER issued the document and is the one to be paid: the letterhead / logo
   company, the party whose tax and registration numbers are printed as the issuer, the principal in "on behalf
   of X", and the account holder of the banking details. The CUSTOMER is the addressee: "Bill To", "Sold To",
   "Customer", "Buyer", "Tenant", "Consumer", or the address block the document is sent to. A "t/a" (trading as)
   after a name belongs to that same party.
8. Signatures, stamps and approvals (e.g. "Signed by", e-signature envelopes) and their dates go in "extra";
   they are never the document date or due date.
9. billing_month: the month the document is for, as labelled (e.g. "statement for", "invoice for the month of",
   "billing period"), otherwise the month of the document date. Never the consumption, reading or service period
   of one line item.
10. arrears: the summary value labelled e.g. arrears, arrears/prepaid, overdue, past due or previous balance
   outstanding.
11. Summary values (totals, taxes, due date) can be on any page.
12. Put every other labelled value (meter readings, ageing buckets, references, approvals, etc.) in "extra".
13. Never calculate a value or derive it from other values. If it is not printed, use null."""


def call_qwen(prompt, client, model_id=MODEL_ID):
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
