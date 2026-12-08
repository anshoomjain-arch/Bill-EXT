"""
Phase 0: compare three ways of reading any-format supplier bills (PDF), all with Qwen3 32B as the brain.

  paddle        PaddleOCR (PP-OCRv6) on the full-resolution scan (~300 dpi) -> layout text   -> Qwen3 32B
  paddle200     PaddleOCR on the page rendered at 200 dpi                  -> layout text   -> Qwen3 32B
  paddle596     PaddleOCR on the page scaled to 596 px wide (today's AWS pipeline 2 setting) -> layout -> Qwen3 32B
  paddle-lines  same OCR as paddle                                         -> lines + x/y   -> Qwen3 32B
  tdetect / texpense  Textract variants: blocked in this account by an org SCP (kept for later)

    python experiments/phase0/phase0.py selfcheck            # scoring + checks agree with ground truth
    python experiments/phase0/phase0.py ocr [paddle|tdetect|texpense ...]
    python experiments/phase0/phase0.py extract --runs 3 [options ...]
    python experiments/phase0/phase0.py score

Bills and ground truth: samples/New bills/ (git-ignored). Outputs: experiments/phase0/out/ (git-ignored).
AWS: AWS_PROFILE / AWS_REGION from the environment (Bedrock + Textract in ap-southeast-2).
"""
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BILLS = Path(os.environ.get("PHASE0_BILLS", ROOT.parent.parent.parent / "samples" / "New bills"))
if not BILLS.exists():                      # running from the main checkout instead of a worktree
    BILLS = ROOT / "samples" / "New bills"
OUT = Path(__file__).resolve().parent / "out"
OPTIONS = ["paddle", "paddle200", "paddle596", "paddle-lines"]
OCR_OF = {"paddle-lines": "paddle", "paddle200-lines": "paddle200"}            # extraction option -> OCR cache it reuses
MODEL_ID = "qwen.qwen3-32b-v1:0"
REGION = os.environ.get("AWS_REGION", "ap-southeast-2")
CATEGORIES = ["electricity", "water", "rent", "interest", "admin_fee", "deposit", "transfer", "correction",
              "payment", "vat", "other"]


# ---------------------------------------------------------------- ingest: PDF -> page images
def pages(pdf, max_dpi=None, width=None):
    """Every page rendered at the resolution of its largest embedded scan (no blur from resampling)."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw
    out = []
    for p in pdfium.PdfDocument(str(pdf)):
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


def png_bytes(img):
    import io
    b = io.BytesIO()
    img.save(b, "PNG", optimize=True)
    return b.getvalue()


# ---------------------------------------------------------------- OCR options (cached per bill)
def ocr_paddle(img):
    import numpy as np
    from billocr.ocr import get_engine
    rows = []
    for res in get_engine().predict(np.array(img)[:, :, ::-1]):     # BGR, like cv2
        for text, score, box in zip(res["rec_texts"], res["rec_scores"], res["rec_boxes"]):
            x1, y1, x2, y2 = (int(v) for v in box)
            rows.append({"text": text, "score": round(float(score), 3), "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return {"rows": rows, "width": img.width}


def _textract():
    import boto3
    return boto3.client("textract", region_name=REGION)


def _lines_from_blocks(blocks, w, h):
    rows = []
    for b in blocks:
        if b["BlockType"] == "LINE":
            bb = b["Geometry"]["BoundingBox"]
            rows.append({"text": b["Text"], "score": round(b["Confidence"] / 100, 3),
                         "x1": int(bb["Left"] * w), "y1": int(bb["Top"] * h),
                         "x2": int((bb["Left"] + bb["Width"]) * w), "y2": int((bb["Top"] + bb["Height"]) * h)})
    return rows


def ocr_tdetect(img):
    r = _textract().detect_document_text(Document={"Bytes": png_bytes(img)})
    return {"rows": _lines_from_blocks(r["Blocks"], img.width, img.height), "width": img.width}


def ocr_texpense(img):
    r = _textract().analyze_expense(Document={"Bytes": png_bytes(img)})
    doc = r["ExpenseDocuments"][0] if r["ExpenseDocuments"] else {"SummaryFields": [], "LineItemGroups": [], "Blocks": []}
    def field(f):
        return {"type": f.get("Type", {}).get("Text"),
                "label": (f.get("LabelDetection") or {}).get("Text"),
                "value": (f.get("ValueDetection") or {}).get("Text")}
    summary = [field(f) for f in doc.get("SummaryFields", [])]
    items = [[field(f) for f in li.get("LineItemExpenseFields", [])]
             for g in doc.get("LineItemGroups", []) for li in g.get("LineItems", [])]
    return {"rows": _lines_from_blocks(doc.get("Blocks", []), img.width, img.height), "width": img.width,
            "summary": summary, "items": items}


OCR = {"paddle": ocr_paddle, "paddle200": ocr_paddle, "paddle596": ocr_paddle, "tdetect": ocr_tdetect, "texpense": ocr_texpense}
MAX_DPI = {"paddle200": 200}
WIDTH = {"paddle596": 596}


def cmd_ocr(opts):
    OUT.mkdir(exist_ok=True)
    opts = [o for o in opts if o in OCR]
    for pdf in sorted(BILLS.glob("*.pdf")):
        for opt in opts:
            imgs = pages(pdf, MAX_DPI.get(opt), WIDTH.get(opt))
            dest = OUT / f"{opt}__{pdf.stem}.json"
            if dest.exists():
                print("cached", dest.name)
                continue
            t = time.time()
            res = [OCR[opt](im) for im in imgs]
            secs = round(time.time() - t, 1)
            dest.write_text(json.dumps({"pages": res, "seconds": secs,
                                        "sizes": [im.size for im in imgs]}, ensure_ascii=False), encoding="utf-8")
            print(f"{opt:9} {pdf.name[:40]:40} {len(imgs)}p {sum(len(p['rows']) for p in res):4} lines {secs:6.1f}s")


# ---------------------------------------------------------------- prompt + Qwen3 32B
SCHEMA = {
    "header": {
        "supplier_name": "company that issued the bill (legal entity or trading name as printed)",
        "supplier_vat_no": "supplier VAT registration number, digits only",
        "customer_name": "billed company (Sold To / Tenant / Consumer)",
        "customer_vat_no": "customer VAT number, digits only",
        "site_ref": "tower site number: digits after 'BS' (e.g. 'BS 8872' -> '8872'); null if no BS number is printed",
        "document_number": "tax invoice number exactly as printed, without spaces",
        "account_number": "customer account number at the supplier (NOT a bank account); null if none",
        "document_date": "invoice/statement/account date, YYYY-MM-DD",
        "billing_month": "month the bill is for, YYYY-MM",
        "due_date": "ONLY a printed due date / 'pay on or before' date, YYYY-MM-DD; 'payments up to' or 'received up to' are NOT due dates; null if none",
        "opening_balance": "balance brought forward / opening balance before this period's payments, number",
        "arrears": "arrears / overdue amount as printed in the summary, number; null if not printed",
        "current_charges": "this period's charges including VAT, number",
        "amount_excl_vat": "printed total excluding VAT, number; null if no such total is printed",
        "vat_total": "total VAT, number",
        "total_due": "final amount due / closing balance, number",
        "kwh_consumed": "electricity consumption in kWh/units for the period, number; null if none",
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

SYSTEM = ("You extract structured data from the OCR text of a supplier tax invoice / statement (South Africa, "
          "amounts in ZAR). Use only values that appear in the text: never compute or guess. "
          "Answer with a single JSON object and nothing else.")

RULES = """Rules:
1. Follow the schema exactly. Use null when a value is not printed.
2. Numbers: plain JSON numbers, no thousands separators; a trailing minus ("500.00-") or brackets mean negative.
3. Line items: one per charge/payment/credit row of the transaction table. Do NOT include balance brought
   forward, subtotal, total, or ageing rows. Payments and credits are negative.
4. A VAT row inside the transaction table is a line item with category "vat".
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
PROMPT = os.environ.get("PHASE0_PROMPT", "v1")
EXTRACT_DIR = "extract" if PROMPT == "v1" else f"extract_{PROMPT}"


def bill_text(opt, data):
    parts = []
    for i, pg in enumerate(data["pages"], 1):
        from pipeline2.qwen_extract import ocr_layout, ocr_lines
        ppc = max(4, round(pg["width"] / 150))               # ~150 character columns per page width
        body = (ocr_lines(pg["rows"], ytol=ppc * 1.5) if opt.endswith("-lines")
                else ocr_layout(pg["rows"], px_per_char=ppc, ytol=ppc * 1.5))
        parts.append(f"===== PAGE {i} =====\n" + body)
        if opt == "texpense":
            parts.append(f"--- Textract expense fields (page {i}) ---\n" + "\n".join(
                f"{f['type']}: {f['label'] or ''} = {f['value']}" for f in pg["summary"]))
            parts.append(f"--- Textract line items (page {i}) ---\n" + "\n".join(
                " | ".join(f"{f['type']}={f['value']}" for f in it) for it in pg["items"]))
    return "\n\n".join(parts)


def call_qwen(prompt, client):
    from pipeline2.qwen_extract import parse_json
    t = time.time()
    r = client.converse(modelId=MODEL_ID, system=[{"text": SYSTEM}],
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


def cmd_extract(opts, runs):
    import boto3
    client = boto3.client("bedrock-runtime", region_name=REGION)
    jobs = []
    for opt in opts:
        for f in sorted(OUT.glob(f"{OCR_OF.get(opt, opt)}__*.json")):
            data = json.loads(f.read_text(encoding="utf-8"))
            prompt = ("/no_think\nSchema (JSON):\n" + json.dumps(SCHEMA, indent=1) + "\n\n" + (RULES_V2 if PROMPT == "v2" else RULES) +
                      "\n\nOCR text:\n" + bill_text(opt, data))
            for run in range(runs):
                jobs.append((opt, f.stem.split("__", 1)[1], run, prompt))
    def go(j):
        opt, bill, run, prompt = j
        dest = OUT / EXTRACT_DIR / f"{opt}__{bill}__r{run}.json"
        if dest.exists():
            return f"cached {dest.name}"
        ans, usage = call_qwen(prompt, client)
        dest.parent.mkdir(exist_ok=True)
        dest.write_text(json.dumps({"answer": ans, "usage": usage}, ensure_ascii=False, indent=1), encoding="utf-8")
        return f"{opt:9} {bill[:34]:34} r{run} in={usage['in']} out={usage['out']} {usage['seconds']}s {usage['stop']}"
    with ThreadPoolExecutor(4) as ex:
        for line in ex.map(go, jobs):
            print(line, flush=True)


# ---------------------------------------------------------------- normalise, validate, score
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


NUMERIC = {"opening_balance", "arrears", "current_charges", "amount_excl_vat", "vat_total", "total_due", "kwh_consumed"}
ID_FIELDS = {"supplier_vat_no", "customer_vat_no", "site_ref", "document_number", "account_number",
             "bank_account_no", "payment_reference"}


def same(field, got, want):
    if want is None:
        return got in (None, "", [])
    if isinstance(want, list):
        return any(same(field, got, w) for w in want)
    if field in NUMERIC:
        g = num(got)
        return g is not None and abs(g - float(want)) < 0.011
    if field in ID_FIELDS:
        return re.sub(r"[\s\-/]", "", str(got or "")).upper() == re.sub(r"[\s\-/]", "", str(want)).upper()
    if field in {"document_date", "due_date", "billing_month"}:
        return str(got or "").strip()[:len(want)] == want
    return text_key(got) == text_key(want)


def line_amounts(li):
    return {round(a, 2) for a in (num(li.get(k)) for k in ("amount_excl_vat", "vat", "amount_incl_vat")) if a is not None}


def score_lines(pred, gt):
    left = list(pred)
    matched = cat_ok = 0
    for g in gt:
        want = {round(a, 2) for a in g["amounts"]}
        hit = next((p for p in left if line_amounts(p) & want), None)
        if hit:
            left.remove(hit)
            matched += 1
            cats = g["category"] if isinstance(g["category"], list) else [g["category"]]
            cat_ok += str(hit.get("category", "")).lower() in cats
    return matched, cat_ok, len(left)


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
KNOWN_CUSTOMERS = [tuple(x.split("|")) for x in os.environ.get("PHASE0_KNOWN_CUSTOMERS", "").split(";") if x]


def apply_company_config(ans):
    """If the model put one of our own entities in the supplier slot, swap supplier and customer."""
    h = ans.get("header", {})
    for name, vat in KNOWN_CUSTOMERS:
        if (text_key(h.get("supplier_name")) or "").startswith(text_key(name)) and \
                not (text_key(h.get("customer_name")) or "").startswith(text_key(name)):
            h["supplier_name"], h["customer_name"] = h.get("customer_name"), h.get("supplier_name")
        if re.sub(r"\D", "", str(h.get("supplier_vat_no") or "")) == vat:
            h["supplier_vat_no"], h["customer_vat_no"] = h.get("customer_vat_no"), h.get("supplier_vat_no")
    return ans


def gt_as_answer(g):
    """Ground truth shaped like a model answer, for the self-check."""
    h = {k: (v[0] if isinstance(v, list) else v) for k, v in g["header"].items()}
    lines = [{"amount_incl_vat": li["amounts"][-1]} for li in g["line_items"]]
    return {"header": h, "line_items": lines}


def load_gt():
    return {k: v for k, v in json.loads((BILLS / "ground_truth.json").read_text(encoding="utf-8")).items()
            if not k.startswith("_")}


def cmd_selfcheck():
    for bill, g in load_gt().items():
        a = gt_as_answer(g)
        hs = [f for f, w in g["header"].items() if not same(f, a["header"][f], w)]
        assert not hs, (bill, hs)
        m, _, extra = score_lines(a["line_items"], g["line_items"])
        assert m == len(g["line_items"]) and extra == 0, bill
        c = checks(a)
        assert c and all(c.values()), (bill, c)
        print(f"ok  {bill[:40]:40} checks: {c}")
    assert num("500.00-") == -500 and num("4 678.93") == 4678.93 and num("(1,438.74)") == -1438.74
    assert same("supplier_name", "ACME SUPPLIES (PTY) LTD", "Acme Supplies (Pty) Ltd")
    assert same("document_number", "INV12 - 3456", "INV12-3456")
    print("selfcheck passed")


def cmd_score():
    gt = load_gt()
    rows = {}
    for f in sorted((OUT / EXTRACT_DIR).glob("*.json")):
        opt, bill_stem, run = f.stem.split("__")
        bill = bill_stem + ".pdf"
        d = json.loads(f.read_text(encoding="utf-8"))
        a, g = apply_company_config(d["answer"]), gt[bill]
        if "_error" in a:
            rows.setdefault(opt, []).append({"bill": bill, "run": run, "error": a["_error"], "usage": d["usage"]})
            continue
        h = a.get("header", {})
        wrong = [(k, h.get(k), w) for k, w in g["header"].items() if not same(k, h.get(k), w)]
        m, cat, extra = score_lines(a.get("line_items", []), g["line_items"])
        rows.setdefault(opt, []).append({
            "bill": bill, "run": run, "header_ok": len(g["header"]) - len(wrong), "header_n": len(g["header"]),
            "lines_ok": m, "lines_n": len(g["line_items"]), "cat_ok": cat, "lines_extra": extra,
            "checks": checks(a), "wrong": wrong, "usage": d["usage"]})
    report = {"by_option": {}, "rows": rows}
    for opt, rs in rows.items():
        good = [r for r in rs if "error" not in r]
        ocr_s = sum(json.loads((OUT / f"{OCR_OF.get(opt, opt)}__{b.removesuffix('.pdf')}.json").read_text(encoding="utf-8"))["seconds"]
                    for b in gt)
        s = {"runs": len(rs), "errors": len(rs) - len(good),
             "header": f"{sum(r['header_ok'] for r in good)}/{sum(r['header_n'] for r in good)}",
             "lines": f"{sum(r['lines_ok'] for r in good)}/{sum(r['lines_n'] for r in good)}",
             "categories": f"{sum(r['cat_ok'] for r in good)}/{sum(r['lines_ok'] for r in good)}",
             "extra_lines": sum(r["lines_extra"] for r in good),
             "checks_passed": f"{sum(sum(r['checks'].values()) for r in good)}/{sum(len(r['checks']) for r in good)}",
             "tokens_in_avg": round(sum(r["usage"]["in"] or 0 for r in rs) / len(rs)),
             "tokens_out_avg": round(sum(r["usage"]["out"] or 0 for r in rs) / len(rs)),
             "qwen_s_avg": round(sum(r["usage"]["seconds"] for r in rs) / len(rs), 1),
             "ocr_s_all_bills": round(ocr_s, 1)}
        report["by_option"][opt] = s
        print(f"\n== {opt}: " + " | ".join(f"{k} {v}" for k, v in s.items()))
        for r in good:
            print(f"   {r['bill'][:34]:34} {r['run']} header {r['header_ok']}/{r['header_n']} lines "
                  f"{r['lines_ok']}/{r['lines_n']} cat {r['cat_ok']} extra {r['lines_extra']} checks "
                  f"{sum(r['checks'].values())}/{len(r['checks'])}")
            for w in r["wrong"]:
                print(f"      x {w[0]}: got {w[1]!r} want {w[2]!r}")
        for r in rs:
            if "error" in r:
                print(f"   {r['bill'][:34]:34} {r['run']} ERROR {r['error']}")
    (OUT / f"report_{PROMPT}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    args = sys.argv[1:]
    cmd = args.pop(0) if args else "selfcheck"
    runs = 3
    if "--runs" in args:
        i = args.index("--runs"); runs = int(args[i + 1]); del args[i:i + 2]
    opts = args or OPTIONS
    if cmd == "selfcheck":
        cmd_selfcheck()
    elif cmd == "score":
        cmd_score()
    elif cmd == "ocr":
        cmd_ocr(opts)
    elif cmd == "extract":
        cmd_extract(opts, runs)
    else:
        sys.exit(__doc__)
