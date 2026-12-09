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
from universal.extract import (CATEGORIES, MODEL_ID, RULES, RULES_V2, SCHEMA, SYSTEM, apply_company_config,  # noqa: E402
                               call_qwen, checks, num, ocr_onnx, ocr_paddle, pages, parse_known, png_bytes, text_key)
KNOWN_CUSTOMERS = parse_known(os.environ.get("PHASE0_KNOWN_CUSTOMERS"))
BILLS = Path(os.environ.get("PHASE0_BILLS", ROOT.parent.parent.parent / "samples" / "New bills"))
if not BILLS.exists():                      # running from the main checkout instead of a worktree
    BILLS = ROOT / "samples" / "New bills"
OUT = Path(__file__).resolve().parent / "out"
OPTIONS = ["paddle", "paddle200", "paddle596", "paddle-lines"]
OCR_OF = {"paddle-lines": "paddle", "paddle200-lines": "paddle200", "onnx200-lines": "onnx200"}            # extraction option -> OCR cache it reuses
REGION = os.environ.get("AWS_REGION", "ap-southeast-2")



# ---------------------------------------------------------------- OCR options (cached per bill)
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


OCR = {"onnx200": ocr_onnx, "paddle": ocr_paddle, "paddle200": ocr_paddle, "paddle596": ocr_paddle, "tdetect": ocr_tdetect, "texpense": ocr_texpense}
MAX_DPI = {"paddle200": 200, "onnx200": 200}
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


def cmd_extract(opts, runs):
    import boto3
    client = boto3.client("bedrock-runtime", region_name=REGION)
    jobs = []
    for opt in opts:
        for f in sorted(OUT.glob(f"{OCR_OF.get(opt, opt)}__*.json")):
            data = json.loads(f.read_text(encoding="utf-8"))
            prompt = ("/no_think\nSchema (JSON):\n" + json.dumps(SCHEMA, indent=1) + "\n\n" + (RULES if PROMPT == "v1" else RULES_V2) +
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
        ocr = json.loads((OUT / f"{OCR_OF.get(opt, opt)}__{bill_stem}.json").read_text(encoding="utf-8"))
        text = d["answer"].get("ocr_text") or " ".join(r["text"] for pg in ocr["pages"] for r in pg["rows"])
        a, g = apply_company_config(d["answer"], KNOWN_CUSTOMERS, text), gt[bill]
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
