# Phase 0: any-format supplier bills (results, 2026-12-08)

Goal: read **any** bill layout. Test set: 4 South African tower-site supplier bills (4 suppliers, 4 layouts,
5 pages, all scanned PDFs), kept in git-ignored `samples/New bills/` with hand-made ground truth
(`ground_truth.json`, to be confirmed by the user). Brain: **Qwen3 32B on Bedrock only** (budget).
Textract was planned but is **denied in this AWS account by an organisation SCP**.

Score = per run against ground truth; 12 runs per option (4 bills x 3 runs). Header = 20 fields per bill.

| Option (OCR -> text format) | Prompt | Company config | Header | Line items | Categories |
|---|---|---|---:|---:|---:|
| Paddle 300 dpi -> layout | v1 | off | 209/240 | 57/57 | 52/57 |
| Paddle 200 dpi -> layout | v1 | off | 216/240 | 57/57 | 54/57 |
| Paddle 300 dpi -> lines + x/y | v1 | off | 227/240 | 57/57 | 54/57 |
| Paddle 300 dpi -> lines + x/y | v2 | on | 234/240 | 57/57 | 57/57 |
| Paddle 200 dpi -> layout | v2 | on | 236/240 | 57/57 | 48/57 |
| **Paddle 200 dpi -> lines + x/y** | **v2** | **on** | **240/240** | **57/57** | 52/57 |

- **v2 prompt** = v1 + general rules from the error review (supplier vs customer, DocuSign dates are not
  document dates, billing month source, arrears labels, never calculate). No bill-specific hints.
- **Company config** (`PHASE0_KNOWN_CUSTOMERS="Name|VAT"`): the entities whose bills the system processes.
  If the model puts one of them in the supplier slot, supplier/customer are swapped. Main v1 error was this
  swap (supplier shown only by a logo, which OCR text does not carry).
- Remaining errors: an account number invented from another label; an excl-VAT total computed, not read.
- Arithmetic badge "opening balance + line items = total due" holds on all 4 ground truths.

**Caveats.** 4 bills only, and the v2 rules were written after looking at v1 errors on the same 4 bills,
so expect lower scores on unseen suppliers; test on new bills before claiming accuracy.

**Time.** Qwen3 32B: 2-14 s per bill (1 call, ~4k tokens in, ~1.4k out). PaddleOCR CPU on a 12-thread PC:
~140 s/page at 200 dpi, ~265 s/page at 300 dpi. Current AWS Lambda (pipeline 2, image shrunk to 596 px):
23-107 s/page. 200 dpi on Lambda is **not measured yet** (expect slower than 596 px).

    python experiments/phase0/phase0.py selfcheck
    python experiments/phase0/phase0.py ocr paddle200
    PHASE0_PROMPT=v2 python experiments/phase0/phase0.py extract --runs 3 paddle200-lines
    PHASE0_PROMPT=v2 PHASE0_KNOWN_CUSTOMERS="<name>|<vat>" python experiments/phase0/phase0.py score

## Next: universal pipeline on AWS (stack `bill-ocr-universal`)

The scored code now lives in `universal/extract.py` (this script imports it). Lambda handler:
`container/universal/app.py`. It reads every page of a PDF at up to 200 dpi, makes one Qwen3 32B call,
applies the company config (`KnownCustomers` stack parameter, set in git-ignored `samconfig.toml`) and
runs the checks. If the 900 s limit is near, it stops before the next page and writes an error with the
per-page OCR time, so a too-slow page shows up as an error, not as a job that never finishes.

    aws ecr create-repository --repository-name billocrdemo-universal   # + keep-2 lifecycle, see README
    python scripts/copy_models.py
    sam build --config-env universal && sam deploy --config-env universal

### Lambda result (2026-12-09, stack bill-ocr-universal, 3008 MB)

Full-size 200 dpi detection ran out of memory; detection now runs on a copy capped at 1280 px
(text still read at 200 dpi). After two general fixes from the first Lambda run (company config fills
our name as customer when the bill text names us; opening balance = the amount column of the b/f row):

| Bill | Pages | Header | Line items | Total s | OCR s per page | Qwen s |
|---|---:|---:|---:|---:|---|---:|
| A | 1 | 20/20 | 6/6 | 123 | 117 | 4.3 |
| B | 1 | 20/20 | 2/2 | 81 | 76 | 3.4 |
| C | 2 | 20/20 | 10/10 | 121 | 85 + 30 | 5.8 |
| D | 1 | 20/20 | 1/1 | 51 | 49 | 2.0 |

One run per bill. Same caveat as above: the rules were tuned on these 4 bills.

    python experiments/phase0/lambda_test.py <ApiUrl>
    PHASE0_PROMPT=lambda PHASE0_KNOWN_CUSTOMERS="<name>|<vat>" python experiments/phase0/phase0.py score
