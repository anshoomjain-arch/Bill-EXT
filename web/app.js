// Universal pipeline: POST /jobs -> presigned S3 POST upload of the PDF -> poll GET /jobs/{id} until done/error.
// The server reads every page; nothing is converted in the browser.
(function () {
  "use strict";

  const API = (window.BILL_API_URL || "").replace(/\/+$/, "");
  const POLL_MS = window.BILL_POLL_MS || 5000;
  const GIVE_UP_MS = 20 * 60 * 1000;          // a bill gets 15 min; the API reports a stopped reader after 16
  const HEALTH_FIRST_MS = window.BILL_HEALTH_FIRST_MS || 60 * 1000;   // first service check after upload
  const HEALTH_EVERY_MS = window.BILL_HEALTH_EVERY_MS || 30 * 1000;   // then this often until the result
  const MAX_BYTES = 10 * 1024 * 1024;
  const LABELS = {
    document_type: "Document type", supplier_name: "Supplier", supplier_vat_no: "Supplier tax no.", customer_name: "Customer",
    customer_vat_no: "Customer tax no.", document_number: "Invoice / document no.",
    account_number: "Account no.", document_date: "Document date", billing_month: "Billing month",
    due_date: "Due date", currency: "Currency", opening_balance: "Opening balance", arrears: "Arrears",
    current_charges: "Current charges", amount_excl_vat: "Total excl. tax", vat_total: "Tax total",
    total_due: "Total due", kwh_consumed: "kWh consumed", bank_name: "Bank", bank_account_no: "Bank account no.",
    payment_reference: "Payment reference",
  };
  const MONEY = new Set(["opening_balance", "arrears", "current_charges", "amount_excl_vat", "vat_total", "total_due"]);

  const $ = (id) => document.getElementById(id);
  const form = $("upload-form"), fileInput = $("file"), submit = $("submit"), results = $("results");
  let last = null;                            // last successful result, for the downloads

  function setStatus(text, { busy = false, error = false } = {}) {
    const el = $("status");
    el.className = error ? "error" : "";
    el.textContent = "";
    if (busy) {
      const s = document.createElement("span");
      s.className = "spinner";
      s.setAttribute("aria-hidden", "true");
      el.appendChild(s);
    }
    el.appendChild(document.createTextNode(text));
  }

  const isPdf = (f) => f.type === "application/pdf" || /\.pdf$/i.test(f.name);

  fileInput.addEventListener("change", () => {
    const f = fileInput.files[0];
    submit.disabled = true;
    if (!f) return;
    $("file-label").textContent = f.name;
    if (!isPdf(f)) return setStatus("Please choose a PDF file.", { error: true });
    if (f.size > MAX_BYTES) return setStatus("The PDF is larger than 10 MB.", { error: true });
    submit.disabled = false;
    setStatus("");
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = fileInput.files[0];
    if (!f || !isPdf(f)) return;
    submit.disabled = fileInput.disabled = true;
    results.hidden = true;
    let timer = null;
    try {
      setStatus("Starting…", { busy: true });
      const job = await call("POST", "/jobs", { content_type: "application/pdf" });
      setStatus("Uploading…", { busy: true });
      const fd = new FormData();
      Object.entries(job.upload.fields).forEach(([k, v]) => fd.append(k, v));
      fd.append("file", new File([f], f.name, { type: "application/pdf" }));   // must be the last field for S3
      const up = await fetch(job.upload.url, { method: "POST", body: fd });
      if (!up.ok) throw new Error(`Upload failed (${up.status})`);

      const started = Date.now();
      const tick = () => {
        const s = Math.round((Date.now() - started) / 1000);
        setStatus(`Reading the bill… ${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")} ` +
                  "(about 1–2 minutes per page; you can leave this page open)", { busy: true });
      };
      tick();
      timer = setInterval(tick, 1000);
      health.watch(job.job_id);
      const out = await poll(job.job_id);
      if (out.status === "error") throw new Error(`Could not read the bill: ${out.error}`);
      setStatus(`Done in ${out.seconds != null ? Math.round(out.seconds) + " s" : "a moment"}.`);
      last = out.result;
      render(out.result);
    } catch (err) {
      setStatus(err.message || String(err), { error: true });
    } finally {
      health.stop();
      $("notice").hidden = true;
      clearInterval(timer);
      fileInput.disabled = false;
      submit.disabled = !fileInput.files[0];
    }
  });

  async function call(method, path, body) {
    const r = await fetch(API + path, {
      method,
      headers: body ? { "Content-Type": "application/json" } : {},
      body: body ? JSON.stringify(body) : undefined,
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw Object.assign(new Error(data.error || `Request failed (${r.status})`), { status: r.status });
    return data;
  }

  // EC2 reader on/off panel (hidden until the API answers).
  async function worker(action) {
    try {
      const w = await call(action ? "POST" : "GET", action ? "/worker/" + action : "/worker");
      $("worker").hidden = false;
      $("worker-state").textContent = w.state;
      $("worker-start").disabled = w.state !== "stopped";
      $("worker-stop").disabled = w.state !== "running";
      // AWS reports the new state a moment late, so re-check after a click too
      if (action || w.state === "pending" || w.state === "stopping") setTimeout(() => worker(), 5000);
    } catch (err) {
      if (action) $("worker-state").textContent = err.message;
    }
  }
  $("worker-start").addEventListener("click", () => worker("start"));
  $("worker-stop").addEventListener("click", () => worker("stop"));
  worker();

  // Service checks while a bill is read: 1 min after upload, then every 30 s. When all is well only a small notice
  // shows. A confirmed problem fails the job (POST /jobs/{id}/fail: the bill is dropped, not kept waiting in the
  // queue) and opens a pop-up naming it.
  const health = (() => {
    const dlg = $("health");
    let timers = [], seen = "", noticed = false;
    const notice = (text) => { $("notice").textContent = text; $("notice").hidden = false; };
    const close = () => { if (dlg.open) dlg.close(); };
    async function check(jobId) {
      let w;
      try {
        w = await call("GET", `/worker?job=${jobId}`);
      } catch (err) {
        return;                               // a dropped check is not a problem; the next one runs in 30 s
      }
      const problems = w.problems || [];
      const key = problems.join("|");
      // EC2 off is certain; other problems must show twice in a row (queue counters lag)
      const ec2Off = w.state === "stopped" || w.state === "stopping";
      if (!problems.length) {
        seen = "";
        if (!noticed) {
          noticed = true;
          notice("Please wait, the bill is being processed. All services are running.");
        }
      } else if (ec2Off || key === seen) {
        try {
          await call("POST", `/jobs/${jobId}/fail`, { error: problems.join("; ") });
        } catch (err) {
          if (err.status !== 409) { seen = key; return; }   // 409: it has a result already; else retry next check
        }
        stop();                               // the job is over: the poll picks up the error result
        $("notice").hidden = true;
        $("health-note").textContent = "This bill was stopped and will not be read. Fix the problem, then upload it again.";
        const ul = $("health-problems");
        ul.textContent = "";
        problems.forEach((p) => { const li = document.createElement("li"); li.textContent = p; ul.appendChild(li); });
        $("health-start").hidden = !ec2Off;
        $("health-start").disabled = w.state !== "stopped";
        if (!dlg.open) dlg.showModal();
      }
      seen = key;
    }
    $("health-close").addEventListener("click", close);
    $("health-start").addEventListener("click", () => {
      worker("start");
      $("health-start").disabled = true;
      $("health-note").textContent = "Turning on. Upload the bill again once the reader shows \"running\".";
    });
    function stop() { timers.forEach(clearTimeout); timers.forEach(clearInterval); timers = []; }
    function watch(jobId) {
      stop();
      close();
      seen = "";
      noticed = false;
      $("notice").hidden = true;
      timers.push(setTimeout(() => {
        check(jobId);
        timers.push(setInterval(() => check(jobId), HEALTH_EVERY_MS));
      }, HEALTH_FIRST_MS));
    }
    return { watch, stop };
  })();

  async function poll(jobId) {
    const started = Date.now();
    let misses = 0;
    while (Date.now() - started < GIVE_UP_MS) {
      await new Promise((r) => setTimeout(r, POLL_MS));
      let out;
      try {
        out = await call("GET", `/jobs/${jobId}`);
        misses = 0;
      } catch (err) {                         // one dropped request on flaky Wi-Fi must not lose the job
        if (++misses >= 5) throw err;
        continue;
      }
      if (out.status !== "processing") return out;
    }
    throw new Error("Timed out waiting for the result. Please try again.");
  }

  // ---------------------------------------------------------------- rendering
  const empty = (v) => v === null || v === undefined || v === "";
  const money = (v) => {
    const n = typeof v === "number" ? v : Number(String(v).replace(/[\s,]/g, ""));
    return Number.isFinite(n) ? n.toLocaleString("en-US", {   // same style as the bills: 92,295.11
       minimumFractionDigits: 2, maximumFractionDigits: 2 }) : String(v);
  };

  function cell(tr, v, cls) {
    const td = tr.insertCell();
    if (empty(v)) { td.textContent = "—"; td.className = "empty"; } else { td.textContent = v; if (cls) td.className = cls; }
  }

  function fill(id, rows) {
    const tb = document.querySelector(`#${id} tbody`);
    tb.textContent = "";
    if (!rows.length) { const tr = tb.insertRow(); cell(tr, null); return; }
    rows.forEach((cols) => { const tr = tb.insertRow(); cols.forEach(([v, cls]) => cell(tr, v, cls)); });
  }

  function render(r) {
    const h = r.header || {};
    fill("header", Object.keys(LABELS).map((k) =>
      [[LABELS[k]], [empty(h[k]) ? null : MONEY.has(k) ? money(h[k]) : String(h[k]), MONEY.has(k) ? "num" : ""]]));
    fill("lines", (r.line_items || []).map((li) => [[li.date], [li.description], [li.category], [li.quantity],
      ...["amount_excl_vat", "vat", "amount_incl_vat"].map((k) => [empty(li[k]) ? null : money(li[k]), "num"])]));
    fill("taxes", (r.taxes || []).map((t) => [[t.type], [empty(t.rate) ? null : String(t.rate), "num"],
      ...["taxable_amount", "amount"].map((k) => [empty(t[k]) ? null : money(t[k]), "num"])]));
    fill("extra", (r.extra || []).map((x) => [[x.label], [empty(x.value) ? null : String(x.value)], [x.page]]));

    const ul = $("checks");
    ul.textContent = "";
    const checks = Object.entries(r.checks || {});
    if (!checks.length) {
      const li = document.createElement("li");
      li.textContent = "Not enough totals on the bill to check.";
      ul.appendChild(li);
    }
    checks.forEach(([name, ok]) => {
      const li = document.createElement("li");
      li.className = ok ? "pass" : "review";
      li.textContent = `${ok ? "✓" : "✗ check by hand:"} ${name}`;
      ul.appendChild(li);
    });

    const t = r.timings || {}, u = r.llm || {};
    const ocr = (t.ocr_s_per_page || []).reduce((a, b) => a + b, 0);
    const stats = [["Pages", (r.pages || []).length], ["Line items", (r.line_items || []).length],
      ["OCR time", `${ocr.toFixed(0)} s`], ["Model time", t.qwen_s != null ? `${t.qwen_s} s` : "—"],
      ["Model", u.model || "—"], ["Tokens in / out", `${u.input_tokens ?? "—"} / ${u.output_tokens ?? "—"}`]];
    const dl = $("stats");
    dl.textContent = "";
    stats.forEach(([k, v]) => {
      const d = document.createElement("div"), dt = document.createElement("dt"), dd = document.createElement("dd");
      dt.textContent = k; dd.textContent = v; d.append(dt, dd); dl.appendChild(d);
    });
    $("ocr-text").textContent = r.ocr_text || "";
    $("ocr").hidden = !r.ocr_text;
    results.hidden = false;
  }

  function download(name, type, text) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], { type }));
    a.download = name;
    a.click();
    URL.revokeObjectURL(a.href);
  }

  $("download-json").addEventListener("click", () => {
    if (last) download("bill.json", "application/json", JSON.stringify(last, null, 2));
  });

  $("download-csv").addEventListener("click", () => {
    if (!last) return;
    const q = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const rows = [["Section", "Field", "Value"]];
    Object.keys(LABELS).forEach((k) => rows.push(["Bill details", LABELS[k], (last.header || {})[k]]));
    (last.line_items || []).forEach((li, i) => rows.push(["Line items", `Line ${i + 1}`,
      [li.date, li.description, li.category, li.quantity, li.amount_excl_vat, li.vat, li.amount_incl_vat]
        .map((v) => v ?? "").join(" | ")]));
    (last.taxes || []).forEach((t) => rows.push(["Taxes", t.type,
      [t.rate, t.taxable_amount, t.amount].map((v) => v ?? "").join(" | ")]));
    (last.extra || []).forEach((x) => rows.push(["Other values", x.label, x.value]));
    download("bill.csv", "text/csv", "﻿" + rows.map((r) => r.map(q).join(",")).join("\r\n"));
  });
})();
