// Upload flow per pipeline: POST /jobs -> presigned S3 POST upload -> poll GET /jobs/{id} until done/error.
// With BILL_QWEN_API_URL and/or BILL_LOCAL_API_URL set, the same file goes to every configured
// pipeline and the results are compared side by side.
(function () {
  "use strict";

  const strip = (u) => (u || "").replace(/\/+$/, "");
  const PIPES = [
    { key: "rules", label: "Rules (pipeline 1)", short: "Rules", api: strip(window.BILL_API_URL), on: true },
    { key: "qwen", label: "Qwen (pipeline 2)", short: "Qwen", api: strip(window.BILL_QWEN_API_URL),
      on: Boolean(window.BILL_QWEN_API_URL), llm: "llm" },
    { key: "surya", label: "Surya 2× + rules + Qwen 4B + validators (pipeline 4)", short: "Hybrid", api: strip(window.BILL_SURYA_API_URL),
      on: Boolean(window.BILL_SURYA_API_URL), llm: "llm4" },
  ].filter((p) => p.on);
  const DUAL = PIPES.length > 1;              // compare mode (two or three pipelines)
  const POLL_MS = window.BILL_POLL_MS || 5000;
  const GIVE_UP_MS = 20 * 60 * 1000;          // OCR Lambda timeout is 15 min
  const MAX_BYTES = 10 * 1024 * 1024;
  const PDF_DPI = 200;                        // PDF page -> PNG resolution; pipeline 1 scales to 596 px anyway
  const PDF_MAX_PX = 4000;                    // cap for oversized pages (posters, A0 scans)
  const TEXT_FIELDS = new Set(["Account Number", "Meter Number", "Mobile Number"]);

  const $ = (id) => document.getElementById(id);
  const form = $("upload-form"), fileInput = $("file"), submit = $("submit");
  const preview = $("preview"), results = $("results");
  let state = {};                             // pipeline key -> {status, result | error, seconds}
  let toSend = null;                          // what gets uploaded: the chosen image, or page 1 of a PDF as PNG

  function setStatus(el, text, { busy = false, error = false } = {}) {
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

  // Every pipeline reads images only, so a PDF is turned into a PNG of its first page here, before upload.
  async function pdfToPng(f) {
    const pdfjs = await import("./vendor/pdfjs/pdf.min.js");
    pdfjs.GlobalWorkerOptions.workerSrc = "vendor/pdfjs/pdf.worker.min.js";
    const task = pdfjs.getDocument({ data: new Uint8Array(await f.arrayBuffer()) });
    try {
      const doc = await task.promise;
      const page = await doc.getPage(1);
      const base = page.getViewport({ scale: 1 });            // 1 unit = 1/72 inch
      const vp = page.getViewport({ scale: Math.min(PDF_DPI / 72, PDF_MAX_PX / Math.max(base.width, base.height)) });
      const canvas = document.createElement("canvas");
      canvas.width = Math.ceil(vp.width);
      canvas.height = Math.ceil(vp.height);
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#fff";                                 // transparent PDFs would export black-on-transparent
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      await page.render({ canvasContext: ctx, viewport: vp }).promise;
      const blob = await new Promise((ok, fail) =>
        canvas.toBlob((b) => (b ? ok(b) : fail(new Error("could not export the page"))), "image/png"));
      const name = f.name.replace(/\.pdf$/i, "") + "-page1.png";
      return { file: new File([blob], name, { type: "image/png" }), pages: doc.numPages };
    } finally {
      task.destroy();                                         // frees the worker; v6 documents have no destroy()
    }
  }

  fileInput.addEventListener("change", async () => {
    const f = fileInput.files[0];
    submit.disabled = true;
    preview.hidden = true;
    toSend = null;
    if (!f) return;
    $("file-label").textContent = f.name;
    let img = f, note = "";
    if (f.type === "application/pdf" || /\.pdf$/i.test(f.name)) {
      setStatus($("status"), "Converting page 1 of the PDF to an image…", { busy: true });
      try {
        const out = await pdfToPng(f);
        img = out.file;
        note = out.pages > 1 ? `Using page 1 of ${out.pages} of the PDF.` : "PDF converted to an image.";
      } catch (err) {
        if (fileInput.files[0] === f) setStatus($("status"), `Could not read the PDF: ${err.message || err}`, { error: true });
        return;
      }
      if (fileInput.files[0] !== f) return;                   // another file was chosen meanwhile
    } else if (!["image/png", "image/jpeg"].includes(f.type)) {
      return setStatus($("status"), "Please choose a PNG, JPEG or PDF file.", { error: true });
    }
    if (img.size > MAX_BYTES) return setStatus($("status"), "The image is larger than 10 MB.", { error: true });
    toSend = img;
    preview.src = URL.createObjectURL(img);
    preview.hidden = false;
    submit.disabled = false;
    setStatus($("status"), note);
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = toSend;
    if (!f) return;
    submit.disabled = true;
    fileInput.disabled = true;
    results.hidden = true;
    state = {};
    setStatus($("status"), "");
    $("pipelines").hidden = !DUAL;
    ["rules", "qwen", "surya"].forEach((k) => { $(`pipe-${k}`).hidden = !PIPES.some((p) => p.key === k); });
    await Promise.all(PIPES.map((p) => run(p.api, f, DUAL ? $(`status-${p.key}`) : $("status"))
      .then((r) => { state[p.key] = r; render(); })));
    fileInput.disabled = false;
    submit.disabled = !toSend;
  });

  // one pipeline: never throws, returns {status: "done"|"error", ...}
  async function run(api, f, el) {
    let timer = null;
    try {
      setStatus(el, "Starting…", { busy: true });
      const job = await call(api, "POST", "/jobs", { content_type: f.type });

      setStatus(el, "Uploading…", { busy: true });
      const fd = new FormData();
      Object.entries(job.upload.fields).forEach(([k, v]) => fd.append(k, v));
      fd.append("file", f);                     // must be the last field for S3
      const up = await fetch(job.upload.url, { method: "POST", body: fd });
      if (!up.ok) throw new Error(`Upload failed (${up.status})`);

      const started = Date.now();
      const tick = () => {
        const s = Math.round((Date.now() - started) / 1000);
        setStatus(el, `Reading the bill… ${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")} ` +
                      "(usually about 5 minutes — you can leave this page open)", { busy: true });
      };
      tick();
      timer = setInterval(tick, 1000);
      const out = await poll(api, job.job_id);
      clearInterval(timer);
      if (out.status === "error") throw new Error(`Could not process the bill: ${out.error}`);
      setStatus(el, `Done in ${out.seconds != null ? Math.round(out.seconds) + " s" : "a moment"}.`);
      return out;
    } catch (err) {
      clearInterval(timer);
      setStatus(el, err.message || String(err), { error: true });
      return { status: "error", error: err.message || String(err) };
    }
  }

  async function call(api, method, path, body) {
    const r = await fetch(api + path, {
      method,
      headers: body ? { "Content-Type": "application/json" } : {},
      body: body ? JSON.stringify(body) : undefined,
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.error || `Request failed (${r.status})`);
    return data;
  }

  async function poll(api, jobId) {
    const started = Date.now();
    while (Date.now() - started < GIVE_UP_MS) {
      await new Promise((r) => setTimeout(r, POLL_MS));
      const out = await call(api, "GET", `/jobs/${jobId}`);
      if (out.status !== "processing") return out;
    }
    throw new Error("Timed out waiting for the result. Please try again.");
  }

  // ---------------------------------------------------------------- rendering
  const fields = (p) => (p && p.status === "done" ? p.result.fields : null);
  const show = (field, v) => (v === null || v === undefined || v === "" ? null
    : TEXT_FIELDS.has(field) ? String(v) : v);
  const same = (a, b) => {
    if (a === null || a === undefined) return b === null || b === undefined;
    if (typeof a === "number" || typeof b === "number") return Number(a) === Number(b);
    return String(a).trim().toLowerCase() === String(b).trim().toLowerCase();
  };

  function cell(tr, text, cls) {
    const td = document.createElement("td");
    if (text === null || text === undefined || text === "") {
      td.textContent = "—";
      td.className = "empty";
    } else {
      td.textContent = typeof text === "number" ? text.toLocaleString("en-IN", { maximumFractionDigits: 6 }) : text;
      if (cls) td.className = cls;
    }
    tr.appendChild(td);
    return td;
  }

  function header(cols) {
    const thead = document.querySelector("#fields thead");
    thead.textContent = "";
    const tr = thead.insertRow();
    cols.forEach((c) => { const th = document.createElement("th"); th.textContent = c; tr.appendChild(th); });
  }

  function render() {
    const fl = PIPES.map((p) => fields(state[p.key]));
    const base = fl.find(Boolean);
    if (!base) return;                          // nothing finished successfully yet

    const tb = document.querySelector("#fields tbody");
    tb.textContent = "";
    if (!DUAL) {
      header(["Section", "Field Name", "Extracted Value"]);
      base.forEach((f) => {
        const tr = tb.insertRow();
        cell(tr, f.section);
        cell(tr, f.field);
        cell(tr, show(f.field, f.value));
      });
      $("summary").textContent = `${state.rules.result.summary.values_filled} values filled`;
    } else {
      header(["Section", "Field Name", ...PIPES.map((p) => p.label), "Match"]);
      const pending = (s) => (s == null ? "…" : null);
      // compare once every pipeline has finished and at least two of them succeeded
      const compare = PIPES.every((p) => state[p.key] != null) && fl.filter(Boolean).length >= 2;
      let matches = 0;
      base.forEach((f, i) => {
        const vals = fl.map((x) => (x ? show(f.field, x[i].value) : null));
        const tr = tb.insertRow();
        cell(tr, f.section);
        cell(tr, f.field);
        PIPES.forEach((p, j) => cell(tr, fl[j] ? vals[j] : pending(state[p.key])));
        if (compare) {
          const got = vals.filter((_, j) => fl[j]);
          const ok = got.every((v) => same(got[0], v));
          matches += ok;
          cell(tr, ok ? "✓" : "✗", ok ? "match" : "differ");
          if (!ok) tr.className = "differ-row";
        } else {
          cell(tr, null);
        }
      });
      const parts = PIPES.filter((p, j) => fl[j])
        .map((p) => `${p.short}: ${state[p.key].result.summary.values_filled} values filled`);
      if (compare) parts.push(`same value on ${matches}/${base.length} fields`);
      $("summary").textContent = parts.join(" · ");
      PIPES.filter((p) => p.llm).forEach(renderLlm);
    }
    results.hidden = false;
  }

  function renderLlm(p) {
    const box = $(p.llm), s = state[p.key];
    if (!fields(s) || !s.result.llm) { box.hidden = true; return; }
    const u = s.result.llm;
    const set = (k, v) => { $(`${p.llm}-${k}`).textContent = v; };
    const n = (v) => (v == null ? "—" : Number(v).toLocaleString("en-IN"));
    const secs = (v) => (v == null ? "—" : `${Number(v).toFixed(1)} s`);
    set("model", u.model_id || "—");
    set("calls", u.calls == null || u.calls === 1 ? "1"
      : `${u.calls} (majority vote)${u.usable_answers != null && u.usable_answers < u.calls ? `, ${u.usable_answers} usable` : ""}`);
    set("in", n(u.input_tokens));
    set("out", n(u.output_tokens));
    set("total", n(u.total_tokens));
    set("time", u.latency_ms != null ? secs(u.latency_ms / 1000) : secs(u.seconds));
    set("ocr", secs(s.result.ocr_seconds));
    box.hidden = false;
  }

  $("download").addEventListener("click", () => {
    const fl = PIPES.map((p) => fields(state[p.key])), base = fl.find(Boolean);
    if (!base) return;
    const q = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const head = DUAL ? ["Section", "Field Name", ...PIPES.map((p) => p.label)]
                      : ["Section", "Field Name", "Extracted Value"];
    const lines = [head.map(q).join(",")].concat(base.map((f, i) =>
      [f.section, f.field, ...fl.map((x) => (x ? x[i].value : ""))].map(q).join(",")));
    const blob = new Blob(["﻿" + lines.join("\r\n")], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "bill_output.csv";
    a.click();
    URL.revokeObjectURL(a.href);
  });
})();
