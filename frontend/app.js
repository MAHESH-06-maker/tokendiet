/**
 * app.js – TokenDiet RAG frontend logic
 *
 * Handles: upload, query, comparison, metrics display,
 *          context highlighting, health polling.
 */

"use strict";

const API = "";   // Same origin — FastAPI serves both

// ── DOM refs ──────────────────────────────────────────────────────
const $ = id => document.getElementById(id);

const fileInput       = $("file-input");
const dropZone        = $("drop-zone");
const fileNameDisplay = $("file-name-display");
const uploadBtn       = $("upload-btn");
const uploadStatus    = $("upload-status");

const queryInput      = $("query-input");
const compressionMode = $("compression-mode");
const maxTokensInput  = $("max-tokens");
const topKInput       = $("top-k");
const askBtn          = $("ask-btn");
const compareBtn      = $("compare-btn");

const loadingBar      = $("loading-bar");
const loadingText     = $("loading-text");

const answerSection   = $("answer-section");
const answerText      = $("answer-text");
const citationsBox    = $("citations-box");
const citationsList   = $("citations-list");
const modeUsedPill    = $("mode-used-pill");
const demoPill        = $("demo-pill");

const explanationBox  = $("explanation-box");
const explanationText = $("explanation-text");

const metricsSection  = $("metrics-section");
const contextSection  = $("context-section");
const compSection     = $("comparison-section");

// Metric value elements
const mv = name => $(name);

// ── Health check ──────────────────────────────────────────────────
async function checkHealth() {
  try {
    const res = await fetch(`${API}/api/health`);
    const data = await res.json();

    const dbDot    = $("db-dot");
    const dbStatus = $("db-status");
    const llmMode  = $("llm-mode");

    if (data.database === "connected") {
      dbDot.classList.add("ok");
      dbStatus.textContent = "connected";
    } else {
      dbDot.classList.add("err");
      dbStatus.textContent = "unavailable";
    }

    llmMode.textContent = data.mode === "demo"
      ? "🔬 Demo Mode"
      : "🤖 LLM Mode";
  } catch {
    $("db-status").textContent = "offline";
    $("db-dot").classList.add("err");
  }
}

checkHealth();
setInterval(checkHealth, 30_000);

// ── File selection ────────────────────────────────────────────────
function onFileSelected(file) {
  if (!file) return;
  fileNameDisplay.textContent = `📎 ${file.name}  (${formatBytes(file.size)})`;
  fileNameDisplay.classList.remove("hidden");
  uploadBtn.disabled = false;
}

fileInput.addEventListener("change", () => onFileSelected(fileInput.files[0]));

// Drag-and-drop
dropZone.addEventListener("dragover", e => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
dropZone.addEventListener("drop", e => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  const file = e.dataTransfer.files[0];
  if (file) {
    // Create a DataTransfer to set fileInput.files (read-only)
    const dt = new DataTransfer();
    dt.items.add(file);
    fileInput.files = dt.files;
    onFileSelected(file);
  }
});

// ── Upload ────────────────────────────────────────────────────────
uploadBtn.addEventListener("click", async () => {
  const file = fileInput.files[0];
  if (!file) return;

  showStatus(uploadStatus, "Uploading and indexing…", "info");
  uploadBtn.disabled = true;
  showLoading("Indexing document…");

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch(`${API}/api/upload`, { method: "POST", body: formData });
    const data = await res.json();

    if (!res.ok) {
      showStatus(uploadStatus, `❌ ${data.detail || "Upload failed."}`, "error");
    } else {
      showStatus(
        uploadStatus,
        `✅ "${data.filename}" indexed — ${data.chunks_created} chunks created.`,
        "success",
      );
    }
  } catch (err) {
    showStatus(uploadStatus, `❌ Network error: ${err.message}`, "error");
  } finally {
    uploadBtn.disabled = false;
    hideLoading();
  }
});

// ── Query ─────────────────────────────────────────────────────────
askBtn.addEventListener("click", () => runQuery());
queryInput.addEventListener("keydown", e => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) runQuery();
});

async function runQuery() {
  const query = queryInput.value.trim();
  if (!query) { alert("Please enter a question."); return; }

  compSection.classList.add("hidden");
  showLoading("Retrieving and compressing…");
  askBtn.disabled = true;

  const payload = {
    query,
    compression_mode: compressionMode.value,
    max_context_tokens: parseInt(maxTokensInput.value) || 900,
    top_k: parseInt(topKInput.value) || 5,
  };

  try {
    const res = await fetch(`${API}/api/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();

    if (!res.ok) {
      alert(`Error: ${data.detail || "Query failed."}`);
      return;
    }

    renderQueryResult(data);
  } catch (err) {
    alert(`Network error: ${err.message}`);
  } finally {
    askBtn.disabled = false;
    hideLoading();
  }
}

// ── Comparison ────────────────────────────────────────────────────
compareBtn.addEventListener("click", async () => {
  const query = queryInput.value.trim();
  if (!query) { alert("Please enter a question."); return; }

  compSection.classList.add("hidden");
  showLoading("Running both pipelines…");
  compareBtn.disabled = true;

  const payload = {
    query,
    max_context_tokens: parseInt(maxTokensInput.value) || 900,
    top_k: parseInt(topKInput.value) || 5,
  };

  try {
    const res = await fetch(`${API}/api/compare`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();

    if (!res.ok) {
      alert(`Error: ${data.detail || "Comparison failed."}`);
      return;
    }

    // Show tokendiet result in main view
    renderQueryResult(data.tokendiet);
    renderComparison(data);
  } catch (err) {
    alert(`Network error: ${err.message}`);
  } finally {
    compareBtn.disabled = false;
    hideLoading();
  }
});

// ── Render helpers ────────────────────────────────────────────────
function renderQueryResult(data) {
  // Answer
  answerText.textContent = data.answer;
  modeUsedPill.textContent = data.mode_used === "baseline" ? "📋 Baseline" : "🥗 TokenDiet";
  modeUsedPill.className = `pill ${data.mode_used === "baseline" ? "pill-blue" : "pill-green"}`;
  demoPill.style.display = data.demo_mode ? "inline-flex" : "none";

  // Citations
  if (data.citations && data.citations.length > 0) {
    citationsList.innerHTML = data.citations.map(c =>
      `<div class="citation-item">
         <span>📄 ${escHtml(c.filename)}</span>
         ${c.page_number ? `<span>p.${c.page_number}</span>` : ""}
         <span class="citation-score">${c.similarity_score != null ? c.similarity_score.toFixed(3) : ""}</span>
       </div>`
    ).join("");
    citationsBox.classList.remove("hidden");
  } else {
    citationsBox.classList.add("hidden");
  }
  answerSection.classList.remove("hidden");

  // Explanation
  renderExplanation(data.metrics);

  // Metrics cards
  renderMetrics(data.metrics);

  // Context panels
  renderContext(data);
}

function renderExplanation(metrics) {
  let msg = "";
  if (metrics.fallback_used) {
    msg = `⚠️ Fallback used because evidence validation failed (${metrics.fallback_reason || "unknown reason"}).`;
  } else if (metrics.compression_skipped) {
    const r = metrics.compression_reason || "";
    if (r === "context_already_short")
      msg = "✅ Compression skipped — the context was already short. No overhead added.";
    else if (r === "bypass_requested" || r === "baseline_mode")
      msg = "🚫 Compression bypassed — running in baseline mode.";
    else if (r === "too_few_sentences")
      msg = "⏭️ Compression skipped — too few sentences to compress.";
    else
      msg = "Compression skipped.";
  } else {
    msg = `⚡ Compression applied — context exceeded the configured budget. ${metrics.tokens_saved} tokens saved (${(metrics.compression_ratio * 100).toFixed(1)}% reduction).`;
  }
  explanationText.textContent = msg;
  explanationBox.classList.remove("hidden");
}

function renderMetrics(m) {
  $("val-original-tokens").textContent  = m.original_tokens.toLocaleString();
  $("val-compressed-tokens").textContent = m.compressed_tokens.toLocaleString();
  $("val-tokens-saved").textContent     = m.tokens_saved.toLocaleString();
  $("val-ratio").textContent            = (m.compression_ratio * 100).toFixed(1) + "%";
  $("val-retrieval-lat").textContent    = fmtMs(m.retrieval_latency_ms);
  $("val-compression-lat").textContent  = fmtMs(m.compression_latency_ms);
  $("val-llm-lat").textContent          = m.llm_latency_ms > 0 ? fmtMs(m.llm_latency_ms) : "—";
  $("val-total-lat").textContent        = fmtMs(m.total_latency_ms);
  $("val-fallback").textContent         = m.fallback_used ? "⚠️ Yes" : "✅ No";

  // Color metrics
  colorMetric("m-tokens-saved", m.tokens_saved > 0, "accent");
  colorMetric("m-fallback", m.fallback_used, "error-tint");

  // Token bar
  const total = m.original_tokens || 1;
  const usedPct  = Math.min(100, (m.compressed_tokens / total) * 100);
  const savedPct = Math.min(100 - usedPct, (m.tokens_saved / total) * 100);
  $("token-bar-fill").style.width  = usedPct  + "%";
  $("token-bar-saved").style.width = savedPct + "%";
  $("token-bar-stats").textContent = `${m.compressed_tokens} / ${m.original_tokens} tokens`;

  // Badge on panels
  $("original-token-badge").textContent   = `${m.original_tokens} tokens`;
  $("compressed-token-badge").textContent = `${m.compressed_tokens} tokens`;

  metricsSection.classList.remove("hidden");
}

function colorMetric(id, condition, cls) {
  const el = $(id);
  if (!el) return;
  el.classList.toggle(cls, condition);
}

function renderContext(data) {
  // Original panel — highlight which sentences were selected/removed
  const selectedSet = new Set(data.selected_sentences || []);
  const removedSet  = new Set(data.removed_sentences  || []);

  $("original-context-body").innerHTML = highlightSentences(
    data.original_context, selectedSet, removedSet
  );

  // Compressed panel — all sentences are "selected"
  $("compressed-context-body").innerHTML = highlightSentences(
    data.compressed_context, new Set(data.selected_sentences || []), new Set()
  );

  contextSection.classList.remove("hidden");
}

function highlightSentences(text, selectedSet, removedSet) {
  if (!text) return "<em style='color:var(--clr-text-dim)'>No context.</em>";

  // Split text into sentences for highlighting
  const sentences = text.match(/[^.!?]+[.!?]*/g) || [text];

  return sentences.map(rawSent => {
    const s = rawSent.trim();
    if (!s) return "";

    const isSelected = [...selectedSet].some(sel => {
      const overlap = longestCommonSubstring(s.toLowerCase(), sel.toLowerCase());
      return overlap / Math.max(s.length, sel.length) > 0.7;
    });
    const isRemoved = !isSelected && [...removedSet].some(rem => {
      const overlap = longestCommonSubstring(s.toLowerCase(), rem.toLowerCase());
      return overlap / Math.max(s.length, rem.length) > 0.7;
    });

    const escaped = escHtml(s);
    if (isSelected) return `<span class="sent-selected">${escaped}</span>`;
    if (isRemoved)  return `<span class="sent-removed">${escaped}</span>`;
    return escaped + " ";
  }).join("\n");
}

function longestCommonSubstring(a, b) {
  // Simple approximation: count shared chars
  let count = 0;
  const shorter = a.length < b.length ? a : b;
  const longer  = a.length < b.length ? b : a;
  for (const ch of shorter) if (longer.includes(ch)) count++;
  return count;
}

function renderComparison(data) {
  const base = data.baseline;
  const td   = data.tokendiet;

  function metricRow(label, bVal, tdVal, lowerIsBetter = false) {
    const bNum  = typeof bVal === "number" ? bVal : parseFloat(bVal) || 0;
    const tdNum = typeof tdVal === "number" ? tdVal : parseFloat(tdVal) || 0;
    const tdWins = lowerIsBetter ? tdNum < bNum : tdNum > bNum;
    return `<div class="comparison-metric">
      <span class="cmp-label">${label}</span>
      <span class="cmp-val">${formatVal(bVal)}</span>
      <span class="cmp-val ${tdWins ? "win" : ""}">${formatVal(tdVal)}</span>
    </div>`;
  }

  const bm = base.metrics;
  const tm = td.metrics;

  const rows = [
    metricRow("Original tokens",      bm.original_tokens,    tm.original_tokens),
    metricRow("Final tokens",         bm.compressed_tokens,  tm.compressed_tokens, true),
    metricRow("Tokens saved",         bm.tokens_saved,       tm.tokens_saved),
    metricRow("Compression ratio",    (bm.compression_ratio*100).toFixed(1)+"%", (tm.compression_ratio*100).toFixed(1)+"%"),
    metricRow("Retrieval latency",    fmtMs(bm.retrieval_latency_ms), fmtMs(tm.retrieval_latency_ms), true),
    metricRow("Total latency",        fmtMs(bm.total_latency_ms),     fmtMs(tm.total_latency_ms), true),
  ];

  // Build table header
  const header = `<div class="comparison-metric" style="font-weight:700;font-size:0.75rem;color:var(--clr-text-muted)">
    <span>Metric</span><span>Baseline</span><span>TokenDiet</span>
  </div>`;

  $("cmp-baseline-content").innerHTML = `
    <div class="answer-text" style="font-size:0.82rem;margin-bottom:0.5rem;max-height:160px;overflow:auto">${escHtml(base.answer)}</div>
  `;
  $("cmp-tokendiet-content").innerHTML = `
    <div class="answer-text" style="font-size:0.82rem;margin-bottom:0.5rem;max-height:160px;overflow:auto">${escHtml(td.answer)}</div>
  `;

  // Append metric rows under the comparison grid title sections
  $("cmp-baseline-content").insertAdjacentHTML("beforeend",
    rows.map((r,i) => {
      const parts = r.match(/<span class="cmp-val[^>]*>([^<]+)<\/span>/g);
      const vals = (parts || []).map(p => p.replace(/<[^>]+>/g,""));
      return `<div class="comparison-metric"><span class="cmp-label">${["Original tokens","Final tokens","Tokens saved","Ratio","Retrieval","Total"][i]}</span><span class="cmp-val">${vals[0]||""}</span></div>`;
    }).join("")
  );
  $("cmp-tokendiet-content").insertAdjacentHTML("beforeend",
    rows.map((r,i) => {
      const parts = r.match(/<span class="cmp-val[^>]*>([^<]+)<\/span>/g);
      const vals = (parts || []).map(p => p.replace(/<[^>]+>/g,""));
      const isWin = rows[i].includes('class="cmp-val win"');
      return `<div class="comparison-metric"><span class="cmp-label">${["Original tokens","Final tokens","Tokens saved","Ratio","Retrieval","Total"][i]}</span><span class="cmp-val ${isWin?"win":""}">${vals[1]||""}</span></div>`;
    }).join("")
  );

  $("comparison-summary").innerHTML = `
    <strong>🥗 TokenDiet saved ${data.token_savings} tokens</strong>
    ${data.token_savings > 0 ? "✅" : "➖"}
    &nbsp;|&nbsp;
    Compression overhead: <strong>${fmtMs(data.latency_overhead_ms)}</strong>
    &nbsp;|&nbsp;
    <em>${escHtml(data.explanation)}</em>
  `;

  compSection.classList.remove("hidden");
}

// ── UI Utilities ──────────────────────────────────────────────────
function showLoading(msg = "Processing…") {
  loadingText.textContent = msg;
  loadingBar.classList.remove("hidden");
}
function hideLoading() {
  loadingBar.classList.add("hidden");
}

function showStatus(el, msg, type = "info") {
  el.textContent = msg;
  el.className   = `status-box ${type}`;
  el.classList.remove("hidden");
}

function fmtMs(ms) {
  if (ms == null || ms === 0) return "0 ms";
  if (ms >= 1000) return (ms / 1000).toFixed(2) + " s";
  return Math.round(ms) + " ms";
}

function formatBytes(bytes) {
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1_048_576) return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / 1_048_576).toFixed(1) + " MB";
}

function formatVal(v) {
  if (typeof v === "number" && !isNaN(v)) return v.toLocaleString();
  return String(v);
}

function escHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
