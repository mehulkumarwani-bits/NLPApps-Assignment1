// app.js - frontend logic: call /api/check, highlight errors, show candidate
// ranking scores, let the user accept / reject / choose an alternative, and
// send the final reviewed text to the server terminal (/api/finalize).
"use strict";
const $ = (id) => document.getElementById(id);
let RES = null;          // last /api/check response
// DEC: the user's decision per flagged token, idx -> {action, original, chosen}
//   action: "auto"     correction applied by the server (tau reached), not yet reviewed
//           "pending"  suggestion / flag below tau - original kept until the user acts
//           "accepted" | "rejected" (also used for "add to dictionary") | "selected" (another candidate)
let DEC = {};
let SEL = null;          // selected token idx

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const flaggedStatus = (t) => ["corrected", "suggested", "flagged"].includes(t.status);

// CSS class -> highlight colour (style.css): red non-word, blue real-word, green grammar,
// amber "uncertain" (suggested / flagged, original kept), dotted underline = protected term.
function cls(t) {
  if (t.status === "protected") return "protected";
  if (t.status !== "corrected") return "uncertain";
  return t.type === "non-word" ? "nonword" : t.type === "real-word" ? "realword" : "grammar";
}

function matchCase(src, w) {
  if (!w) return w;
  if (src.length > 1 && src === src.toUpperCase()) return w.toUpperCase();
  if (src[0] === src[0].toUpperCase() && src[0] !== src[0].toLowerCase()) return w[0].toUpperCase() + w.slice(1);
  return w;
}

async function check() {
  const text = $("text").value.trim();
  if (!text) return;
  $("check").disabled = true; $("check").textContent = "Checking…";
  try {
    const r = await fetch("/api/check", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text, domain: $("domain").value, tau: +$("tau").value, grammar: $("grammar").checked})});
    RES = await r.json();
    DEC = {};
    RES.tokens.forEach((t) => {
      if (flaggedStatus(t)) DEC[t.idx] = {action: t.status === "corrected" ? "auto" : "pending",
        original: t.original, chosen: t.status === "corrected" ? t.suggestion : t.original};
    });
    SEL = null;
    render();
    $("detail").innerHTML = '<span class="muted">Select a highlighted word.</span>';
  } finally {
    $("check").disabled = false; $("check").textContent = "Check text";
  }
}

// Rebuild the text from the ORIGINAL string and the token character offsets, so spacing
// and punctuation are preserved exactly; only tokens whose chosen word differs are replaced.
function finalText() {
  let out = "", last = 0;
  RES.tokens.forEach((t) => {
    if (DEC[t.idx] && DEC[t.idx].chosen !== t.original) {
      out += RES.original.slice(last, t.start) + DEC[t.idx].chosen; last = t.end;
    }
  });
  return out + RES.original.slice(last);
}

function render() {
  if (!RES) return;
  let html = "", last = 0, diff = "", dlast = 0;
  RES.tokens.forEach((t) => {
    const gap = esc(RES.original.slice(last, t.start));
    html += gap; last = t.end;
    if (flaggedStatus(t)) {
      const d = DEC[t.idx];
      const shown = d.chosen !== t.original ? `<s>${esc(t.original)}</s> <span class="arrow">→</span> <b>${esc(d.chosen)}</b>` : esc(t.original);
      const extra = d.action === "rejected" ? " rejected" : "";
      html += `<span class="tok ${cls(t)}${extra}${SEL === t.idx ? " sel" : ""}" data-idx="${t.idx}" title="${esc(t.reason)}">${shown}</span>`;
    } else if (t.status === "protected") {
      html += `<span class="tok protected" title="protected: ${esc(t.reason)}">${esc(t.original)}</span>`;
    } else {
      html += esc(t.original);
    }
    // corrected-text diff
    diff += esc(RES.original.slice(dlast, t.start)); dlast = t.end;
    const d = DEC[t.idx];
    if (d && d.chosen !== t.original) diff += `<span class="diff-del">${esc(t.original)}</span> <span class="diff-ins">${esc(d.chosen)}</span>`;
    else diff += esc(t.original);
  });
  html += esc(RES.original.slice(last));
  diff += esc(RES.original.slice(dlast));
  $("annotated").innerHTML = html; $("annotated").classList.remove("muted");
  $("orig").textContent = RES.original; $("orig").classList.remove("muted");
  $("corr").innerHTML = `<div>${esc(finalText())}</div><div class="meta">changes: ${diff}</div>`;
  $("corr").classList.remove("muted");
  const n = Object.keys(DEC).length;
  const post = RES.domain_posterior ? " &middot; P(domain): " + Object.entries(RES.domain_posterior).map(([k, v]) => `${k} ${v}`).join(", ") : "";
  // The server returns the EFFECTIVE thresholds; a domain profile may have raised the slider value.
  const raised = RES.thresholds.tau > +$("tau").value + 1e-9 ? ` <i>(raised from ${(+$("tau").value).toFixed(2)} by the ${RES.domain} risk policy)</i>` : "";
  $("meta").innerHTML = `domain: <span class="pill">${RES.domain}</span> &middot; &tau; = ${RES.thresholds.tau}${raised} (real-word ${RES.thresholds.tau_rw}) &middot; ${n} flagged token(s) &middot; ${RES.elapsed_ms} ms${post}`;
  document.querySelectorAll("#annotated .tok[data-idx]").forEach((el) =>
    el.addEventListener("click", () => { SEL = +el.dataset.idx; render(); showDetail(SEL); }));
}

function showDetail(idx) {
  const t = RES.tokens.find((x) => x.idx === idx);
  const d = DEC[idx];
  const rows = t.candidates.map((c, i) => {
    const w = c.generator === "keep-original" ? t.original : matchCase(t.original, c.word);
    const chosen = d.chosen === w ? " chosen" : "";
    const ops = (c.ops || []).join(", ");
    return `<tr class="cand${chosen}" data-w="${esc(w)}">
      <td>${i + 1}</td><td><b>${esc(w)}</b>${c.generator === "keep-original" ? ' <span class="pill">keep</span>' : ""}</td>
      <td><span class="pill">${esc(c.generator)}</span></td><td>${esc(ops)}</td>
      <td class="num">${c.channel !== undefined ? (+c.channel).toExponential(2) : ""}</td>
      <td class="num">${c.lm !== undefined ? (+c.lm).toFixed(2) : ""}</td>
      <td class="num">${c.score !== undefined ? (+c.score).toFixed(2) : ""}</td>
      <td class="num">${(+c.prob).toFixed(3)}<div class="bar" style="width:${Math.max(2, 100 * c.prob)}%"></div></td></tr>`;
  }).join("");
  const best = t.candidates.find((c) => c.generator !== "keep-original");
  $("detail").innerHTML = `
    <div><b style="font-size:18px">${esc(t.original)}</b> <span class="pill">${esc(t.type || "")}</span>
      <span class="pill">${esc(t.status)}</span> ${t.confidence !== null ? `<span class="pill">confidence ${t.confidence}</span>` : ""}</div>
    <div class="reason">${esc(t.reason)}</div>
    <div class="btns">
      <button id="bAccept" class="primary">Accept${best ? " “" + esc(matchCase(t.original, best.word)) + "”" : ""}</button>
      <button id="bReject">Reject (keep “${esc(t.original)}”)</button>
      ${t.type === "non-word" ? '<button id="bDict">Add to dictionary</button>' : ""}
    </div>
    <table><thead><tr><th>#</th><th>candidate</th><th>generator</th><th>edit ops</th>
      <th class="num">P(x|w)</th><th class="num">log P(ctx)</th><th class="num">score</th><th class="num">posterior</th></tr></thead>
    <tbody>${rows}</tbody></table>
    <div class="meta">score = log P(x|w) + w<sub>LM</sub>·log P(context|w); posterior = softmax(score). Click a row to choose that alternative.</div>`;
  if (best) $("bAccept").onclick = () => decide(idx, "accepted", matchCase(t.original, best.word));
  $("bReject").onclick = () => decide(idx, "rejected", t.original);
  if ($("bDict")) $("bDict").onclick = async () => {
    await fetch("/api/dictionary", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({word: t.original})});
    decide(idx, "rejected", t.original); toast(`“${t.original}” added to your dictionary`);
  };
  document.querySelectorAll("tr.cand").forEach((tr) => tr.onclick = () => decide(idx, tr.dataset.w === t.original ? "rejected" : "selected", tr.dataset.w));
}

function decide(idx, action, chosen) {
  DEC[idx].action = action; DEC[idx].chosen = chosen;
  render(); showDetail(idx);
}

function toast(msg) { $("toast").textContent = msg; setTimeout(() => $("toast").textContent = "", 3500); }

$("check").onclick = check;
$("tau").oninput = () => $("tauv").textContent = (+$("tau").value).toFixed(2);
$("samples").onchange = () => { if ($("samples").value) $("text").value = $("samples").value; };
$("acceptAll").onclick = () => {
  if (!RES) return;
  RES.tokens.forEach((t) => {
    if (!DEC[t.idx]) return;
    const best = t.candidates.find((c) => c.generator !== "keep-original");
    if (best) { DEC[t.idx].action = "accepted"; DEC[t.idx].chosen = matchCase(t.original, best.word); }
  });
  render(); if (SEL !== null) showDetail(SEL);
};
$("rejectAll").onclick = () => {
  if (!RES) return;
  Object.values(DEC).forEach((d) => { d.action = "rejected"; d.chosen = d.original; });
  render(); if (SEL !== null) showDetail(SEL);
};
$("finalize").onclick = async () => {
  if (!RES) return;
  await fetch("/api/finalize", {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({original: RES.original, final: finalText(), domain: RES.domain, decisions: Object.values(DEC)})});
  toast("Final text logged to the server terminal and saved to results/user_feedback.jsonl");
};
$("text").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) check(); });
