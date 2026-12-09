"use strict";
// kvwear dashboard. Plain JS + SVG, no external libraries (works offline).

const $ = (s) => document.querySelector(s);
const NS = "http://www.w3.org/2000/svg";
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
function el(tag, attrs = {}, text) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}
function sv(tag, attrs = {}, text) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}
const fmt = (x, d = 0) => (x === null || x === undefined || Number.isNaN(x)) ? "–" :
  Number(x).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d });
const fmtUs = (us) => us >= 1000 ? `${fmt(us / 1000, 2)} ms` : `${fmt(us, us < 100 ? 1 : 0)} µs`;
const sign = (x, d = 1) => `${x > 0 ? "+" : x < 0 ? "−" : ""}${fmt(Math.abs(x), d)}`;
const W0 = (box, min = 360) => Math.max(min, box.clientWidth || 800);
function rbar(x, y, w, h, r = 4) {               // bar rounded at its data end only
  r = Math.min(r, Math.abs(w) / 2, h / 2);
  if (w >= 0) return `M${x},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h - r}Q${x + w},${y + h} ${x + w - r},${y + h}H${x}Z`;
  return `M${x},${y}H${x + w + r}Q${x + w},${y} ${x + w},${y + r}V${y + h - r}Q${x + w},${y + h} ${x + w + r},${y + h}H${x}Z`;
}

const tip = $("#tip");
function showTip(e, lines) {
  tip.replaceChildren(el("b", {}, lines[0]), ...lines.slice(1).filter(Boolean).map((l) => el("div", {}, l)));
  tip.hidden = false;
  tip.style.left = `${Math.min(innerWidth - tip.offsetWidth - 12, e.clientX + 14)}px`;
  tip.style.top = `${Math.min(innerHeight - tip.offsetHeight - 12, e.clientY + 14)}px`;
}
const hideTip = () => { tip.hidden = true; };
function hover(node, lines) {
  node.addEventListener("pointermove", (e) => showTip(e, typeof lines === "function" ? lines() : lines));
  node.addEventListener("pointerleave", hideTip);
  return node;
}

// ------------------------------------------------------------------ theme, tabs
try { const t = localStorage.getItem("kvw-theme"); if (t) document.documentElement.dataset.theme = t; } catch (e) { /* */ }
$("#theme").addEventListener("click", () => {
  const cur = document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  document.documentElement.dataset.theme = cur === "dark" ? "light" : "dark";
  try { localStorage.setItem("kvw-theme", document.documentElement.dataset.theme); } catch (e) { /* */ }
  renderAll();
});
function openTab(name) {
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
  document.querySelectorAll(".panel").forEach((p) => { p.hidden = p.id !== `tab-${name}`; });
  renderAll();
}
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => openTab(b.dataset.tab)));

const S = { R: null, device: null, sel: "opt256", quant: [], liveAttn: {} };
const set = (id) => S.R && S.R.settings.find((s) => s.id === id);

// ------------------------------------------------------------------ policy vocabulary
const POL = {
  write_through: { name: "Save everything (write-through)", short: "write-through", fam: "base" },
  spill: { name: "Save when RAM is full (spill)", short: "spill", fam: "base" },
  reuse: { name: "Reuse-aware admission", short: "reuse", fam: "adm" },
  spill_int8: { name: "int8 quantization", short: "int8", fam: "q" },
  reuse_int8: { name: "Reuse-aware + int8", short: "reuse+int8", fam: "both" },
  spill_int4: { name: "int4 quantization", short: "int4", fam: "q" },
  reuse_int4: { name: "Reuse-aware + int4", short: "reuse+int4", fam: "both" },
  oracle: { name: "Perfect admission (oracle)", short: "oracle", fam: "oracle" },
  no_ssd: { name: "Never save (recompute)", short: "no SSD", fam: "base" },
};
const FAMC = { base: "--base", adm: "--s1", q: "--s2", both: "--s3", oracle: "--ink" };

// ------------------------------------------------------------------ status chips
async function pollStatus() {
  try {
    const t = await fetch("/api/telemetry").then((r) => r.json());
    const box = $("#status"); box.replaceChildren();
    const chip = (label, val, cls = "") => { const c = el("span", { class: `chip ${cls}` }); c.append(document.createTextNode(label ? label + " " : ""), el("b", {}, val)); box.append(c); };
    if (S.device) box.append(el("span", { class: "chip" }, S.device.name.replace("NVIDIA GeForce ", "")));
    chip("GPU", `${fmt(t.util_pct)}%`);
    chip("", `${fmt(t.sm_mhz)} MHz`);
    chip("", `${fmt((t.mem_used_mb || 0) / 1024, 1)}/${fmt((t.mem_total_mb || 0) / 1024)} GB`);
    chip("", `${fmt(t.temp_c)} °C`);
    if (t.util_pct > 50 && t.sm_max_mhz && t.sm_mhz < 0.6 * t.sm_max_mhz)
      box.append(el("span", { class: "chip warn", title: "Windows power mode: Best performance" }, "⚠ GPU clock capped"));
    if (t.power_source === "battery") box.append(el("span", { class: "chip warn" }, "⚠ on battery"));
    else if (t.power_source === "ac") box.append(el("span", { class: "chip ok" }, "✓ plugged in"));
  } catch (e) { /* server restarting */ }
  setTimeout(pollStatus, 1500);
}

// ================================================================== 1 OVERVIEW
function renderFlow() {
  const box = $("#flow"); box.replaceChildren();
  const W = W0(box, 420), H = 190;
  const svg = sv("svg", { width: W, height: H, role: "img", "aria-label": "GPU to RAM to SSD with an admission gate" });
  const bw = Math.min(150, (W - 60) * 0.2), bh = 62, y = 40, gap = (W - 8 - 4 * bw - 30) / 3;
  const xs = [4, 4 + bw + gap, 4 + 2 * (bw + gap) + 30, W - bw - 4];     // GPU, RAM, gate, SSD
  const nodes = [["GPU", "KV cache of active chats", xs[0]], ["RAM tier", "recent blocks (LRU)", xs[1]], ["SSD tier", "saved blocks", xs[3]]];
  const cx = (x) => x;
  svg.append(sv("defs", {}, ""));
  const defs = svg.lastChild;
  const mk = sv("marker", { id: "arr", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" });
  mk.append(sv("path", { d: "M0,0L10,5L0,10z", fill: css("--muted") })); defs.append(mk);
  nodes.forEach(([t, s, f]) => {
    svg.append(sv("rect", { x: cx(f), y, width: bw, height: bh, rx: 10, class: "node" }));
    svg.append(sv("text", { x: cx(f) + bw / 2, y: y + 26, "text-anchor": "middle", class: "lab" }, t));
    svg.append(sv("text", { x: cx(f) + bw / 2, y: y + 45, "text-anchor": "middle", class: "small" }, s));
  });
  const gx0 = xs[2] - 15, gw = bw + 30, gmid = gx0 + gw / 2;
  svg.append(sv("rect", { x: gx0, y: y - 6, width: gw, height: bh + 12, rx: 12, class: "gate" }));
  svg.append(sv("text", { x: gmid, y: y + 18, "text-anchor": "middle", class: "lab" }, "admission gate"));
  svg.append(sv("text", { x: gmid, y: y + 36, "text-anchor": "middle", class: "small" }, "1. will the chat return?"));
  svg.append(sv("text", { x: gmid, y: y + 52, "text-anchor": "middle", class: "small" }, "2. int8: half the bytes"));
  const ar = (x1, x2, lab) => {
    svg.append(sv("line", { x1, x2, y1: y + bh / 2, y2: y + bh / 2, stroke: css("--muted"), "stroke-width": 1.5, "marker-end": "url(#arr)" }));
    if (lab) svg.append(sv("text", { x: (x1 + x2) / 2, y: y + bh / 2 - 7, "text-anchor": "middle", class: "small" }, lab));
  };
  ar(xs[0] + bw, xs[1] - 4, "full");
  ar(xs[1] + bw, gx0 - 4, "evict");
  ar(gx0 + gw, xs[3] - 4, "write");
  svg.append(sv("path", { d: `M${xs[3] + bw / 2},${y + bh + 4} C${xs[3] + bw / 2},${H - 10} ${xs[0] + bw / 2},${H - 10} ${xs[0] + bw / 2},${y + bh + 4}`,
    fill: "none", stroke: css("--s1"), "stroke-width": 1.5, "stroke-dasharray": "5 4", "marker-end": "url(#arr)" }));
  svg.append(sv("text", { x: W / 2, y: H - 14, "text-anchor": "middle", class: "small" }, "chat returns: reload saved blocks instead of recomputing them"));
  box.append(svg);
}

function renderKpis() {
  const box = $("#kpis"); box.replaceChildren(); box.className = "kpis inset";
  if (!S.R) return;
  const p = (id, pol) => (set(id) && set(id).policies[pol]) || {};
  const opt = p("opt256", "reuse_int8"), c1k = p("opt1000", "reuse_int8"), wc = p("wildchat", "reuse_int8");
  const q8 = S.R.quality && S.R.quality.int8;
  const wtA = p("opt256", "write_through");
  const tiles = [
    [`${fmt(wtA.virt_amp, 1)}×`, "hidden write amplification", "the SSD absorbs up to 2× more than the OS reports (WSL2 virtual disk)", "--s2"],
    [`−${fmt(opt.saved_pct)}–${fmt(c1k.saved_pct)}%`, "SSD writes, reuse-aware + int8", "OPT-1.3B, measured on the SSD, 3 repetitions", "--s3"],
    [`−${fmt(wc.saved_pct)}%`, "on real ChatGPT chats", "360 WildChat conversations", "--s3"],
    [q8 ? `${fmt(q8.top1_pct, 1)}%` : "–", "same next word with int8", "and no measurable slowdown", "--s1"],
  ];
  tiles.forEach(([v, l, s, c]) => {
    const k = el("div", { class: "kpi flat" }); const bar = el("div", { class: "bar" }); bar.style.background = `var(${c})`;
    k.append(bar, el("div", { class: "v" }, v), el("div", { class: "l" }, l), el("div", { class: "s" }, s)); box.append(k);
  });
}

function initLifetime() {
  const sel = $("#lc-set");
  if (!S.R || sel.options.length) return;
  S.R.settings.filter((s) => s.kind === "measured").forEach((s) => sel.append(el("option", { value: s.id }, `${s.label} (${s.detail})`)));
  ["#lc-set", "#lc-chats", "#lc-tbw", "#lc-amp"].forEach((q) => $(q).addEventListener("input", renderLifetime));
}
function renderLifetime() {
  const box = $("#lc-chart"); box.replaceChildren();
  if (!S.R) return;
  const s = set($("#lc-set").value) || S.R.settings[0];
  const chats = +$("#lc-chats").value, tbw = +$("#lc-tbw").value, amp = $("#lc-amp").checked;
  $("#lc-chats-v").textContent = `${chats}`;
  const wtAmp = s.policies.write_through && s.policies.write_through.virt_amp;
  const rows = Object.keys(POL).filter((k) => k !== "no_ssd" && s.policies[k] && s.policies[k].gb_per_chat > 0).map((k) => {
    const p = s.policies[k];
    const a = amp ? (p.virt_amp > 0 ? p.virt_amp : wtAmp || 1) : 1;
    const gbDay = p.gb_per_chat * chats * a;
    const years = tbw * 1000 / (gbDay * 365);
    return { k, gbDay, years };
  });
  const CAP = 60;
  const W = W0(box, 420), LW = Math.min(250, W * 0.33), R = 230, BH = 22, G = 8, TOP = 8;
  const H = TOP + rows.length * (BH + G) + 24;
  const X = (y) => LW + (W - LW - R) * Math.min(y, CAP) / CAP;
  const svg = sv("svg", { width: W, height: H });
  [0, 10, 20, 30, 40, 50, 60].forEach((v) => {
    svg.append(sv("line", { x1: X(v), x2: X(v), y1: TOP - 2, y2: H - 20, class: "gridline" }));
    svg.append(sv("text", { x: X(v), y: H - 4, "text-anchor": "middle" }, v === CAP ? `${v}+ yr` : `${v}`));
  });
  rows.forEach((r, i) => {
    const y = TOP + i * (BH + G);
    svg.append(sv("text", { x: LW - 10, y: y + BH / 2 + 5, "text-anchor": "end", class: "lab" }, POL[r.k].name));
    const w = Math.max(2, X(r.years) - LW);
    const orc = POL[r.k].fam === "oracle";
    hover(svg.appendChild(sv("path", { d: rbar(LW, y + (orc ? 1 : 0), w, BH - (orc ? 2 : 0)), fill: orc ? "none" : css(FAMC[POL[r.k].fam]), stroke: orc ? css("--ink") : "none", "stroke-width": 1.5, "stroke-dasharray": orc ? "4 3" : "" })),
      [`${r.years >= 1000 ? ">1000" : fmt(r.years, 1)} years`, POL[r.k].name, `${fmt(r.gbDay, 1)} GB written per day`, `${fmt(100 * r.gbDay * 365 / (tbw * 1000), 1)}% of the rated endurance per year`]);
    svg.append(sv("text", { x: LW + w + 8, y: y + BH / 2 + 5, class: "val" }, `${r.years >= CAP ? `${fmt(Math.min(r.years, 999))} yr` : `${fmt(r.years, 1)} yr`}`));
    svg.append(sv("text", { x: W - 4, y: y + BH / 2 + 5, "text-anchor": "end" }, `${fmt(r.gbDay, 1)} GB/day · ${fmt(100 * r.gbDay * 365 / (tbw * 1000), 1)}% TBW/yr`));
  });
  box.append(svg);
}

// ================================================================== 2 WRITE REDUCTION
const BARS = [["reuse", "--s1", "Reuse-aware admission"], ["spill_int8", "--s2", "int8 quantization"], ["reuse_int8", "--s3", "Both together"]];
function renderWearChart() {
  const box = $("#wear-chart"); box.replaceChildren();
  const lg = $("#wear-legend"); lg.replaceChildren();
  BARS.forEach(([, c, name]) => { const s = el("span"); const sw = el("i", { class: "sw" }); sw.style.background = `var(${c})`; s.append(sw, document.createTextNode(name)); lg.append(s); });
  const ot = el("span"); ot.append(el("i", { class: "tick" }), document.createTextNode("perfect admission (oracle)")); lg.append(ot);
  if (!S.R) return;
  const sets = S.R.settings;
  const W = W0(box, 420), LW = Math.min(240, W * 0.3), R = 56, BH = 15, BG = 4, GG = 22, TOP = 8;
  const gh = 3 * BH + 2 * BG, H = TOP + sets.length * (gh + GG) + 22;
  const X = (v) => LW + (W - LW - R) * v / 100;
  const svg = sv("svg", { width: W, height: H });
  [0, 25, 50, 75, 100].forEach((v) => { svg.append(sv("line", { x1: X(v), x2: X(v), y1: TOP, y2: H - 20, class: "gridline" })); svg.append(sv("text", { x: X(v), y: H - 4, "text-anchor": "middle" }, `${v}%`)); });
  sets.forEach((s, i) => {
    const y0 = TOP + i * (gh + GG);
    const g = sv("g", { class: "row-hit", tabindex: 0 });
    g.append(sv("rect", { x: 0, y: y0 - 8, width: W, height: gh + 16, rx: 8, class: s.id === S.sel ? "row-sel" : "", fill: s.id === S.sel ? undefined : "transparent" }));
    g.append(sv("text", { x: 4, y: y0 + gh / 2 - 2, class: "lab" }, s.label));
    g.append(sv("text", { x: 4, y: y0 + gh / 2 + 15, class: "small" }, s.detail));
    BARS.forEach(([pol, c], j) => {
      const y = y0 + j * (BH + BG), v = s.policies[pol] && s.policies[pol].saved_pct;
      if (v === undefined || v === null) { g.append(sv("text", { x: LW + 4, y: y + BH - 3, fill: css("--muted"), class: "small" }, "not run in this setting")); return; }
      const w = Math.max(2, X(v) - LW);
      g.append(sv("path", { d: rbar(LW, y, w, BH), fill: css(c) }));
      g.append(sv("text", { x: LW + w + 6, y: y + BH - 3, class: "val" }, `${fmt(v)}%`));
    });
    const o = s.policies.oracle && s.policies.oracle.saved_pct;
    if (o !== undefined && o !== null) g.append(sv("line", { x1: X(o), x2: X(o), y1: y0 - 3, y2: y0 + gh + 3, stroke: css("--ink"), "stroke-width": 2 }));
    hover(g, () => [s.label, ...BARS.map(([pol, , name]) => `${name}: ${s.policies[pol] ? "−" + fmt(s.policies[pol].saved_pct) + "% writes" : "not run"}`), o !== undefined ? `perfect admission: −${fmt(o)}%` : "", "click for details"]);
    const pick = () => { S.sel = s.id; renderWearChart(); renderDetail(); };
    g.addEventListener("click", pick); g.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") pick(); });
    svg.append(g);
  });
  box.append(svg);
}

function renderDetail() {
  const box = $("#wear-detail"); box.replaceChildren();
  if (!S.R) return;
  const s = set(S.sel) || S.R.settings[0];
  box.append(el("h2", {}, s.label), el("div", { class: "det-sub" }, `${s.detail} · ${s.source}`));
  const both = s.policies.reuse_int8 || {};
  const big = el("div", { class: "det-big" });
  const b1 = el("div"); b1.append(el("b", {}, `−${fmt(both.saved_pct)}%`), el("span", {}, "SSD writes, reuse-aware + int8"));
  const b2 = el("div");
  if (s.kind === "counts") b2.append(el("b", {}, `${fmt(both.hits_kept_pct)}%`), el("span", {}, "of SSD reloads kept"));
  else b2.append(el("b", {}, `${sign(both.slowdown_pct)}%`), el("span", {}, `latency (±${fmt(both.slowdown_err, 0)} noise)`));
  big.append(b1, b2); box.append(big);
  const t = el("table"); const hr = el("tr");
  hr.append(el("th", {}, "policy"), el("th", { class: "num" }, "writes"), el("th", { class: "num" }, s.kind === "counts" ? "reloads kept" : "latency"));
  t.append(hr);
  Object.keys(POL).forEach((k) => {
    const p = s.policies[k]; if (!p) return;
    const tr = el("tr"); const nm = el("td"); const n = el("span", { class: "pname" });
    const sw = el("i", { class: "sw" });
    if (POL[k].fam === "oracle") { sw.style.border = "1.5px dashed var(--ink)"; sw.style.background = "none"; } else sw.style.background = `var(${FAMC[POL[k].fam]})`;
    n.append(sw, document.createTextNode(POL[k].name)); nm.append(n); tr.append(nm);
    tr.append(el("td", { class: "num" }, k === "write_through" ? "baseline" : `−${fmt(p.saved_pct)}%`));
    const third = s.kind === "counts" ? (p.hits_kept_pct == null ? "–" : `${fmt(p.hits_kept_pct)}%`) : (p.slowdown_pct == null ? "–" : `${sign(p.slowdown_pct)}%`);
    tr.append(el("td", { class: "num" }, third)); t.append(tr);
  });
  box.append(t);
  box.append(el("p", { class: "note" }, s.kind === "counts"
    ? "Real chats end early, so even more saved memory is never read again. The Bayesian predictor's cost shows here: it skips some memory that is needed later. See tab 3 for the learned predictor."
    : "Latency changes are within the run-to-run noise. Never saving to the SSD removes all writes but recomputes every returning chat (up to +43% latency with long documents)."));
}

function initTradeoff() {
  const sel = $("#to-set");
  if (!S.R || sel.options.length) return;
  S.R.settings.filter((s) => s.kind === "measured").forEach((s) => sel.append(el("option", { value: s.id }, s.label + " · " + s.detail)));
  sel.addEventListener("input", renderTradeoff);
}
function renderTradeoff() {
  const box = $("#to-chart"); box.replaceChildren();
  if (!S.R) return;
  const s = set($("#to-set").value) || S.R.settings[0];
  const pts = Object.keys(POL).filter((k) => s.policies[k] && s.policies[k].slowdown_pct != null).map((k) => ({ k, ...s.policies[k] }));
  const W = W0(box, 420), H = 330, L = 74, R = 70, T = 16, B = 42;
  const ys = pts.flatMap((p) => [p.slowdown_pct - (p.slowdown_err || 0), p.slowdown_pct + (p.slowdown_err || 0)]);
  const ylo = Math.min(-10, ...ys) - 2, yhi = Math.max(10, ...ys) + 2;
  const X = (v) => L + (W - L - R) * v / 100, Y = (v) => T + (H - T - B) * (yhi - v) / (yhi - ylo);
  const svg = sv("svg", { width: W, height: H });
  svg.append(sv("rect", { x: L, y: Y(5), width: W - L - R, height: Y(-5) - Y(5), fill: css("--page") }));
  [0, 25, 50, 75, 100].forEach((v) => { svg.append(sv("line", { x1: X(v), x2: X(v), y1: T, y2: H - B, class: "gridline" })); svg.append(sv("text", { x: X(v), y: H - B + 16, "text-anchor": "middle" }, `${v}%`)); });
  const step = (yhi - ylo) > 40 ? 10 : 5;
  for (let v = Math.ceil(ylo / step) * step; v <= yhi; v += step) {
    svg.append(sv("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: "gridline", "stroke-width": v === 0 ? 1.5 : 1 }));
    svg.append(sv("text", { x: L - 6, y: Y(v) + 4, "text-anchor": "end" }, `${sign(v, 0)}%`));
  }
  svg.append(sv("text", { x: (L + W - R) / 2, y: H - 6, "text-anchor": "middle" }, "SSD writes saved vs write-through →"));
  svg.append(sv("text", { x: 16, y: (T + H - B) / 2, "text-anchor": "middle", transform: `rotate(-90 16 ${(T + H - B) / 2})` }, "latency change (lower = faster)"));
  const placed = [];
  pts.sort((a, b) => a.saved_pct - b.saved_pct).forEach((p) => {
    const c = css(FAMC[POL[p.k].fam]), x = X(p.saved_pct), y = Y(p.slowdown_pct);
    if (p.slowdown_err) svg.append(sv("line", { x1: x, x2: x, y1: Y(p.slowdown_pct + p.slowdown_err), y2: Y(p.slowdown_pct - p.slowdown_err), stroke: c, "stroke-width": 1.5, opacity: 0.6 }));
    const g = sv("g");
    g.append(sv("circle", { cx: x, cy: y, r: 14, fill: "transparent" }));
    const orc = POL[p.k].fam === "oracle";
    g.append(sv("circle", { cx: x, cy: y, r: 6, fill: orc ? css("--surface") : c, stroke: orc ? css("--ink") : css("--surface"), "stroke-width": 2 }));
    const near = placed.some(([px, py]) => Math.abs(px - x) < 70 && Math.abs(py - (y - 8)) < 14);
    const ly = near ? y + 18 : y - 8;
    placed.push([x, ly]);
    g.append(sv("text", { x: x + 9, y: ly, class: "small" }, POL[p.k].short));
    hover(g, [POL[p.k].name, `${fmt(p.saved_pct)}% fewer SSD writes`, `latency ${sign(p.slowdown_pct)}% (±${fmt(p.slowdown_err, 1)})`]);
    svg.append(g);
  });
  box.append(svg);
}

// ================================================================== 3 PREDICTOR
const TS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
function renderPred() {
  const box = $("#pr-chart"); box.replaceChildren();
  const cards = $("#pr-cards"); cards.replaceChildren();
  const imp = $("#pr-imp"); imp.replaceChildren();
  const lg = $("#pr-legend"); lg.replaceChildren();
  const ti = +$("#pr-t").value, t = TS[ti];
  $("#pr-t-v").textContent = `${t.toFixed(1)}${t === 0.5 ? " (default)" : ""}`;
  const P = S.R && S.R.predictor;
  if (!P) { box.append(el("p", { class: "muted" }, "Predictor experiment not run yet: python -m kvwear.predictor_experiment")); return; }
  const kind = $("#pr-kind").value, d = P.workloads[kind];
  if (!d) return;
  const s = d.summary;
  [["--s1", "Bayesian predictor"], ["--s3", "Learned predictor"], ["--s2", "Learned + budget controller"]].forEach(([c, n]) => { const sp = el("span"); const sw = el("i", { class: "sw" }); sw.style.background = `var(${c})`; sp.append(sw, document.createTextNode(n)); lg.append(sp); });
  const W = W0(box, 420), H = 380, L = 52, R = 20, T = 14, B = 44;
  const X = (v) => L + (W - L - R) * v / 105, Y = (v) => T + (H - T - B) * (105 - v) / 105;
  const svg = sv("svg", { width: W, height: H });
  [0, 25, 50, 75, 100].forEach((v) => {
    svg.append(sv("line", { x1: X(v), x2: X(v), y1: T, y2: H - B, class: "gridline" })); svg.append(sv("text", { x: X(v), y: H - B + 16, "text-anchor": "middle" }, `${v}%`));
    svg.append(sv("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: "gridline" })); svg.append(sv("text", { x: L - 6, y: Y(v) + 4, "text-anchor": "end" }, `${v}%`));
  });
  svg.append(sv("text", { x: (L + W - R) / 2, y: H - 6, "text-anchor": "middle" }, "SSD writes (% of saving everything) — fewer is better ←"));
  svg.append(sv("text", { x: 14, y: (T + H - B) / 2, "text-anchor": "middle", transform: `rotate(-90 14 ${(T + H - B) / 2})` }, "SSD reloads kept (% of perfect) ↑"));
  const curve = (pre, c) => {
    const pts = TS.map((tt) => s[`${pre}@${tt}/fp16`]).filter(Boolean);
    svg.append(sv("polyline", { points: pts.map((p) => `${X(100 * p.writes)},${Y(100 * p.hits)}`).join(" "), fill: "none", stroke: css(c), "stroke-width": 2 }));
    TS.forEach((tt, i) => {
      const p = s[`${pre}@${tt}/fp16`]; if (!p) return;
      const g = sv("g");
      g.append(sv("circle", { cx: X(100 * p.writes), cy: Y(100 * p.hits), r: 12, fill: "transparent" }));
      g.append(sv("circle", { cx: X(100 * p.writes), cy: Y(100 * p.hits), r: i === ti ? 8 : 4.5, fill: i === ti ? css("--surface") : css(c), stroke: css(c), "stroke-width": i === ti ? 3 : 1.5 }));
      hover(g, [`threshold ${tt}`, pre === "reuse" ? "Bayesian predictor" : "Learned predictor", `${fmt(100 * p.writes)}% of the writes`, `${fmt(100 * p.hits)}% of the reloads kept`, `${sign(100 * p.recomp)}% recomputed words vs perfect`]);
      g.addEventListener("click", () => { $("#pr-t").value = i; renderPred(); });
      svg.append(g);
    });
  };
  curve("reuse", "--s1"); curve("learned", "--s3");
  const bud = [0.2, 0.3, 0.4, 0.5].map((b) => [b, s[`budget@${b}/fp16`]]).filter(([, p]) => p);
  bud.forEach(([b, p]) => {
    const g = sv("g");
    g.append(sv("rect", { x: X(100 * p.writes) - 5, y: Y(100 * p.hits) - 5, width: 10, height: 10, fill: css("--s2"), stroke: css("--surface"), "stroke-width": 1.5 }));
    g.append(sv("text", { x: X(100 * p.writes) + 8, y: Y(100 * p.hits) + 14, class: "small" }, `budget ${b * 100}%`));
    hover(g, [`budget: write ≤${b * 100}% of evictions`, `${fmt(100 * p.writes)}% of the writes`, `${fmt(100 * p.hits)}% of the reloads kept`]);
    svg.append(g);
  });
  const star = (p, lab, c) => {
    if (!p) return;
    const x = X(100 * p.writes), y = Y(100 * p.hits), r = 9;
    const d = Array.from({ length: 10 }, (_, i) => { const a = Math.PI / 5 * i - Math.PI / 2, rr = i % 2 ? r * 0.45 : r; return `${i ? "L" : "M"}${x + rr * Math.cos(a)},${y + rr * Math.sin(a)}`; }).join("") + "Z";
    hover(svg.appendChild(sv("path", { d, fill: c })), [lab, `${fmt(100 * p.writes)}% of the writes`, `${fmt(100 * p.hits)}% of the reloads`]);
    svg.append(sv("text", { x: x + 12, y: y + 4, class: "small" }, lab));
  };
  star(s.oracle, "oracle (perfect)", css("--ink"));
  const wt = s.write_through; if (wt) { svg.append(sv("rect", { x: X(100) - 5, y: Y(100 * wt.hits) - 5, width: 10, height: 10, transform: `rotate(45 ${X(100)} ${Y(100 * wt.hits)})`, fill: css("--base") })); svg.append(sv("text", { x: X(100) - 10, y: Y(100 * wt.hits) + 20, "text-anchor": "end", class: "small" }, "save everything")); }
  box.append(svg);

  const r = s[`reuse@${t}/fp16`], l = s[`learned@${t}/fp16`], o = s.oracle;
  const cmp = el("div", { class: "cmp" });
  [[r, "--s1", "Bayesian"], [l, "--s3", "Learned"]].forEach(([p, c, n]) => {
    const dv = el("div"); const tt = el("div", { class: "t" }); const sw = el("i", { class: "sw" }); sw.style.background = `var(${c})`; tt.append(sw, document.createTextNode(n));
    dv.append(tt, el("b", {}, `−${fmt(100 * (1 - p.writes))}%`), el("small", {}, "SSD writes"), el("b", {}, `${fmt(100 * p.hits)}%`), el("small", {}, "reloads kept"));
    cmp.append(dv);
  });
  cards.append(cmp);
  const hitsAt = (pre, w) => {
    const pts = TS.map((tt) => s[`${pre}@${tt}/fp16`]).filter(Boolean).map((q) => [q.writes, q.hits]).sort((a, b) => a[0] - b[0]);
    for (let i = 0; i + 1 < pts.length; i++) { const [w0, h0] = pts[i], [w1, h1] = pts[i + 1]; if (w0 <= w && w <= w1) return w1 > w0 ? h0 + (h1 - h0) * (w - w0) / (w1 - w0) : h0; }
    return null;
  };
  const same = hitsAt("learned", r.writes);
  if (same !== null) cards.append(el("p", { class: "note", style: "color:var(--ink)" },
    `Fair comparison at the same write volume (${fmt(100 * r.writes)}%): Bayesian keeps ${fmt(100 * r.hits)}% of reloads, learned ${fmt(100 * same)}% (${sign(100 * (same - r.hits), 0)} points).`));
  cards.append(el("p", { class: "note" }, `Perfect admission: −${fmt(100 * (1 - o.writes))}% writes with 100% of reloads. ${d.slices} ${kind === "wildchat" ? "slices of 120 real conversations" : "synthetic seeds"}; the models are trained on different conversations than they are tested on.`));

  const ent = Object.entries(d.importance).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  const NAMES = { p_bayes: "Bayesian estimate", log_turn: "turn number", has_doc: "pasted a document", log_idle: "idle time", shared: "shared by chats", live: "still in a context", rel_pos: "position in prompt", log_blocks: "prompt length", log_age: "block age", log_uses: "times requested" };
  const iw = W0(imp, 280), ih = ent.length * 22 + 8, mid = iw * 0.58, span = iw * 0.28;
  const mx = Math.max(...ent.map(([, v]) => Math.abs(v)), 0.1);
  const isv = sv("svg", { width: iw, height: ih });
  isv.append(sv("line", { x1: mid, x2: mid, y1: 0, y2: ih, stroke: css("--axis") }));
  ent.forEach(([f, v], i) => {
    const y = 4 + i * 22, w = span * v / mx;
    isv.append(sv("text", { x: 0, y: y + 13, class: "small" }, NAMES[f] || f));
    hover(isv.appendChild(sv("path", { d: rbar(mid, y, w, 14), fill: v >= 0 ? css("--s3") : css("--s2") })), [NAMES[f] || f, `weight ${sign(v, 2)}`, v >= 0 ? "more → more likely re-read" : "more → less likely re-read"]);
    isv.append(sv("text", { x: v >= 0 ? mid + w + 4 : mid + w - 4, y: y + 12, "text-anchor": v >= 0 ? "start" : "end", class: "small" }, sign(v, 1)));
  });
  imp.append(isv);
}
["#pr-t", "#pr-kind"].forEach((q) => $(q).addEventListener("input", renderPred));

// ================================================================== 4 QUANTIZATION
function renderFormats() {
  const box = $("#formats"); box.replaceChildren();
  const q = (S.R && S.R.quality) || {};
  const opt = set("opt256");
  const saved = (pol) => (opt && opt.policies[pol] ? opt.policies[pol].saved_pct : null);
  const F = [
    { k: "fp16", bytes: "2 bytes per number", rel: 1, top: 100, ppl: 0, saved: 0, badge: "exact" },
    { k: "int8", bytes: "1 byte + 1 scale per 64 numbers", rel: (1 + 2 / 64) / 2, top: q.int8 && q.int8.top1_pct, ppl: q.int8 && q.int8.ppl_delta_pct, saved: saved("spill_int8"), badge: "used by kvwear", pick: true },
    { k: "int4", bytes: "½ byte + scale and minimum per 64", rel: (0.5 + 4 / 64) / 2, top: q.int4 && q.int4.top1_pct, ppl: q.int4 && q.int4.ppl_delta_pct, saved: saved("spill_int4"), badge: "aggressive" },
  ];
  F.forEach((f) => {
    const c = el("div", { class: `fmt${f.pick ? " pick" : ""}` });
    const n = el("div", { class: "name" }); n.append(el("b", {}, f.k), el("span", { class: `badge${f.pick ? " pick" : ""}` }, f.badge));
    c.append(n, el("div", { class: "bytes" }, f.bytes));
    const row = (l, v) => { const r = el("div", { class: "row" }); r.append(el("span", {}, l), el("b", {}, v)); return r; };
    c.append(row("one memory block (64 words, OPT-1.3B)", `${fmt(12 * f.rel, 1)} MiB`));
    const m = el("div", { class: "meter" }); const i = el("i"); i.style.width = `${100 * f.rel}%`; i.style.background = f.pick ? "var(--s3)" : "var(--base)"; m.append(i); c.append(m);
    c.append(row("same next word as exact", f.top == null ? "–" : `${fmt(f.top, 1)}%`));
    c.append(row("perplexity change", f.ppl == null ? "–" : f.ppl === 0 ? "0" : `+${fmt(f.ppl, 2)}%`));
    c.append(row("SSD writes saved (alone)", f.saved == null ? "–" : f.saved === 0 ? "baseline" : `−${fmt(f.saved)}%`));
    box.append(c);
  });
}

function recordedLadder() {
  const g = S.R && S.R.gpu; if (!g || !g.ladder) return [];
  const m = $("#q-method").value;
  const rows = g.ladder.filter((k) => k.method === m && k.variant !== null && k.variant !== undefined)
    .map((k) => ({ key: `v${k.variant}`, stage: k.variant, gbps: k.gbps, rec: true, name: k.op }));
  const t = g.ladder.find((k) => k.method === m && /torch|pytorch/i.test(k.op));
  if (t) rows.push({ key: "torch", stage: -1, gbps: t.gbps, rec: true, name: t.op });
  return rows;
}
function renderQuant() {
  const box = $("#q-chart"); box.replaceChildren();
  const rows = S.quant.length ? S.quant : recordedLadder();
  const live = S.quant.length > 0;
  const peak = S.device ? S.device.peak_gbps : 188;
  const W = W0(box, 380), LW = 120, R = 130, BH = 24, G = 9, TOP = 24;
  const vmax = Math.max(peak, ...rows.map((r) => r.gbps), 1) * 1.05, H = TOP + rows.length * (BH + G) + 22;
  const X = (v) => LW + (W - LW - R) * v / vmax;
  const svg = sv("svg", { width: W, height: H });
  [0, 50, 100, 150, 200].filter((v) => v <= vmax).forEach((v) => { svg.append(sv("line", { x1: X(v), x2: X(v), y1: TOP - 4, y2: H - 20, class: "gridline" })); svg.append(sv("text", { x: X(v), y: H - 4, "text-anchor": "middle" }, `${v}`)); });
  svg.append(sv("text", { x: W - 4, y: H - 4, "text-anchor": "end" }, "GB/s"));
  rows.forEach((r, i) => {
    const y = TOP + i * (BH + G);
    svg.append(sv("text", { x: LW - 10, y: y + BH / 2 + 5, "text-anchor": "end", class: "lab" }, r.key === "torch" ? "plain PyTorch" : r.key));
    const w = Math.max(2, X(r.gbps) - LW);
    const color = r.key === "torch" ? css("--base") : css(`--r${Math.max(0, r.stage)}`);
    hover(svg.appendChild(sv("path", { d: rbar(LW, y, w, BH, 5), fill: color, opacity: live ? 1 : 0.55 })), [`${fmt(r.gbps, 1)} GB/s`, r.name, live ? (r.identical ? "identical to the CPU, byte for byte" : "") : "recorded run"]);
    svg.append(sv("text", { x: LW + w + 8, y: y + BH / 2 + 5, class: "val" }, `${fmt(r.gbps)} GB/s${r.identical ? " ✓" : ""}`));
  });
  const px = X(peak);
  svg.append(sv("line", { x1: px, x2: px, y1: 14, y2: H - 20, stroke: css("--ink"), "stroke-width": 1.5, "stroke-dasharray": "4 3" }));
  svg.append(sv("text", { x: px, y: 11, "text-anchor": "middle", class: "val" }, `memory limit ${fmt(peak)} GB/s`));
  box.append(svg);
  const v0 = rows.find((r) => r.key === "v0"), v4 = rows.find((r) => r.key === "v4"), tq = rows.find((r) => r.key === "torch");
  const hero = $("#q-hero"); hero.replaceChildren();
  if (v4) {
    hero.append(document.createTextNode(`${fmt(v4.gbps)} GB/s`));
    if (v0) hero.append(el("small", {}, `${fmt(v4.gbps / v0.gbps)}× faster than the naive kernel`));
    if (tq) hero.append(el("small", {}, `${fmt(v4.gbps / tq.gbps)}× faster than plain PyTorch`));
    hero.append(el("small", {}, `${fmt(100 * v4.gbps / peak)}% of the GPU memory's limit${live ? "" : " · recorded"}`));
    if (live && rows.filter((r) => r.identical !== null && r.identical !== undefined).every((r) => r.identical)) hero.append(el("small", { style: "color:var(--good)" }, "✓ every version gives exactly the CPU's bytes"));
  }
}
$("#q-method").addEventListener("input", () => { S.quant = []; renderQuant(); });

function stream(name, params, btn, status, onEvent) {
  const es = new EventSource(`/api/run/${name}?${new URLSearchParams(params)}`);
  btn.disabled = true; status.classList.remove("err"); status.textContent = "starting…";
  const done = () => { es.close(); btn.disabled = false; };
  es.onmessage = (m) => {
    const ev = JSON.parse(m.data);
    if (ev.type === "status") status.textContent = ev.text;
    else if (ev.type === "busy" || ev.type === "error") { status.textContent = ev.text; status.classList.add("err"); }
    else if (ev.type === "end") { if (!status.classList.contains("err")) status.textContent = "done"; done(); }
    else onEvent(ev);
  };
  es.onerror = () => { if (btn.disabled) { status.textContent = "connection lost"; status.classList.add("err"); done(); } };
}
$("#q-run").addEventListener("click", () => {
  S.quant = []; $("#q-chart").classList.add("stale");
  stream("quant", { method: $("#q-method").value, size: $("#q-size").value }, $("#q-run"), $("#q-status"), (ev) => {
    $("#q-chart").classList.remove("stale");
    if (ev.type === "row") { S.quant.push(ev); renderQuant(); }
  });
});

// ================================================================== 5 GPU
const MODELMAP = { "qwen2.5-0.5b": "qwen", "opt-1.3b": "opt", "llama-3-8b": "llama" };
const mkey = (m) => Object.keys(MODELMAP).find((k) => m.toLowerCase().startsWith(k));
function renderGpuKpis() {
  const box = $("#gpu-kpis"); box.replaceChildren();
  const g = S.R && S.R.gpu; if (!g) return;
  const lad = (g.ladder || []).filter((k) => k.method === "int8");
  const v4 = lad.find((k) => k.variant === 4), v0 = lad.find((k) => k.variant === 0);
  const asm = g.assembly || [];
  const sp = ["fp16", "int8", "int4"].map((m) => { const c = asm.find((a) => a.method === m && /CPU/.test(a.impl)), u = asm.find((a) => a.method === m && /CUDA/.test(a.impl)); return c && u ? c.time_ms / u.time_ms : null; }).filter(Boolean);
  const ov = g.overlap || [], ser = ov.find((o) => o.schedule === "serial"), gs = ov.find((o) => o.schedule === "gpu-stream");
  const at = g.attention || [];
  let best = 0;
  Object.keys(MODELMAP).forEach((k) => { const rs = at.filter((r) => r.model.toLowerCase().startsWith(k)); const sd = rs.find((r) => /SDPA fp16/.test(r.impl) && !/dequant/i.test(r.impl)); const kv = rs.filter((r) => /paged int8/.test(r.impl)); if (sd && kv.length) best = Math.max(best, sd.time_us / Math.min(...kv.map((r) => r.time_us))); });
  const gen = (g.generate || []).slice(-1)[0];
  const tiles = [
    [v4 ? `${fmt(v4.gbps)} GB/s` : "–", "int8 compression kernel", v4 && v0 ? `${fmt(v4.gbps / v0.gbps)}× the naive version` : ""],
    [sp.length ? `${fmt(Math.min(...sp))}–${fmt(Math.max(...sp))}×` : "–", "faster reload into the GPU", "one copy + one kernel instead of CPU decode"],
    [gs ? `${sign(gs.total_overhead_pct, 0)}%` : "–", "cost of compressing during inference", ser ? `own CUDA stream; blocking: ${sign(ser.total_overhead_pct, 0)}%` : ""],
    [best ? `${fmt(best, 1)}×` : "–", "attention vs PyTorch at 32K", "reads int8 directly, tensor cores"],
    [gen ? `${fmt(gen.speedup, 2)}×` : "–", "faster chatbot decode", gen ? `at ${fmt(gen.context)} words, half the memory` : ""],
  ];
  tiles.forEach(([v, l, s]) => { const k = el("div", { class: "kpi" }); k.append(el("div", { class: "v" }, v), el("div", { class: "l" }, l), el("div", { class: "s" }, s)); box.append(k); });
}
function initAttn() {
  const sel = $("#at-model");
  if (!S.R || !S.R.gpu || sel.options.length) return;
  [...new Set((S.R.gpu.attention || []).map((r) => r.model))].forEach((m) => sel.append(el("option", { value: m }, m)));
  sel.addEventListener("input", renderAttn);
}
function renderAttn() {
  const box = $("#at-chart"); box.replaceChildren();
  const g = S.R && S.R.gpu; if (!g) return;
  const model = $("#at-model").value;
  const live = S.liveAttn[mkey(model) || ""];
  const rows = live || (g.attention || []).filter((r) => r.model === model).map((r) => ({ name: r.impl, us: r.time_us, err: r.rel_err_vs_fp32 }));
  const sdpa = rows.find((r) => /SDPA/.test(r.name) && !/dequant/i.test(r.name));
  if (!sdpa) return;
  const data = rows.map((r) => ({ ...r, x: sdpa.us / r.us, stage: (r.name.match(/v(\d)/) || [])[1] }));
  const W = W0(box, 380), LW = Math.min(300, W * 0.42), R = 110, BH = 22, G = 7, TOP = 6;
  const vmax = Math.max(...data.map((d) => d.x)) * 1.08, H = TOP + data.length * (BH + G) + 22;
  const X = (v) => LW + (W - LW - R) * v / vmax;
  const svg = sv("svg", { width: W, height: H });
  for (let v = 0; v <= vmax; v += vmax > 8 ? 2 : 1) { svg.append(sv("line", { x1: X(v), x2: X(v), y1: TOP, y2: H - 20, class: "gridline" })); svg.append(sv("text", { x: X(v), y: H - 4, "text-anchor": "middle" }, `${v}×`)); }
  data.forEach((d, i) => {
    const y = TOP + i * (BH + G);
    svg.append(sv("text", { x: LW - 10, y: y + BH / 2 + 5, "text-anchor": "end", class: d.stage ? "lab" : "" }, d.name.replace("kvwear ", "").replace(" (unfused int8)", "")));
    const w = Math.max(2, X(d.x) - LW);
    const c = d.stage ? css(`--r${Math.min(4, +d.stage - 1)}`) : css("--base");
    hover(svg.appendChild(sv("path", { d: rbar(LW, y, w, BH), fill: c })), [`${fmt(d.x, 1)}× PyTorch's speed`, d.name, `${fmtUs(d.us)} per layer per word`, d.err != null ? `error vs fp32: ${d.err.toExponential(1)}` : ""]);
    svg.append(sv("text", { x: LW + w + 8, y: y + BH / 2 + 5, class: "val" }, `${fmt(d.x, 1)}×  ${fmtUs(d.us)}`));
  });
  box.append(svg);
  $("#at-note").textContent = live ? "Live measurement just now." : "Recorded run (plugged in for the MHA kernels; tensor-core rows measured on battery). Press Re-measure live for this machine's current numbers.";
}
$("#at-run").addEventListener("click", () => {
  const model = $("#at-model").value, key = mkey(model);
  if (!key) return;
  const rows = [];
  stream("attention", { model: MODELMAP[key], tokens: 32768 }, $("#at-run"), $("#at-status"), (ev) => {
    if (ev.type === "row") { rows.push({ name: ev.name, us: ev.us, err: ev.err }); S.liveAttn[key] = rows.slice(); renderAttn(); }
  });
});

// ================================================================== 6 CHAT
const lane = (side, f) => $(`#g-${side} [data-f="${f}"]`);
function renderGenRec() {
  const box = $("#g-rec"); box.replaceChildren();
  const rows = (S.R && S.R.gpu && S.R.gpu.generate) || []; if (!rows.length) return;
  const W = W0(box, 360), H = 240, L = 44, R = 92, T = 14, B = 36;
  const xmax = Math.max(...rows.map((r) => r.context)), ymax = Math.max(...rows.map((r) => r.int8_decode_tok_s)) * 1.2;
  const X = (v) => L + (W - L - R) * v / xmax, Y = (v) => T + (H - T - B) * (1 - v / ymax);
  const svg = sv("svg", { width: W, height: H });
  [0, 8000, 16000, 24000, 32000].filter((v) => v <= xmax * 1.02).forEach((v) => { svg.append(sv("line", { x1: X(v), x2: X(v), y1: T, y2: H - B, class: "gridline" })); svg.append(sv("text", { x: X(v), y: H - B + 16, "text-anchor": "middle" }, v ? `${v / 1000}K` : "0")); });
  for (let v = 0; v <= ymax; v += 10) { svg.append(sv("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: "gridline" })); svg.append(sv("text", { x: L - 6, y: Y(v) + 4, "text-anchor": "end" }, `${v}`)); }
  svg.append(sv("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle" }, "prompt length (words)"));
  [["fp16_decode_tok_s", "--s2", "fp16 + PyTorch"], ["int8_decode_tok_s", "--s1", "int8 + kvwear"]].forEach(([k, c, n]) => {
    svg.append(sv("polyline", { points: rows.map((r) => `${X(r.context)},${Y(r[k])}`).join(" "), fill: "none", stroke: css(c), "stroke-width": 2 }));
    rows.forEach((r) => hover(svg.appendChild(sv("circle", { cx: X(r.context), cy: Y(r[k]), r: 4, fill: css(c) })), [`${fmt(r[k], 1)} words/s`, n, `${fmt(r.context)}-word prompt`, k.startsWith("int8") ? `${fmt(r.speedup, 2)}× faster · ${fmt(r.int8_kv_mb)} vs ${fmt(r.fp16_kv_mb)} MB` : ""]));
    const last = rows[rows.length - 1];
    svg.append(sv("text", { x: X(last.context) + 8, y: Y(last[k]) + 4, class: "val" }, n));
  });
  box.append(svg);
}
$("#g-run").addEventListener("click", () => {
  const st = { fp16: [], int8: [], kv: null };
  ["fp16", "int8"].forEach((s) => { lane(s, "text").textContent = ""; lane(s, "tok_s").textContent = "–"; lane(s, "kv").textContent = "–"; });
  const res = $("#g-result"); res.replaceChildren(el("span", { class: "muted" }, "Running…"));
  stream("generate", { context: $("#g-ctx").value, new: $("#g-new").value, question: $("#g-q").value }, $("#g-run"), $("#g-status"), (ev) => {
    if (ev.type === "meta") $("#g-status").textContent = `prompt: ${fmt(ev.context)} tokens`;
    if (ev.type === "kv") { lane("fp16", "kv").textContent = fmt(ev.fp16_mb); lane("int8", "kv").textContent = fmt(ev.int8_mb); st.kv = ev; }
    if (ev.type === "token") {
      const o = lane(ev.side, "text"); o.textContent = ev.text; o.scrollTop = o.scrollHeight;
      if (ev.ms !== null) { st[ev.side].push(ev.ms); lane(ev.side, "tok_s").textContent = fmt(ev.tok_s, 1); }
    }
    if (ev.type === "summary") {
      res.replaceChildren();
      const item = (b, s) => { const d = el("div", { class: "item" }); d.append(el("b", {}, b), el("span", {}, s)); return d; };
      res.append(el("div", { class: "big" }, `${fmt(ev.int8_tok_s / ev.fp16_tok_s, 2)}× faster`));
      res.append(item(`${fmt(ev.fp16_tok_s, 1)} → ${fmt(ev.int8_tok_s, 1)}`, "words per second"));
      if (st.kv) res.append(item(`${fmt(st.kv.fp16_mb)} → ${fmt(st.kv.int8_mb)} MB`, "chat memory on the GPU"));
      const n = Math.min(st.fp16.length, st.int8.length) + 1;
      if (ev.identical_prefix >= n) res.append(item(`all ${n}`, "words identical in both answers"));
      else res.append(item(`first ${ev.identical_prefix} words match`, "then int8 rounding flipped a near-tie between two words and the wording drifted"));
    }
  });
});

// ------------------------------------------------------------------ boot
function renderAll() {
  if (!S.R) return;
  initLifetime(); initTradeoff(); initAttn();
  renderFlow(); renderKpis(); renderLifetime(); renderWearChart(); renderDetail(); renderTradeoff();
  renderPred(); renderFormats(); renderQuant(); renderGpuKpis(); renderAttn(); renderGenRec();
}
addEventListener("resize", () => { clearTimeout(window.__rz); window.__rz = setTimeout(renderAll, 120); });
(async () => {
  try { S.R = await fetch("/api/results").then((r) => r.json()); } catch (e) { /* */ }
  try { S.device = (await fetch("/api/info").then((r) => r.json())).device; } catch (e) { /* */ }
  const u = new URLSearchParams(location.search);
  if (u.get("theme")) document.documentElement.dataset.theme = u.get("theme");
  const tabs = ["overview", "wear", "pred", "quant", "gpu", "chat"];
  openTab(tabs.includes(u.get("tab")) ? u.get("tab") : "overview");
  if (u.get("autorun")) { const b = document.querySelector(".panel:not([hidden]) .run"); if (b) b.click(); }
  pollStatus();
})();
