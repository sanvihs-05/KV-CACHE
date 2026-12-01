"use strict";
// kvwear live GPU dashboard: plain JS + SVG, no external libraries (works offline on stage).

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
const ramp = (i) => `var(--r${Math.max(0, Math.min(4, i))})`;

// ------------------------------------------------------------------ tooltip
const tip = $("#tip");
function showTip(evt, lines) {
  tip.replaceChildren();
  lines.forEach((ln, i) => {
    if (i === 0) tip.append(el("b", {}, ln));
    else if (Array.isArray(ln)) {
      const r = el("div", { class: "row" });
      const k = el("span", { class: "key" }); k.style.background = ln[0];
      r.append(k, document.createTextNode(ln[1]));
      tip.append(r);
    } else tip.append(el("div", { class: "row" }, ln));
  });
  tip.hidden = false;
  const x = Math.min(window.innerWidth - tip.offsetWidth - 12, evt.clientX + 14);
  const y = Math.min(window.innerHeight - tip.offsetHeight - 12, evt.clientY + 14);
  tip.style.left = `${x}px`; tip.style.top = `${y}px`;
}
const hideTip = () => { tip.hidden = true; };

// ------------------------------------------------------------------ theme + tabs
$("#theme").addEventListener("click", () => {
  const cur = document.documentElement.dataset.theme ||
    (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  document.documentElement.dataset.theme = cur === "dark" ? "light" : "dark";
  try { localStorage.setItem("kvw-theme", document.documentElement.dataset.theme); } catch (e) { /* private mode */ }
  rerenderAll();
});
try { const t = localStorage.getItem("kvw-theme"); if (t) document.documentElement.dataset.theme = t; } catch (e) { /* */ }

document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tabs button").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
  document.querySelectorAll(".panel").forEach((p) => { p.hidden = p.id !== `tab-${b.dataset.tab}`; });
  rerenderAll();
}));

// ------------------------------------------------------------------ state
const S = {
  device: null, saved: null, ceilings: null,
  quant: { rows: [], meta: null }, attn: { rows: [], meta: null },
  livePoints: [], streams: { base: null, schedules: [] }, occ: null,
  gen: null, tele: [],
};

// ------------------------------------------------------------------ SSE runner
function stream(name, params, btn, status, onEvent) {
  const q = new URLSearchParams(params).toString();
  const es = new EventSource(`/api/run/${name}?${q}`);
  btn.disabled = true; status.classList.remove("err"); status.textContent = "starting…";
  const t0 = performance.now();
  const finish = () => { es.close(); btn.disabled = false; };
  es.onmessage = (m) => {
    const ev = JSON.parse(m.data);
    if (ev.type === "status") status.textContent = ev.text;
    else if (ev.type === "busy" || ev.type === "error") { status.textContent = ev.text; status.classList.add("err"); }
    else if (ev.type === "end") {
      if (!status.classList.contains("err")) status.textContent = `done in ${fmt((performance.now() - t0) / 1000, 1)} s`;
      finish();
    } else onEvent(ev);
  };
  es.onerror = () => { if (!btn.disabled) return; status.textContent = "connection lost"; status.classList.add("err"); finish(); };
}

// ------------------------------------------------------------------ device + telemetry
async function loadInfo() {
  const r = await fetch("/api/info").then((x) => x.json());
  S.device = r.device; S.saved = r.saved;
  const d = r.device, box = $("#device");
  box.replaceChildren();
  box.append(el("b", {}, d.name), document.createTextNode(
    ` · sm_${d.cc.replace(".", "")} · ${d.sms} SMs · ${fmt(d.vram_gb, 1)} GB · ${fmt(d.l2_mb, 1)} MB L2 · ` +
    `DRAM ${fmt(d.peak_gbps)} GB/s spec · FP32 ${fmt(d.fp32_tflops_base, 1)} TFLOP/s @ base clock`));
  rerenderAll();
}

const TELE = [
  { k: "sm_mhz", lab: "SM clock", unit: "MHz", d: 0 },
  { k: "mem_mhz", lab: "Memory clock", unit: "MHz", d: 0 },
  { k: "util_pct", lab: "GPU utilization", unit: "%", d: 0, max: 100 },
  { k: "power_w", lab: "Board power", unit: "W", d: 1 },
  { k: "temp_c", lab: "Temperature", unit: "°C", d: 0 },
  { k: "mem_used_mb", lab: "VRAM used", unit: "MB", d: 0 },
];
function drawTele() {
  const box = $("#tele");
  if (!box.children.length) TELE.forEach((t) => {
    const tile = el("div", { class: "tile", id: `t-${t.k}` });
    tile.append(el("div", { class: "lab" }, t.lab), el("div", { class: "val" }), sv("svg", { viewBox: "0 0 100 26", preserveAspectRatio: "none" }));
    box.append(tile);
  });
  const last = S.tele[S.tele.length - 1] || {};
  TELE.forEach((t) => {
    const tile = $(`#t-${t.k}`);
    const v = last[t.k];
    const val = tile.querySelector(".val");
    val.replaceChildren(document.createTextNode(v === null || v === undefined ? "n/a" : fmt(v, t.d)), el("small", {}, t.unit));
    const pts = S.tele.map((s) => s[t.k]).filter((x) => typeof x === "number");
    const svg = tile.querySelector("svg"); svg.replaceChildren();
    if (pts.length > 1) {
      const lo = 0, hi = t.max || Math.max(...pts) * 1.15 || 1;
      const n = 90;
      const xy = pts.slice(-n).map((p, i, a) => `${(100 * (i + n - a.length) / (n - 1)).toFixed(2)},${(25 - 23 * (p - lo) / (hi - lo)).toFixed(2)}`);
      svg.append(sv("polyline", { points: xy.join(" "), fill: "none", stroke: css("--s1"), "stroke-width": 1.5, "vector-effect": "non-scaling-stroke" }));
    }
  });
  // a power profile (OS / laptop vendor) can pin the SM clock far below max under full load
  const busy = S.tele.slice(-8).filter((x) => x.util_pct > 50 && x.sm_max_mhz);
  const cap = $("#capped");
  if (busy.length) {
    const sm = Math.max(...busy.map((x) => x.sm_mhz)), mx = busy[0].sm_max_mhz;
    S.capped = sm < 0.6 * mx ? sm : null;
  }
  cap.hidden = !S.capped;
  if (S.capped) {
    cap.textContent = `⚠ GPU clock capped at ${fmt(S.capped)} MHz under load (power profile)`;
    cap.title = "Set Windows power mode to Best performance and the laptop's vendor app to Performance mode";
  }
  const ps = last.power_source, b = $("#power");
  if (ps) {
    b.hidden = false;
    b.textContent = ps === "battery" ? "⚠ On battery: GPU power-limited" : "✓ Plugged in";
    b.classList.toggle("warn", ps === "battery");
  }
}
async function pollTele() {
  try {
    const r = await fetch("/api/telemetry").then((x) => x.json());
    S.tele.push(r); if (S.tele.length > 120) S.tele.shift();
    drawTele();
  } catch (e) { /* server restarting */ }
  setTimeout(pollTele, 1000);
}

// ------------------------------------------------------------------ horizontal bar chart
// rows: {label, value, color, valueText, tip: [lines], mark}
function hbar(box, rows, opt = {}) {
  box.replaceChildren();
  if (!rows.length) { box.append(el("p", { class: "muted" }, opt.empty || "no data yet")); return; }
  const W = Math.max(320, box.clientWidth || 700);
  const LW = Math.min(300, W * 0.38), RW = 86, BH = 22, GAP = 8, TOP = opt.roof ? 22 : 6;
  const H = TOP + rows.length * (BH + GAP) + 22;
  const raw = Math.max(...rows.map((r) => r.value), opt.roof ? opt.roof.value : 0) * 1.04;
  const step = niceStep(raw / 4), vmax = Math.ceil(raw / step) * step;
  const x = (v) => LW + (W - LW - RW) * (v / vmax);
  const svg = sv("svg", { width: W, height: H, role: "img", "aria-label": opt.title || "bar chart" });
  for (let v = 0; v <= vmax + 1e-9; v += step) {
    const gx = x(v);
    svg.append(sv("line", { x1: gx, x2: gx, y1: TOP - 4, y2: H - 20, class: "gridline" }));
    svg.append(sv("text", { x: gx, y: H - 6, "text-anchor": "middle" }, fmt(v, step < 1 ? 1 : 0)));
  }
  svg.append(sv("text", { x: W - 4, y: H - 6, "text-anchor": "end" }, opt.unit || ""));
  rows.forEach((r, i) => {
    const y = TOP + i * (BH + GAP);
    const g = sv("g", { tabindex: 0 });
    g.append(sv("text", { x: LW - 10, y: y + BH / 2 + 4, "text-anchor": "end" }, r.label));
    const w = Math.max(2, x(r.value) - LW);
    g.append(sv("path", { d: barPath(LW, y, w, BH, 4), fill: r.color }));
    g.append(sv("text", { x: LW + w + 6, y: y + BH / 2 + 4, class: "val-text" }, r.valueText));
    if (r.mark) g.append(sv("text", { x: LW + w + 6 + 7.2 * r.valueText.length + 8, y: y + BH / 2 + 4 }, r.mark));
    const hit = sv("rect", { x: 0, y: y - GAP / 2, width: W, height: BH + GAP, fill: "transparent" });
    g.prepend(hit);
    const on = (e) => { g.style.opacity = 1; showTip(e, r.tip || [r.label, r.valueText]); };
    g.addEventListener("pointermove", on);
    g.addEventListener("focus", (e) => { const b = g.getBoundingClientRect(); on({ clientX: b.left + LW, clientY: b.top }); });
    g.addEventListener("pointerleave", hideTip); g.addEventListener("blur", hideTip);
    svg.append(g);
  });
  if (opt.roof) {
    const rx = x(opt.roof.value);
    svg.append(sv("line", { x1: rx, x2: rx, y1: 12, y2: H - 20, stroke: css("--ink"), "stroke-width": 1.5, "stroke-dasharray": "4 3" }));
    svg.append(sv("text", { x: rx, y: 11, "text-anchor": "end", class: "val-text" }, opt.roof.label));
  }
  box.append(svg);
}
function niceStep(x) {
  const p = Math.pow(10, Math.floor(Math.log10(x))), m = x / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p;
}
function barPath(x, y, w, h, r) {   // rounded at the data end only (anchored to the baseline)
  r = Math.min(r, w / 2, h / 2);
  return `M${x},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h - r}Q${x + w},${y + h} ${x + w - r},${y + h}H${x}Z`;
}

const roofRead = () => (S.ceilings && S.ceilings.read_gbps) || (S.saved && S.saved.read_gbps) || null;

// ------------------------------------------------------------------ 1. quantize ladder
function renderQuant() {
  const rows = S.quant.rows.map((r) => ({
    label: r.name, value: r.gbps, color: r.kind === "baseline" ? "var(--base)" : ramp(r.stage),
    valueText: `${fmt(r.gbps, 0)} GB/s`, mark: r.identical === true ? "✓ = CPU bytes" : (r.identical === false ? "✗ differs" : ""),
    tip: [`${fmt(r.gbps, 1)} GB/s`, r.name, `time ${fmtUs(r.us)}`,
      S.device ? `${fmt(100 * r.gbps / S.device.peak_gbps, 0)}% of the ${fmt(S.device.peak_gbps)} GB/s theoretical DRAM peak` : "",
      r.identical === true ? "output byte-identical to the CPU codec" : (r.identical === false ? "output DIFFERS from CPU" : "PyTorch reference")].filter(Boolean),
  }));
  const roof = S.device ? S.device.peak_gbps : null;
  hbar($("#q-chart"), rows, { unit: "GB/s", roof: roof ? { value: roof, label: `theoretical DRAM peak ${fmt(roof)} GB/s` } : null,
    empty: "press Run on GPU" });
  const v0 = S.quant.rows.find((r) => r.key === "v0"), v4 = S.quant.rows.find((r) => r.key === "v4"),
    tq = S.quant.rows.find((r) => r.key === "torch");
  const hero = $("#q-hero");
  if (v4) {
    hero.replaceChildren(document.createTextNode(`${fmt(v4.gbps)} GB/s`));
    const parts = [];
    if (v0) parts.push(`${fmt(v4.gbps / v0.gbps, 0)}× the naive kernel`);
    if (tq) parts.push(`${fmt(v4.gbps / tq.gbps, 0)}× PyTorch ops`);
    if (roof) parts.push(`${fmt(100 * v4.gbps / roof)}% of DRAM peak`);
    hero.append(el("small", {}, parts.join(" · ")));
    const allSame = S.quant.rows.filter((r) => r.identical !== null).every((r) => r.identical);
    hero.append(el("small", { class: allSame ? "ok" : "" }, allSame ? "✓ every stage byte-identical to the CPU codec" : "✗ mismatch"));
  }
}
$("#q-run").addEventListener("click", () => {
  S.quant = { rows: [], meta: null };
  $("#q-chart").classList.add("stale");
  stream("quant", { method: $("#q-method").value, size: $("#q-size").value }, $("#q-run"), $("#q-status"), (ev) => {
    $("#q-chart").classList.remove("stale");
    if (ev.type === "meta") S.quant.meta = ev;
    if (ev.type === "row") {
      S.quant.rows.push(ev);
      S.livePoints = S.livePoints.filter((p) => p.id !== `q-${S.quant.meta.method}-${ev.key}`);
      S.livePoints.push({ id: `q-${S.quant.meta.method}-${ev.key}`, fam: ev.kind === "baseline" ? "base" : "quant",
        ai: ev.ai, gflops: ev.gflops, short: ev.key === "torch" ? "PyTorch" : ev.key, name: `quantize ${S.quant.meta.method} ${ev.name}` });
    }
    renderQuant();
  });
});

// ------------------------------------------------------------------ 2. attention
function renderAttn() {
  const sdpa = S.attn.rows.find((r) => r.key === "sdpa");
  const rows = S.attn.rows.map((r) => ({
    label: r.name, value: r.us, color: r.kind === "baseline" ? "var(--base)" : ramp(r.stage - 1),
    valueText: fmtUs(r.us), mark: sdpa && r.key !== "sdpa" ? `${fmt(sdpa.us / r.us, 1)}× vs SDPA` : "",
    tip: [fmtUs(r.us), r.name, `${fmt(r.gbps, 0)} GB/s effective`, `${fmt(r.gflops, 0)} GFLOP/s`,
      `rel. error vs fp32: ${r.err.toExponential(1)}`],
  }));
  hbar($("#a-chart"), rows, { unit: "µs", empty: "press Run on GPU" });
  const k = S.attn.rows.filter((r) => r.kind === "kvwear");
  const hero = $("#a-hero"), meta = $("#a-meta");
  if (k.length && sdpa) {
    const best = k.reduce((a, b) => (a.us < b.us ? a : b));
    hero.replaceChildren(document.createTextNode(`${fmt(sdpa.us / best.us, 1)}× faster`));
    const cuda = k.filter((r) => r.stage <= 3);
    const bc = cuda.length ? cuda.reduce((a, b) => (a.us < b.us ? a : b)) : null;
    hero.append(el("small", {}, `${best.name}: ${fmtUs(best.us)} vs PyTorch SDPA ${fmtUs(sdpa.us)}`));
    if (bc && best.stage >= 4) hero.append(el("small", {}, `tensor cores: ${fmt(bc.us / best.us, 1)}× over the best CUDA-core kernel (${bc.name.split(" ")[0]})`));
  }
  meta.replaceChildren();
  const m = S.attn.meta;
  if (m) [["context", `${fmt(m.tokens)} tokens`], ["query heads / KV heads", `${m.hq} / ${m.hkv} (GQA ${m.gqa}:1)`],
    ["head dim", m.d], ["KV read: fp16 → int8", `${fmt(m.fp16_mb, 1)} → ${fmt(m.int8_mb, 1)} MB`]].forEach(([a, b]) => {
    const d = el("div"); d.append(el("span", {}, a), el("b", {}, String(b))); meta.append(d);
  });
}
$("#a-run").addEventListener("click", () => {
  S.attn = { rows: [], meta: null };
  $("#a-chart").classList.add("stale");
  stream("attention", { model: $("#a-model").value, tokens: $("#a-tokens").value }, $("#a-run"), $("#a-status"), (ev) => {
    $("#a-chart").classList.remove("stale");
    if (ev.type === "meta") S.attn.meta = ev;
    if (ev.type === "row") {
      S.attn.rows.push(ev);
      const id = `a-${S.attn.meta.model}-${ev.key}`;
      S.livePoints = S.livePoints.filter((p) => p.id !== id);
      S.livePoints.push({ id, fam: ev.kind === "baseline" ? "base" : "attn", ai: ev.ai, gflops: ev.gflops,
        short: ev.key === "sdpa" ? "SDPA" : ev.key, name: `${S.attn.meta.model} ${ev.name}` });
    }
    renderAttn();
  });
});

// ------------------------------------------------------------------ 3. roofline
function renderRoof() {
  const box = $("#r-chart"); box.replaceChildren();
  const c = S.ceilings || S.saved;
  const tiles = $("#r-ceil"); tiles.replaceChildren();
  if (c) [["FP32 FMA", `${fmt(c.fp32_gflops / 1000, 2)}`, "TFLOP/s"], ["DRAM read", fmt(c.read_gbps), "GB/s"],
    ["spec DRAM", fmt(c.spec_gbps), "GB/s"], ["ridge point", fmt(c.fp32_gflops / c.read_gbps, 1), "FLOP/B"]].forEach(([a, b, u]) => {
    const t = el("div", { class: "tile" }); const v = el("div", { class: "val" }, b); v.append(el("small", {}, u));
    t.append(el("div", { class: "lab" }, a), v); tiles.append(t);
  });
  if (!c) { box.append(el("p", { class: "muted" }, "press Measure ceilings live")); return; }
  const W = Math.max(360, box.clientWidth || 800), H = 440, L = 58, R = 16, T = 34, B = 40;
  const x0 = Math.log10(0.1), x1 = Math.log10(3000), y0 = 0, y1 = Math.log10(3e4);
  const X = (v) => L + (W - L - R) * (Math.log10(v) - x0) / (x1 - x0);
  const Y = (v) => H - B - (H - T - B) * (Math.log10(Math.max(v, 1)) - y0) / (y1 - y0);
  const svg = sv("svg", { width: W, height: H, role: "img", "aria-label": "roofline" });
  [0.1, 1, 10, 100, 1000].forEach((v) => { svg.append(sv("line", { x1: X(v), x2: X(v), y1: T, y2: H - B, class: "gridline" })); svg.append(sv("text", { x: X(v), y: H - B + 16, "text-anchor": "middle" }, String(v))); });
  [1, 10, 100, 1000, 10000].forEach((v) => { svg.append(sv("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: "gridline" })); svg.append(sv("text", { x: L - 6, y: Y(v) + 4, "text-anchor": "end" }, v >= 1000 ? `${v / 1000}k` : String(v))); });
  svg.append(sv("text", { x: (L + W - R) / 2, y: H - 6, "text-anchor": "middle" }, "arithmetic intensity (FLOP per DRAM byte)"));
  svg.append(sv("text", { x: 14, y: (T + H - B) / 2, "text-anchor": "middle", transform: `rotate(-90 14 ${(T + H - B) / 2})` }, "GFLOP/s"));
  const roofPath = (bw, fl) => { const xs = [0.1, fl / bw, 3000]; return xs.map((a, i) => `${i ? "L" : "M"}${X(a)},${Y(Math.min(bw * a, fl))}`).join(""); };
  svg.append(sv("path", { d: roofPath(c.spec_gbps, c.spec_gflops), fill: "none", stroke: css("--muted"), "stroke-dasharray": "5 4", "stroke-width": 1.5 }));
  svg.append(sv("path", { d: roofPath(c.read_gbps, c.fp32_gflops), fill: "none", stroke: css("--ink"), "stroke-width": 2 }));
  svg.append(sv("text", { x: X(0.15), y: Y(c.read_gbps * 0.15) - 10, class: "val-text" }, `${fmt(c.read_gbps)} GB/s`));
  svg.append(sv("text", { x: X(800), y: Y(c.fp32_gflops) - 8, class: "val-text", "text-anchor": "middle" }, `${fmt(c.fp32_gflops / 1000, 2)} TFLOP/s FP32`));
  const col = { quant: css("--s1"), attn: css("--s2"), base: css("--base") };
  const dot = (p, live) => {
    const g = sv("g", { tabindex: 0 });
    const cx = X(Math.max(0.1, p.ai)), cy = Y(p.gflops);
    g.append(sv("circle", { cx, cy, r: 13, fill: "transparent" }));
    g.append(sv("circle", live ? { cx, cy, r: 5, fill: col[p.fam], stroke: css("--surface"), "stroke-width": 2 }
      : { cx, cy, r: 3.5, fill: "none", stroke: css("--muted"), "stroke-width": 1.2 }));
    if (live) g.append(sv("text", { x: cx + 8, y: cy + 4 }, p.short));
    const on = (e) => showTip(e, [`${fmt(p.gflops)} GFLOP/s`, p.name, `${fmt(p.ai, 2)} FLOP/byte`, live ? "measured now" : "last offline run"]);
    g.addEventListener("pointermove", on); g.addEventListener("pointerleave", hideTip);
    svg.append(g);
  };
  if (S.saved) S.saved.points.forEach((p) => dot({ ...p, fam: "base" }, false));
  S.livePoints.forEach((p) => dot(p, true));
  // legend
  const leg = [["measured roof", css("--ink"), "line"], ["spec roof", css("--muted"), "dash"], ["quantize (live)", col.quant, "dot"],
    ["decode attention (live)", col.attn, "dot"], ["PyTorch / fp16 baselines (live)", col.base, "dot"], ["last offline run", css("--muted"), "ring"]];
  let lx = L;
  leg.forEach(([t, c2, kind]) => {
    if (kind === "line" || kind === "dash") svg.append(sv("line", { x1: lx, x2: lx + 16, y1: 14, y2: 14, stroke: c2, "stroke-width": 2, "stroke-dasharray": kind === "dash" ? "4 3" : "" }));
    else svg.append(sv("circle", { cx: lx + 8, cy: 14, r: 4, fill: kind === "ring" ? "none" : c2, stroke: kind === "ring" ? c2 : "none" }));
    svg.append(sv("text", { x: lx + 21, y: 18 }, t));
    lx += 30 + t.length * 6.3;
  });
  box.append(svg);
}
$("#r-run").addEventListener("click", () => {
  stream("ceilings", {}, $("#r-run"), $("#r-status"), (ev) => {
    if (ev.type === "ceilings") { S.ceilings = ev; renderRoof(); renderQuant(); }
  });
});

// ------------------------------------------------------------------ 4. streams
function renderStreams() {
  const box = $("#s-chart"); box.replaceChildren();
  const sch = S.streams.schedules;
  if (!sch.length) { box.append(el("p", { class: "muted" }, "press Run on GPU")); return; }
  const W = Math.max(360, box.clientWidth || 900), LW = 150, R = 10, LANE = 20, GAPL = 6;
  const tmax = Math.max(...sch.flatMap((s) => s.spans.map((p) => p.b)));
  const X = (t) => LW + (W - LW - R) * t / tmax;
  const titles = { serial: "serial: synchronize, then encode", "cpu-thread": "CPU writer thread", "gpu-stream": "GPU writer on its own CUDA stream" };
  const colors = { prefill: css("--s1"), encode: css("--s2") };
  const svg = sv("svg", { width: W, height: 34 + sch.length * (2 * LANE + GAPL + 46) + 20 });
  let y = 8;
  [["model compute", colors.prefill], ["KV encode for the SSD", colors.encode]].forEach(([t, c], i) => {
    svg.append(sv("rect", { x: LW + i * 190, y, width: 14, height: 10, rx: 2, fill: c }));
    svg.append(sv("text", { x: LW + i * 190 + 20, y: y + 9 }, t));
  });
  y += 26;
  sch.forEach((s) => {
    const lanes = [...new Set(s.spans.map((p) => p.lane))].sort((a, b) => (a.startsWith("model") ? -1 : 1) - (b.startsWith("model") ? -1 : 1));
    const head = s.name === "cpu-thread"
      ? `model ${s.model_slowdown_pct >= 0 ? "+" : ""}${fmt(s.model_slowdown_pct, 1)}%, but encoding finishes ${fmt(s.total_overhead_pct, 0)}% late`
      : `${s.total_overhead_pct >= 0 ? "+" : ""}${fmt(s.total_overhead_pct, 1)}% vs model alone`;
    const tt = sv("text", { x: 0, y: y + 12 });
    tt.append(sv("tspan", { class: "val-text" }, titles[s.name] || s.name), sv("tspan", {}, `   ·   ${head}`));
    svg.append(tt);
    y += 20;
    (lanes.length ? lanes : ["model (default stream)"]).forEach((ln, li) => {
      svg.append(sv("text", { x: LW - 8, y: y + li * (LANE + GAPL) + 14, "text-anchor": "end" }, ln));
      svg.append(sv("line", { x1: LW, x2: W - R, y1: y + li * (LANE + GAPL) + LANE, y2: y + li * (LANE + GAPL) + LANE, class: "gridline" }));
    });
    s.spans.forEach((p) => {
      const li = Math.max(0, lanes.indexOf(p.lane));
      const r = sv("rect", { x: X(p.a), y: y + li * (LANE + GAPL), width: Math.max(1.5, X(p.b) - X(p.a) - 1), height: LANE, rx: 2, fill: colors[p.label] || css("--base") });
      r.addEventListener("pointermove", (e) => showTip(e, [`${fmt(p.b - p.a, 2)} ms`, `${p.label} on ${p.lane}`, `t = ${fmt(p.a, 1)}–${fmt(p.b, 1)} ms`]));
      r.addEventListener("pointerleave", hideTip);
      svg.append(r);
    });
    if (s.name === "cpu-thread") svg.append(sv("text", { x: LW, y: y + (LANE + GAPL) + 14 }, "writer: encodes on the CPU (not on a GPU lane), long after the model has finished"));
    y += 2 * (LANE + GAPL) + 20;
  });
  [0, 0.25, 0.5, 0.75, 1].forEach((f) => svg.append(sv("text", { x: X(tmax * f), y: y + 4, "text-anchor": f === 1 ? "end" : "middle" }, `${fmt(tmax * f, 0)} ms`)));
  box.append(svg);
}
$("#s-run").addEventListener("click", () => {
  S.streams = { base: null, schedules: [] };
  stream("overlap", { steps: 6 }, $("#s-run"), $("#s-status"), (ev) => {
    if (ev.type === "base") S.streams.base = ev.model_s;
    if (ev.type === "schedule") { S.streams.schedules.push(ev); renderStreams(); }
  });
});

// ------------------------------------------------------------------ 5. occupancy
function renderOcc() {
  const box = $("#o-table"); box.replaceChildren();
  if (!S.occ) { box.append(el("p", { class: "muted" }, "press Query the CUDA runtime")); return; }
  const t = el("table"), hd = el("tr");
  ["kernel", "block", "regs/thread", "spill B", "static smem", "blocks/SM", "warps/SM", "occupancy", "limited by"].forEach((h, i) =>
    hd.append(el("th", { class: i && i < 7 ? "num" : "" }, h)));
  t.append(hd);
  S.occ.forEach((r) => {
    const tr = el("tr");
    tr.append(el("td", {}, r.name), el("td", { class: "num" }, r.block), el("td", { class: "num" }, r.regs),
      el("td", { class: "num" }, r.local_bytes), el("td", { class: "num" }, r.static_smem ? `${fmt(r.static_smem / 1024, 1)} KB` : "0"),
      el("td", { class: "num" }, r.blocks_per_sm), el("td", { class: "num" }, r.warps_per_sm));
    const oc = el("td"); const bar = el("span", { class: "occbar" }); bar.style.width = `${Math.round(80 * r.occupancy)}px`;
    oc.append(bar, document.createTextNode(`${fmt(100 * r.occupancy)}%`)); tr.append(oc);
    const lim = el("td"); lim.append(el("span", { class: `pill${r.regs > 128 || r.local_bytes > 0 ? " hot" : ""}` }, r.limiter + (r.local_bytes > 0 ? " · spills" : "")));
    tr.append(lim); t.append(tr);
  });
  box.append(t);
}
$("#o-run").addEventListener("click", async () => {
  $("#o-run").disabled = true; $("#o-status").textContent = "querying…";
  try { S.occ = await fetch("/api/occupancy").then((x) => x.json()); $("#o-status").textContent = `${S.occ.length} kernels`; }
  catch (e) { $("#o-status").textContent = "failed"; }
  $("#o-run").disabled = false; renderOcc();
});

// ------------------------------------------------------------------ 6. generation race
function lane(side) { return $(side === "fp16" ? "#g-fp16" : "#g-int8"); }
function setLane(side, f, v) { const n = lane(side).querySelector(`[data-f="${f}"]`); n.textContent = v; return n; }
function renderGen() {
  const g = S.gen; const box = $("#g-chart"); box.replaceChildren();
  if (!g || (!g.ms.fp16.length && !g.ms.int8.length)) { box.append(el("p", { class: "muted" }, "press Generate")); return; }
  const W = Math.max(360, box.clientWidth || 800), H = 220, L = 46, R = 70, T = 12, B = 28;
  const n = Math.max(g.ms.fp16.length, g.ms.int8.length, 2);
  const all = [...g.ms.fp16, ...g.ms.int8]; const ymax = Math.max(...all) * 1.15;
  const X = (i) => L + (W - L - R) * i / (n - 1), Y = (v) => H - B - (H - T - B) * v / ymax;
  const svg = sv("svg", { width: W, height: H, role: "img", "aria-label": "per-token latency" });
  for (let i = 0; i <= 4; i++) { const v = ymax * i / 4; svg.append(sv("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: "gridline" })); svg.append(sv("text", { x: L - 6, y: Y(v) + 4, "text-anchor": "end" }, fmt(v, 0))); }
  svg.append(sv("text", { x: L, y: H - 6 }, "decode step"));
  svg.append(sv("text", { x: W - R, y: H - 6, "text-anchor": "end" }, "ms per token"));
  const series = [["fp16", css("--s2"), "fp16"], ["int8", css("--s1"), "int8"]];
  series.forEach(([k, c, lab]) => {
    const d = g.ms[k]; if (!d.length) return;
    svg.append(sv("polyline", { points: d.map((v, i) => `${X(i)},${Y(v)}`).join(" "), fill: "none", stroke: c, "stroke-width": 2 }));
    const med = [...d].sort((a, b) => a - b)[Math.floor(d.length / 2)];
    svg.append(sv("text", { x: X(d.length - 1) + 6, y: Y(d[d.length - 1]) + 4, class: "val-text" }, `${lab} ${fmt(med, 0)} ms`));
  });
  const cross = sv("line", { y1: T, y2: H - B, stroke: css("--axis"), "stroke-width": 1, visibility: "hidden" });
  svg.append(cross);
  const hit = sv("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent" });
  hit.addEventListener("pointermove", (e) => {
    const b = svg.getBoundingClientRect(); const i = Math.max(0, Math.min(n - 1, Math.round((e.clientX - b.left - L) / ((W - L - R) / (n - 1)))));
    cross.setAttribute("x1", X(i)); cross.setAttribute("x2", X(i)); cross.setAttribute("visibility", "visible");
    showTip(e, [`step ${i + 1}`, [css("--s2"), `fp16  ${fmt(g.ms.fp16[i], 1)} ms`], [css("--s1"), `int8  ${fmt(g.ms.int8[i], 1)} ms`]]);
  });
  hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
  svg.append(hit);
  box.append(svg);
}
$("#g-run").addEventListener("click", () => {
  S.gen = { ms: { fp16: [], int8: [] }, summary: null, kv: null };
  ["fp16", "int8"].forEach((s) => { setLane(s, "text", ""); setLane(s, "tok_s", "–"); setLane(s, "kv", "–"); setLane(s, "prefill", "–"); });
  $("#g-hero").replaceChildren(el("span", { class: "muted" }, "running…"));
  stream("generate", { context: $("#g-ctx").value, new: $("#g-new").value, question: $("#g-q").value }, $("#g-run"), $("#g-status"), (ev) => {
    if (ev.type === "meta") $("#g-status").textContent = `prompt: ${fmt(ev.context)} tokens`;
    if (ev.type === "prefill") setLane(ev.side, "prefill", fmt(ev.seconds, 1));
    if (ev.type === "kv") { setLane("fp16", "kv", fmt(ev.fp16_mb, 0)); setLane("int8", "kv", fmt(ev.int8_mb, 0)); S.gen.kv = ev; }
    if (ev.type === "token") {
      const out = setLane(ev.side, "text", ev.text); out.scrollTop = out.scrollHeight;
      if (ev.ms !== null) { S.gen.ms[ev.side].push(ev.ms); setLane(ev.side, "tok_s", fmt(ev.tok_s, 1)); renderGen(); }
    }
    if (ev.type === "summary") {
      const h = $("#g-hero"); h.replaceChildren(document.createTextNode(`${fmt(ev.int8_tok_s / ev.fp16_tok_s, 2)}× faster`));
      h.append(el("small", {}, `decode ${fmt(ev.fp16_tok_s, 1)} → ${fmt(ev.int8_tok_s, 1)} tok/s`));
      if (S.gen.kv) h.append(el("small", {}, `KV cache ${fmt(S.gen.kv.fp16_mb)} → ${fmt(S.gen.kv.int8_mb)} MB`));
      const n = Math.min(S.gen.ms.fp16.length, S.gen.ms.int8.length) + 1;
      h.append(el("small", {}, ev.identical_prefix >= n ? `identical output for all ${n} tokens`
        : `identical output for the first ${ev.identical_prefix} tokens, then the greedy paths diverge (int8 rounding flips a near-tie)`));
    }
  });
});

// ------------------------------------------------------------------ boot
function rerenderAll() { renderQuant(); renderAttn(); renderRoof(); renderStreams(); renderOcc(); renderGen(); drawTele(); }
window.addEventListener("resize", () => { clearTimeout(window.__rz); window.__rz = setTimeout(rerenderAll, 120); });
loadInfo().then(() => {
  // presenter shortcut: /?tab=attn&autorun=1 opens a tab and starts its run
  const u = new URLSearchParams(location.search);
  if (u.get("theme") === "light" || u.get("theme") === "dark") { document.documentElement.dataset.theme = u.get("theme"); rerenderAll(); }
  const tab = u.get("tab");
  if (tab) { const b = document.querySelector(`.tabs button[data-tab="${tab}"]`); if (b) b.click(); }
  if (u.get("autorun")) { const p = document.querySelector(".panel:not([hidden]) .run"); if (p) p.click(); }
}).catch(() => { $("#device").textContent = "server not reachable"; });
pollTele();
rerenderAll();
