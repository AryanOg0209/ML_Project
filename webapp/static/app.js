/* CasaCast NYC frontend: talks to the FastAPI backend in webapp/server.py */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const money = v => (v == null || isNaN(v)) ? "—" : "$" + Math.round(v).toLocaleString("en-US");
const kmoney = v => v == null || isNaN(v) ? "—" : v >= 1e6 ? "$" + (v / 1e6).toFixed(2) + "M" : "$" + Math.round(v / 1000) + "k";
const fmt = (v, d = 0) => (v == null || isNaN(v)) ? "—" : Number(v).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d });
const pct = (v, d = 1) => v == null || isNaN(v) ? "—" : (v > 0 ? "+" : "") + v.toFixed(d) + "%";
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const PLOT_CFG = { displayModeBar: false, responsive: true };
const PLOT_LAYOUT = {
  font: { family: getComputedStyle(document.body).fontFamily, size: 12, color: "#334155" },
  paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
  margin: { l: 60, r: 16, t: 10, b: 44 },
  xaxis: { gridcolor: "#eef0f5", zerolinecolor: "#e4e7ee", linecolor: "#e4e7ee" },
  yaxis: { gridcolor: "#eef0f5", zerolinecolor: "#e4e7ee", linecolor: "#e4e7ee" },
  hoverlabel: { bgcolor: "#0f172a", font: { color: "#fff" }, bordercolor: "#0f172a" },
  legend: { orientation: "h", y: -0.18 },
};
const layout = (extra = {}) => {
  const out = structuredClone(PLOT_LAYOUT);
  for (const [k, v] of Object.entries(extra)) out[k] = (typeof v === "object" && v && !Array.isArray(v) && out[k]) ? { ...out[k], ...v } : v;
  return out;
};
const NYC = { lat: 40.705, lon: -73.94 };
const mapLayout = (extra = {}) => ({
  map: { style: "carto-positron", center: NYC, zoom: 9.3, ...(extra.map || {}) },
  margin: { l: 0, r: 0, t: 0, b: 0 }, paper_bgcolor: "rgba(0,0,0,0)", showlegend: false,
  hoverlabel: PLOT_LAYOUT.hoverlabel, ...Object.fromEntries(Object.entries(extra).filter(([k]) => k !== "map")),
});
const MODEL_COLORS = {
  "Ensemble (val-weighted)": "#0f172a", "CatBoost": "#1e4fd8", "Gradient Boosting": "#0ea5e9", "XGBoost": "#6366f1",
  "LightGBM": "#14b8a6", "AdaBoost": "#a855f7", "Random Forest": "#e11d48", "Ridge": "#f59e0b", "PCA + Ridge": "#84cc16",
  "Decision Tree": "#78716c", "OLS core-5 (baseline)": "#cbd5e1", "Neighbourhood median (baseline)": "#94a3b8",
  "Median (baseline)": "#e2e8f0",
};
const TYPE_COLORS = { House: "#16a34a", Condo: "#1e4fd8", "Co-op": "#e8833a" };
const QBOUNDS = ["2023Q1", "2024Q1"];

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).detail || msg; } catch (_) { }
    throw new Error(msg);
  }
  return res.json();
}
const post = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

/* ------------------------------------------------------------------ state */
const S = {
  meta: null, lot: null, model: null, last: null, reqId: 0,
  wiFeature: "valuation_month", wiModels: [], btModels: [], btFile: null,
  bench: null, benchSort: { key: "RMSLE", asc: true }, mdMetric: "RMSLE", mdSeg: "price band",
  market: null, insights: null, inKey: null, loaded: {},
};

/* ------------------------------------------------------------------ routing */
const PAGES = ["estimate", "screener", "whatif", "market", "models", "insights", "data", "batch"];
function route() {
  const page = (location.hash || "#estimate").slice(1);
  const p = PAGES.includes(page) ? page : "estimate";
  $$(".page").forEach(el => el.classList.toggle("active", el.id === "page-" + p));
  $$("#nav a").forEach(a => a.classList.toggle("active", a.dataset.page === p));
  if (!S.meta) return;
  ({ screener: loadScreener, whatif: loadWhatIf, market: loadMarket, models: loadModels,
     insights: loadInsights, data: loadData, batch: loadBatch }[p] || (() => Plotly.Plots.resize("pickMap")))();
  window.scrollTo({ top: 0 });
}
window.addEventListener("hashchange", route);

/* ------------------------------------------------------------------ estimate: location */
function drawPickMap() {
  const l = S.lot;
  Plotly.react("pickMap", [{
    type: "scattermap", lat: l ? [l.lat] : [], lon: l ? [l.lon] : [], mode: "markers",
    marker: { size: 16, color: "#1e4fd8" }, hovertext: l ? [l.address] : [], hoverinfo: "text",
  }], mapLayout({ map: l ? { center: { lat: l.lat, lon: l.lon }, zoom: 13.5 } : {} }), PLOT_CFG);
}

function bindPickMap() {
  const el = $("#pickMap");
  // MapLibre click -> lat/lon via the internal map object
  el.on("plotly_relayout", () => { });
  const attach = () => {
    const sub = el._fullLayout && el._fullLayout.map && el._fullLayout.map._subplot;
    if (!sub || !sub.map) return setTimeout(attach, 300);
    if (sub.map._casaBound) return;
    sub.map._casaBound = true;
    sub.map.on("click", async e => {
      try { setLot(await api(`/api/nearest?lat=${e.lngLat.lat}&lon=${e.lngLat.lng}`)); }
      catch (err) { console.error(err); }
    });
    sub.map.getCanvas().style.cursor = "crosshair";
  };
  attach();
}

function setLot(lot, keepInputs = false) {
  S.lot = lot;
  drawPickMap(); bindPickMap();
  $("#lotCard").innerHTML = `
    <div class="lot-title"><b>${esc(lot.address)}</b><span>${esc(lot.neighborhood)} · ${esc(lot.zip ? fmt(lot.zip) : "")}</span></div>
    <div class="lot-facts">
      <span>BBL ${lot.bbl}</span><span>last sold as ${esc(lot.class_name)}</span>
      ${lot.year_built ? `<span>built ${fmt(lot.year_built)}</span>` : ""}
      ${lot.floors ? `<span>${fmt(lot.floors)} floors</span>` : ""}
      ${lot.units_in_building ? `<span>${fmt(lot.units_in_building)} units</span>` : ""}
      ${lot.avg_unit_sqft ? `<span>avg unit ${fmt(lot.avg_unit_sqft)} sq ft</span>` : ""}
      ${lot.dist_subway_m != null ? `<span>subway ${fmt(lot.dist_subway_m)} m</span>` : ""}
      ${lot.median_income ? `<span>tract income ${kmoney(lot.median_income)}</span>` : ""}
      ${lot.historic ? `<span>historic district</span>` : ""}
      ${lot.snap_m != null && lot.snap_m > 60 ? `<span class="warn">snapped ${fmt(lot.snap_m)} m</span>` : ""}
    </div>`;
  if (!keepInputs) {
    $("#fClass").value = lot.class_name;
    $("#fYear").value = lot.year_built ? Math.round(lot.year_built) : "";
    $("#fLsf").value = lot.lot_area ? Math.round(lot.lot_area) : "";
    if (!$("#fGsf").value) $("#fGsf").value = 1600;
    $("#fObs").value = ""; $("#fPrev").value = ""; $("#fPrevY").value = ""; $("#fPh").checked = false;
    $("#fFloor").value = lot.floors && !["1-family", "2-family", "3-family"].includes(lot.class_name) ? Math.max(1, Math.round(lot.floors / 2)) : "";
    toggleType();
  }
  changed(0);
}

let searchT;
function bindSearch() {
  const inp = $("#addrSearch"), box = $("#searchResults");
  inp.addEventListener("input", () => {
    clearTimeout(searchT);
    const q = inp.value.trim();
    if (q.length < 3) { box.innerHTML = ""; box.classList.remove("open"); return; }
    searchT = setTimeout(async () => {
      const res = await api(`/api/search?q=${encodeURIComponent(q)}`);
      box.innerHTML = res.length ? res.map((r, i) => `<div class="sr" data-i="${i}"><b>${esc(r.address)}</b><span>${esc(r.neighborhood)} · ${esc(r.class_name)}</span></div>`).join("")
        : `<div class="sr muted">No sold lot matches that address</div>`;
      box.classList.add("open");
      $$(".sr[data-i]", box).forEach(el => el.onclick = () => { setLot(res[+el.dataset.i]); box.classList.remove("open"); inp.value = res[+el.dataset.i].address; });
    }, 220);
  });
  document.addEventListener("click", e => { if (!e.target.closest(".search-wrap")) box.classList.remove("open"); });
}

function isHouse() { return ["1-family", "2-family", "3-family"].includes($("#fClass").value); }
function toggleType() {
  $$(".house-only").forEach(el => el.style.display = isHouse() ? "" : "none");
  $$(".apt-only").forEach(el => el.style.display = isHouse() ? "none" : "");
}

function request() {
  const num = id => { const v = $(id).value; return v === "" ? null : +v; };
  return {
    bbl: S.lot.bbl, class_name: $("#fClass").value, model: S.model,
    gross_square_feet: isHouse() ? num("#fGsf") : null, land_square_feet: isHouse() ? num("#fLsf") : null,
    year_built: num("#fYear"), valuation_month: $("#fMonth").value || null,
    prev_price: num("#fPrev"), prev_year: num("#fPrevY"), observed_price: num("#fObs"),
    unit_floor: isHouse() ? null : num("#fFloor"), penthouse: !isHouse() && $("#fPh").checked,
  };
}

let debounce;
function changed(delay = 250) {
  if (!S.lot) return;
  clearTimeout(debounce);
  $("#price").classList.add("loading");
  debounce = setTimeout(predict, delay);
}

async function predict() {
  const id = ++S.reqId;
  try {
    const r = await post("/api/predict", request());
    if (id !== S.reqId) return;
    S.last = r;
    renderEstimate(r);
    S.loaded.whatif = false;
  } catch (e) {
    if (id !== S.reqId) return;
    $("#price").textContent = "Error";
    $("#priceRange").innerHTML = `<span class="error">${esc(e.message)}</span>`;
  } finally {
    if (id === S.reqId) $("#price").classList.remove("loading");
  }
}

function renderEstimate(r) {
  animateNumber($("#price"), r.price);
  $("#priceRange").innerHTML = `Likely between <b>${money(r.low)}</b> and <b>${money(r.high)}</b> · ${esc(r.class_name)} · valued ${esc(r.valuation_month)}`;
  const obs = r.verdict ? r.verdict.observed : null;
  const lo = Math.min(r.low, obs || r.low) * 0.85, hi = Math.max(r.high, obs || r.high) * 1.12, span = hi - lo;
  $("#rangeFill").style.left = ((r.low - lo) / span * 100) + "%";
  $("#rangeFill").style.width = ((r.high - r.low) / span * 100) + "%";
  $("#rangeMarker").style.left = `calc(${(r.price - lo) / span * 100}% - 1.5px)`;
  $("#rangeObs").style.display = obs ? "" : "none";
  if (obs) $("#rangeObs").style.left = `calc(${(obs - lo) / span * 100}% - 6px)`;
  $("#rangeMin").textContent = kmoney(lo); $("#rangeMax").textContent = kmoney(hi);

  const v = r.verdict;
  $("#verdict").className = "verdict " + (v ? v.z : "");
  $("#verdict").innerHTML = v ? `<b>${money(v.observed)}</b> is <b>${pct(v.gap_pct, 0)}</b> vs the estimate, so it's <b>${esc(v.label)}</b>.
     ${v.z === "ok" ? "It sits inside the 80% range." : "It's outside the 80% range the model achieves on unseen sales. Worth a closer look."}` : "";

  if (r.price_per_sqft) { $("#kPpsfK").textContent = "Price per sq ft"; $("#kPpsf").textContent = money(r.price_per_sqft); $("#kArea").textContent = `${fmt(request().gross_square_feet)} sq ft`; }
  else { $("#kPpsfK").textContent = "Building"; $("#kPpsf").textContent = r.lot.floors ? `${fmt(r.lot.floors)} fl.` : "—"; $("#kArea").textContent = r.lot.units_in_building ? `${fmt(r.lot.units_in_building)} units in the building` : ""; }
  $("#kCons").textContent = money(r.consensus);
  $("#kSpread").textContent = `models disagree by ±${r.spread_pct.toFixed(0)}% (log sd)`;
  const diff = (r.price / r.comparables_median - 1) * 100;
  $("#kComp").textContent = pct(diff, 0);
  $("#kComp").style.color = Math.abs(diff) < 15 ? "var(--pos)" : "var(--warn)";
  $("#kCompS").textContent = `nearby median ${money(r.comparables_median)}`;

  // drivers
  const ex = r.explanation;
  if (!ex) { $("#drivers").innerHTML = `<div class="muted">No explanation available.</div>`; $("#groupBars").innerHTML = ""; }
  else {
    $("#driverSub").innerHTML = `SHAP values from <b>${esc(r.explanation_model)}</b>. Starting from the model's average sale (<b>${money(ex.baseline)}</b>), each factor pushes the price up or down.`;
    const gMax = Math.max(...ex.groups.map(g => Math.abs(g.pct)), 1);
    $("#groupBars").innerHTML = ex.groups.map(g => `<div class="gb"><span>${esc(g.group)}</span>
      <div class="bar-wrap"><div class="axis"></div><div class="bar ${g.pct >= 0 ? "pos" : "neg"}" style="left:${g.pct >= 0 ? 50 : 50 - Math.abs(g.pct) / gMax * 50}%;width:${Math.abs(g.pct) / gMax * 50}%"></div></div>
      <b class="${g.pct >= 0 ? "pos" : "neg"}">${pct(g.pct, 0)}</b></div>`).join("");
    const maxAbs = Math.max(...ex.items.map(i => Math.abs(i.pct)), 1);
    $("#drivers").innerHTML = ex.items.map(it => {
      const w = Math.abs(it.pct) / maxAbs * 50, pos = it.pct >= 0;
      return `<div class="driver ${it.feature === "other" ? "other" : ""}">
        <div class="name" title="${esc(it.group)}">${esc(it.label)}${it.value !== "" ? `<small>${esc(it.value)}</small>` : ""}</div>
        <div class="bar-wrap"><div class="axis"></div><div class="bar ${pos ? "pos" : "neg"}" style="left:${pos ? 50 : 50 - w}%;width:${w}%"></div></div>
        <div class="pct ${pos ? "pos" : "neg"}">${pct(it.pct)}</div></div>`;
    }).join("");
  }

  // all models
  const prices = r.all_models.map(m => m.price);
  const maxP = Math.max(...prices), minP = Math.min(...prices) * 0.8;
  $("#modelList").innerHTML = [...r.all_models].reverse().map(m => `
    <div class="model-row ${m.model === r.model ? "current" : ""}" data-model="${esc(m.model)}">
      <span>${esc(m.model)}</span>
      <div><div class="bar" style="width:${(m.price - minP) / (maxP - minP || 1) * 100}%;background:${MODEL_COLORS[m.model] || "#94a3b8"}"></div></div>
      <span class="val">${money(m.price)}</span></div>`).join("");
  $$("#modelList .model-row").forEach(row => row.addEventListener("click", () => {
    S.model = row.dataset.model; $("#modelSelect").value = S.model; changed(0);
  }));
  $("#modelSelect").value = r.model;

  // comparables
  const c = r.comparables;
  $("#compSub").innerHTML = `${c.length} closest ${esc(r.ptype.toLowerCase())} sales. Median <b>${money(r.comparables_median)}</b>.`;
  Plotly.react("compMap", [
    { type: "scattermap", lat: c.map(x => x.latitude), lon: c.map(x => x.longitude), mode: "markers",
      marker: { size: 12, color: "#e8833a" }, hoverinfo: "text",
      hovertext: c.map(x => `${x.address}<br>${x.class_name} · ${x.sale_date}<br><b>${money(x.sale_price)}</b>`) },
    { type: "scattermap", lat: [r.lot.lat], lon: [r.lot.lon], mode: "markers", marker: { size: 17, color: "#1e4fd8" },
      hovertext: [`${r.lot.address}<br>estimate ${money(r.price)}`], hoverinfo: "text" },
  ], mapLayout({ map: { center: { lat: r.lot.lat, lon: r.lot.lon }, zoom: 14 } }), PLOT_CFG);
  $("#compTable").innerHTML = `<thead><tr><th>Address</th><th>Class</th><th>Sold</th><th class="num">Floor area</th><th class="num">Built</th><th class="num">Distance</th><th class="num">Price</th></tr></thead>
    <tbody>${c.map(x => `<tr><td>${esc(String(x.address).toLowerCase().replace(/\b\w/g, s => s.toUpperCase()))}</td><td>${esc(x.class_name)}</td><td>${esc(x.sale_date)}</td>
      <td class="num">${x.gross_square_feet ? fmt(x.gross_square_feet) : "—"}</td><td class="num">${x.year_built ? fmt(x.year_built) : "—"}</td>
      <td class="num">${fmt(x.dist_m)} m</td><td class="num"><b>${money(x.sale_price)}</b></td></tr>`).join("")}</tbody>`;
}

function animateNumber(el, to) {
  const from = el._v || to * 0.9, t0 = performance.now(), dur = 380;
  el._v = to;
  const step = t => {
    const k = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - k, 3);
    el.textContent = money(from + (to - from) * e);
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

async function initEstimate() {
  $("#fClass").innerHTML = S.meta.classes.map(c => `<option>${esc(c)}</option>`).join("");
  $("#fMonth").min = S.meta.months.min; $("#fMonth").max = S.meta.months.max; $("#fMonth").value = S.meta.months.max;
  $("#modelSelect").innerHTML = S.meta.models.map(m => `<option value="${esc(m.name)}">${esc(m.name)}${m.name === S.meta.default_model ? " ★" : ""}</option>`).join("");
  $("#modelSelect").onchange = e => { S.model = e.target.value; changed(0); };
  S.model = S.meta.default_model;
  ["#fGsf", "#fLsf", "#fYear", "#fMonth", "#fPrev", "#fPrevY", "#fObs", "#fFloor", "#fPh"].forEach(id => $(id).addEventListener("input", () => changed()));
  $("#fClass").addEventListener("change", () => { toggleType(); changed(0); });
  bindSearch();
  const feat = await api("/api/featured");
  $("#featured").innerHTML = feat.map((f, i) => `<button class="preset" data-i="${i}">${esc(f.borough)} · ${esc(f.class_name)}</button>`).join("");
  $$("#featured .preset").forEach(b => b.onclick = () => {
    $$("#featured .preset").forEach(x => x.classList.toggle("active", x === b)); setLot(feat[+b.dataset.i]);
  });
  $("#featured .preset").classList.add("active");
  setLot(feat[0]);
}

/* ------------------------------------------------------------------ screener */
async function loadScreener() {
  if (!S.loaded.screenerInit) {
    $("#scBoro").innerHTML += S.meta.boroughs.map(b => `<option>${esc(b)}</option>`).join("");
    ["#scBoro", "#scType", "#scDir", "#scGap"].forEach(id => $(id).onchange = runScreener);
    S.loaded.screenerInit = true;
    runScreener();
  } else Plotly.Plots.resize("scMap");
}

async function runScreener() {
  const q = new URLSearchParams({ borough: $("#scBoro").value, ptype: $("#scType").value, direction: $("#scDir").value, min_gap: $("#scGap").value });
  const r = await api("/api/screener?" + q);
  const s = r.stats;
  $("#scStats").innerHTML = [
    ["Test sales in view", fmt(s.n), "2024–25, never seen in training"],
    ["Sold well above model", s.share_over.toFixed(1) + "%", "above the 80% band"],
    ["Sold well below model", s.share_under.toFixed(1) + "%", "below the 80% band"],
    ["Typical gap", "±" + s.median_abs_gap.toFixed(0) + "%", "median |actual / model − 1| · " + s.model],
  ].map(([k, v, sub]) => `<div class="card stat"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${sub}</div></div>`).join("");
  const rows = r.rows;
  Plotly.react("scMap", [{
    type: "scattermap", lat: rows.map(x => x.latitude), lon: rows.map(x => x.longitude), mode: "markers",
    marker: { size: 8, color: rows.map(x => x.gap > 0 ? "#dc2626" : "#2563eb"), opacity: 0.75 },
    hoverinfo: "text", hovertext: rows.map(x => `${x.neighborhood}<br>${x.class_name} · ${x.sale_date}<br>sold ${money(x.sale_price)} · model ${money(x.pred)}<br><b>${pct(x.gap, 0)}</b>`),
  }], mapLayout(), PLOT_CFG);
  $("#scTable").innerHTML = `<thead><tr><th>Date</th><th>Neighbourhood</th><th>Class</th><th class="num">Sold</th><th class="num">Model</th><th class="num">Gap</th></tr></thead>
    <tbody>${rows.slice(0, 200).map(x => `<tr><td>${esc(x.sale_date)}</td><td>${esc(x.neighborhood)}</td><td>${esc(x.class_name)}${x.is_repeat_sale ? ' <span class="tag">repeat</span>' : ""}</td>
      <td class="num">${money(x.sale_price)}</td><td class="num">${money(x.pred)}</td><td class="num" style="color:${x.gap > 0 ? "#dc2626" : "#2563eb"}"><b>${pct(x.gap, 0)}</b></td></tr>`).join("")}</tbody>`;
}

/* ------------------------------------------------------------------ what-if */
async function loadWhatIf() {
  if (!S.wf) S.wf = await api("/api/whatif_features");
  if (!S.wiModels.length) S.wiModels = [S.meta.default_model, "Random Forest", "Ridge", "Decision Tree"].filter(m => S.meta.models.some(x => x.name === m));
  $("#wiFeatures").innerHTML = Object.entries(S.wf).map(([k, f]) =>
    `<button class="chip ${k === S.wiFeature ? "on" : ""}" data-f="${k}">${esc(f.label)}</button>`).join("");
  $("#wiModels").innerHTML = S.meta.models.filter(m => m.family !== "Baseline").map(m =>
    `<button class="chip model ${S.wiModels.includes(m.name) ? "on" : ""}" data-m="${esc(m.name)}">${esc(m.name)}</button>`).join("");
  $$("#wiFeatures .chip").forEach(c => c.onclick = () => { S.wiFeature = c.dataset.f; loadWhatIf(); });
  $$("#wiModels .chip").forEach(c => c.onclick = () => {
    const m = c.dataset.m;
    S.wiModels = S.wiModels.includes(m) ? S.wiModels.filter(x => x !== m) : [...S.wiModels, m];
    if (!S.wiModels.length) S.wiModels = [S.meta.default_model];
    loadWhatIf();
  });
  if (!S.lot) return;
  const q = request();
  $("#wiHouse").innerHTML = `<span class="muted" style="background:none;padding-left:0">Property:</span>` +
    [S.lot.address, S.lot.neighborhood, q.class_name, q.gross_square_feet ? fmt(q.gross_square_feet) + " sq ft" : null, q.year_built ? "built " + q.year_built : null]
      .filter(Boolean).map(s => `<span>${esc(s)}</span>`).join("") + ` <a href="#estimate" class="small" style="margin-left:6px">Change →</a>`;
  const notes = {
    valuation_month: "Only the date changes, so this traces how the models' market-cycle features (mortgage rate, Case-Shiller index, time trend) move the value of this exact property from 2016 to 2025.",
    gross_square_feet: "Applies to houses only, since apartments have no recorded floor area. Tree models give step-shaped curves and flatten where little training data exists. Ridge, linear on log price, gives a smooth curve.",
    year_built: "Age effects in NYC are non-monotonic: pre-war buildings often command a premium over post-war construction.",
    unit_floor: "Apartments only. Higher floors usually sell for more (light, views, less noise), and the curve shows how strongly each model learned that from parsed unit numbers.",
    prev_price: "A previous deed price (sold in 2019) is strong, legitimate information. It shows how much each model trusts a property's own price history.",
  };
  $("#wiNote").innerHTML = `<b>Reading this chart:</b> ${notes[S.wiFeature]}`;
  try {
    const r = await post("/api/whatif", { base: q, feature: S.wiFeature, models: S.wiModels });
    const x = S.wiFeature === "valuation_month" ? r.grid.map(g => g + "-01") : r.grid;
    Plotly.react("wiChart", Object.entries(r.curves).map(([m, ys]) => ({
      x, y: ys, name: m, mode: "lines+markers", line: { width: 2.6, color: MODEL_COLORS[m] }, marker: { size: 5 },
      hovertemplate: `<b>${m}</b><br>%{x}<br>$%{y:,.0f}<extra></extra>`,
    })), layout({ xaxis: { title: { text: r.label } }, yaxis: { title: { text: "Predicted price" }, tickprefix: "$", tickformat: ",.0f" },
      margin: { l: 80, r: 20, t: 24, b: 50 }, legend: { orientation: "h", y: -0.2 } }), PLOT_CFG);
  } catch (e) { $("#wiChart").innerHTML = `<div class="error">${esc(e.message)}</div>`; }
}

/* ------------------------------------------------------------------ market */
async function loadMarket() {
  if (S.loaded.market) { ["mkMap", "mkTrend", "mkVol", "mkNb", "mkBoro"].forEach(id => Plotly.Plots.resize(id)); return; }
  const m = S.market = await api("/api/market");
  S.loaded.market = true;
  const s = m.summary;
  $("#mkStats").innerHTML = [
    ["Cleaned sales", fmt(s.n), `${s.first} to ${s.last}`],
    ["Median price, 2023–25", money(s.median), `${fmt(s.recent)} sales`],
    ["Boroughs", "5", "Manhattan, Brooklyn, Queens, Bronx, Staten Island"],
    ["Property types", "3", "houses (1–3 family), condos, co-ops"],
  ].map(([k, v, sub]) => `<div class="card stat"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${sub}</div></div>`).join("");
  $("#mkType").onchange = drawMarketMap; drawMarketMap();

  const bounds = QBOUNDS.map(q => ({ type: "line", x0: q, x1: q, yref: "paper", y0: 0, y1: 1, line: { dash: "dash", color: "#475569", width: 1 } }));
  const types = ["House", "Condo", "Co-op"];
  Plotly.react("mkTrend", types.map(t => ({ x: m.quarterly.q, y: m.quarterly[t], name: t, mode: "lines", line: { width: 2.5, color: TYPE_COLORS[t] },
    hovertemplate: `${t} %{x}: $%{y:,.0f}<extra></extra>` })),
    layout({ yaxis: { tickprefix: "$", tickformat: ".2~s" }, shapes: bounds, margin: { l: 60, r: 10, t: 6, b: 50 } }), PLOT_CFG);
  Plotly.react("mkVol", types.map(t => ({ x: m.volume.q, y: m.volume[t], name: t, type: "bar", marker: { color: TYPE_COLORS[t] } })),
    layout({ barmode: "stack", shapes: bounds, margin: { l: 50, r: 10, t: 6, b: 50 } }), PLOT_CFG);
  const nb = m.neighborhoods, sel = [...nb.slice(0, 15), ...nb.slice(-15)].reverse();
  Plotly.react("mkNb", [{ type: "bar", orientation: "h", x: sel.map(n => n.median_price), y: sel.map(n => n.neighborhood),
    marker: { color: sel.map(n => Math.log(n.median_price)), colorscale: [[0, "#c7d7fe"], [1, "#1e3a8a"]] },
    customdata: sel.map(n => n.n), hovertemplate: "<b>%{y}</b><br>median $%{x:,.0f}<br>%{customdata} sales<extra></extra>" }],
    layout({ margin: { l: 230, r: 10, t: 4, b: 40 }, xaxis: { type: "log", tickprefix: "$", tickformat: ".2~s" }, yaxis: { tickfont: { size: 10.5 } } }), PLOT_CFG);
  Plotly.react("mkBoro", types.map(t => ({ type: "bar", x: m.boro.borough, y: m.boro[t], name: t, marker: { color: TYPE_COLORS[t] },
    hovertemplate: `${t} · %{x}: $%{y:,.0f}<extra></extra>` })), layout({ barmode: "group", yaxis: { tickprefix: "$", tickformat: ".2~s" } }), PLOT_CFG);
}

function drawMarketMap() {
  const p = S.market.points, t = $("#mkType").value;
  const idx = p.price.map((_, i) => i).filter(i => !t || p.ptype[i] === t);
  Plotly.react("mkMap", [{
    type: "scattermap", lat: idx.map(i => p.lat[i]), lon: idx.map(i => p.lon[i]), mode: "markers",
    marker: { size: 5, opacity: 0.7, color: idx.map(i => Math.log10(p.price[i])), colorscale: "Viridis", cmin: 5.2, cmax: 6.6,
      colorbar: { thickness: 10, len: 0.6, tickvals: [5.3, 5.7, 6, 6.3, 6.6], ticktext: ["$200k", "$500k", "$1M", "$2M", "$4M"] } },
    hoverinfo: "text", hovertext: idx.map(i => `${p.nb[i]}<br>${p.ptype[i]} · ${money(p.price[i])}`),
  }], mapLayout(), PLOT_CFG);
}

/* ------------------------------------------------------------------ models */
const GUIDE = [
  ["Baselines", "Median predicts the same price for everything. The neighbourhood median predicts the typical 2016–22 price for that neighbourhood and property type. OLS uses 5 core features. A useful model must beat all three."],
  ["Ridge & PCA + Ridge", "A linear model on log price with an L2 penalty that keeps correlated features (areas, unit counts) stable. PCA first compresses the standardised features into uncorrelated components holding most of the variance."],
  ["Decision Tree", "Recursive if-then splits that minimise squared error. Easy to read, but one tree overfits and gives step-shaped predictions."],
  ["Random Forest (bagging)", "Hundreds of deep trees, each on a bootstrap sample with random feature subsets, averaged together. This lowers variance but can't correct the bias they share."],
  ["AdaBoost", "Fits trees in sequence, re-weighting the sales the previous trees got most wrong."],
  ["Gradient Boosting · XGBoost · LightGBM · CatBoost", "Each new shallow tree fits the residual errors of the ensemble so far. XGBoost adds regularisation and histogram splits, LightGBM grows leaf-wise for speed, and CatBoost uses symmetric trees that resist overfitting."],
  ["Ensemble (val-weighted)", "A weighted average of the models' log-price predictions. Non-negative weights are fit on the 2023 validation year by least squares, so the test period never influences them."],
];
const METRICS = { RMSLE: ["Test RMSLE", false], MdAPE_pct: ["Median abs. % error", false], MAE: ["MAE ($)", false], R2_log: ["R² (log price)", true], Within_10pct: ["Within ±10% (%)", true] };

async function loadModels() {
  if (S.loaded.models) return;
  S.bench = await api("/api/benchmark");
  S.loaded.models = true;
  const rows = S.bench.rows, best = rows.filter(r => r.Family !== "Baseline").sort((a, b) => a.RMSLE - b.RMSLE)[0];
  const nb = rows.find(r => r.Model.startsWith("Neighbourhood"));
  const single = rows.filter(r => !["Baseline", "Ensemble"].includes(r.Family)).sort((a, b) => a.RMSLE - b.RMSLE)[0];
  $("#mdStats").innerHTML = [
    ["Best model", best.Model, `RMSLE ${best.RMSLE.toFixed(3)} · R² ${best.R2_log.toFixed(3)}`],
    ["vs neighbourhood baseline", pct((best.RMSLE / nb.RMSLE - 1) * 100, 0), "change in RMSLE (lower is better)"],
    ["Median abs. error", best.MdAPE_pct.toFixed(1) + "%", `${best.Within_10pct.toFixed(0)}% of sales within ±10%`],
    ["Best single model", single.Model, `RMSLE ${single.RMSLE.toFixed(3)} · trains in ${single.Train_time_s.toFixed(0)} s`],
  ].map(([k, v, sub]) => `<div class="card stat"><div class="k">${k}</div><div class="v" style="font-size:20px">${esc(v)}</div><div class="s">${sub}</div></div>`).join("");
  renderBenchTable();
  $("#mdMetric").innerHTML = Object.entries(METRICS).map(([k, [l]]) => `<button class="chip ${k === S.mdMetric ? "on" : ""}" data-k="${k}">${l}</button>`).join("");
  $$("#mdMetric .chip").forEach(c => c.onclick = () => { S.mdMetric = c.dataset.k; $$("#mdMetric .chip").forEach(x => x.classList.toggle("on", x === c)); drawBenchBar(); });
  drawBenchBar();
  const segTypes = [...new Set(S.bench.segments.map(s => s.segment_type))];
  $("#mdSeg").innerHTML = segTypes.map(t => `<button class="chip ${t === S.mdSeg ? "on" : ""}" data-t="${t}">${t}</button>`).join("");
  $$("#mdSeg .chip").forEach(c => c.onclick = () => { S.mdSeg = c.dataset.t; $$("#mdSeg .chip").forEach(x => x.classList.toggle("on", x === c)); drawSeg(); });
  drawSeg();
  const nonBase = rows.filter(r => r.Family !== "Baseline" && r.Family !== "Ensemble");
  Plotly.react("mdScatter", [{ x: nonBase.map(r => r.Train_time_s), y: nonBase.map(r => r.RMSLE), text: nonBase.map(r => r.Model), mode: "markers+text",
    textposition: "top center", marker: { size: nonBase.map(r => 12 + Math.sqrt(r.Size_KB) / 8), color: nonBase.map(r => MODEL_COLORS[r.Model] || "#94a3b8"), opacity: 0.8, line: { color: "#fff", width: 1 } },
    customdata: nonBase.map(r => [r.Size_KB / 1024, r.Latency_ms_per_row]),
    hovertemplate: "<b>%{text}</b><br>train %{x:.1f}s · RMSLE %{y:.3f}<br>%{customdata[0]:.1f} MB · %{customdata[1]:.1f} ms/row<extra></extra>" }],
    layout({ xaxis: { type: "log", title: { text: "Training time (s, log)" } }, yaxis: { title: { text: "Test RMSLE" } } }), PLOT_CFG);
  const w = Object.entries(S.bench.weights).sort((a, b) => a[1] - b[1]);
  Plotly.react("mdWeights", [{ type: "bar", orientation: "h", x: w.map(x => x[1]), y: w.map(x => x[0]), marker: { color: w.map(x => MODEL_COLORS[x[0]] || "#94a3b8") },
    text: w.map(x => (x[1] * 100).toFixed(0) + "%"), textposition: "outside", hovertemplate: "%{y}: %{x:.3f}<extra></extra>" }],
    layout({ margin: { l: 140, r: 40, t: 6, b: 40 }, xaxis: { tickformat: ".0%" } }), PLOT_CFG);
  $("#mdGuide").innerHTML = GUIDE.map(([h, p]) => `<div class="card card-pad"><h4>${esc(h)}</h4><p>${esc(p)}</p></div>`).join("");
}

function renderBenchTable() {
  const cols = [["Model", "Model"], ["Family", "Family"], ["Val RMSLE", "Val_RMSLE", 3], ["Test RMSLE", "RMSLE", 3], ["R² log", "R2_log", 3],
    ["MdAPE", "MdAPE_pct", 1, "%"], ["±10%", "Within_10pct", 0, "%"], ["MAE", "MAE", "$"], ["RMSE", "RMSE", "$"], ["Train s", "Train_time_s", 1],
    ["ms/row", "Latency_ms_per_row", 1], ["Size", "Size_KB", "kb"]];
  const higher = new Set(["R2_log", "Within_10pct"]);
  const rows = [...S.bench.rows].sort((a, b) => {
    const k = S.benchSort.key, va = a[k], vb = b[k];
    return (typeof va === "string" ? va.localeCompare(vb) : (va ?? 1e18) - (vb ?? 1e18)) * (S.benchSort.asc ? 1 : -1);
  });
  const learned = S.bench.rows.filter(r => r.Family !== "Baseline");
  const bestOf = k => higher.has(k) ? Math.max(...learned.map(r => r[k] ?? -1e9)) : Math.min(...learned.map(r => r[k] ?? 1e18));
  const show = (r, c) => {
    const v = r[c[1]];
    if (c[2] === "$") return money(v);
    if (c[2] === "kb") return v == null ? "—" : v > 1024 ? (v / 1024).toFixed(1) + " MB" : fmt(v) + " KB";
    if (typeof c[2] === "number") return v == null ? "—" : fmt(v, c[2]) + (c[3] || "");
    return c[1] === "Family" ? `<span class="tag ${esc(v)}">${esc(v)}</span>` : `<b>${esc(v)}</b>`;
  };
  $("#mdTable").innerHTML = `<thead><tr>${cols.map(c => `<th class="${typeof c[2] !== "undefined" ? "num" : ""} sortable" data-k="${c[1]}">${c[0]}${S.benchSort.key === c[1] ? (S.benchSort.asc ? " ▲" : " ▼") : ""}</th>`).join("")}</tr></thead>
    <tbody>${rows.map(r => `<tr class="${r.Family === "Baseline" ? "baseline" : ""}">${cols.map(c => {
      const isBest = c[2] !== undefined && r.Family !== "Baseline" && r[c[1]] === bestOf(c[1]) && !["Train_time_s", "Latency_ms_per_row", "Size_KB"].includes(c[1]);
      return `<td class="${c[2] !== undefined ? "num" : ""} ${isBest ? "best" : ""}">${show(r, c)}</td>`;
    }).join("")}</tr>`).join("")}</tbody>`;
  $$("#mdTable th.sortable").forEach(th => th.onclick = () => {
    const k = th.dataset.k; S.benchSort = { key: k, asc: S.benchSort.key === k ? !S.benchSort.asc : !higher.has(k) }; renderBenchTable();
  });
}

function drawBenchBar() {
  const [label, higher] = METRICS[S.mdMetric];
  const rows = [...S.bench.rows].sort((a, b) => (higher ? a[S.mdMetric] - b[S.mdMetric] : b[S.mdMetric] - a[S.mdMetric]));
  Plotly.react("mdBar", [{ type: "bar", orientation: "h", x: rows.map(r => r[S.mdMetric]), y: rows.map(r => r.Model),
    marker: { color: rows.map(r => MODEL_COLORS[r.Model] || "#94a3b8") }, text: rows.map(r => S.mdMetric === "MAE" ? kmoney(r.MAE) : fmt(r[S.mdMetric], S.mdMetric.includes("RMSLE") || S.mdMetric.includes("R2") ? 3 : 1)),
    textposition: "outside", hovertemplate: `%{y}: %{x}<extra>${label}</extra>` }],
    layout({ margin: { l: 210, r: 50, t: 6, b: 40 }, xaxis: { title: { text: label } } }), PLOT_CFG);
}

function drawSeg() {
  const seg = S.bench.segments.filter(s => s.segment_type === S.mdSeg);
  const order = { "price band": ["Bottom 10%", "10-50%", "50-90%", "Top 10%"] }[S.mdSeg] || [...new Set(seg.map(s => s.segment))].sort();
  const models = S.bench.rows.filter(r => r.Family !== "Baseline" || r.Model.startsWith("Neighbourhood")).sort((a, b) => b.RMSLE - a.RMSLE).map(r => r.Model);
  const z = models.map(m => order.map(o => (seg.find(s => s.model === m && s.segment === o) || {}).MdAPE_pct ?? null));
  Plotly.react("mdSegChart", [{ type: "heatmap", z, x: order, y: models, colorscale: "RdYlGn", reversescale: true,
    text: z.map(r => r.map(v => v == null ? "" : v.toFixed(1))), texttemplate: "%{text}", hovertemplate: "%{y} · %{x}: %{z:.1f}%<extra></extra>", showscale: false }],
    layout({ margin: { l: 210, r: 10, t: 6, b: 40 } }), PLOT_CFG);
}

/* ------------------------------------------------------------------ insights */
async function loadInsights() {
  if (!S.insights) S.insights = await api("/api/insights");
  if (!S.inKey) S.inKey = S.insights[0]?.key;
  $("#inTabs").innerHTML = S.insights.map(s => `<button class="chip ${s.key === S.inKey ? "on" : ""}" data-k="${s.key}">${esc(s.title)}</button>`).join("");
  $$("#inTabs .chip").forEach(c => c.onclick = () => { S.inKey = c.dataset.k; loadInsights(); });
  const s = S.insights.find(x => x.key === S.inKey);
  if (!s) return;
  $("#inTitle").textContent = s.title;
  $("#inText").innerHTML = s.html || `<p class="muted">See the figures.</p>`;
  $("#inFigs").innerHTML = s.figures.map(f => `<div class="card fig" data-src="/figures/${f}.png"><img loading="lazy" src="/figures/${f}.png" alt="${esc(f)}"><div class="cap">${esc(f.replace(/_/g, " "))}</div></div>`).join("");
  $$("#inFigs .fig").forEach(el => el.onclick = () => { $("#lightbox img").src = el.dataset.src; $("#lightbox").classList.add("open"); });
}
$("#lightbox").onclick = () => $("#lightbox").classList.remove("open");
document.addEventListener("keydown", e => { if (e.key === "Escape") $("#lightbox").classList.remove("open"); });

/* ------------------------------------------------------------------ data */
async function loadData() {
  if (S.loaded.data) return;
  const a = await api("/api/audit");
  S.loaded.data = true;
  $("#dtValid").innerHTML = `<thead><tr><th>Check</th><th>Result</th><th>Detail</th></tr></thead><tbody>${a.validation.map(v =>
    `<tr><td>${esc(v.check)}</td><td><span class="tag ${v.result === "PASS" ? "pass" : "fail"}">${esc(v.result)}</span></td><td class="small">${esc(v.detail)}</td></tr>`).join("")}</tbody>`;
  $("#dtClean").innerHTML = `<thead><tr><th>Step</th><th class="num">Before</th><th class="num">Removed</th><th>Note</th></tr></thead><tbody>${a.cleaning.map(c =>
    `<tr><td>${esc(c.step)}</td><td class="num">${fmt(c.rows_before)}</td><td class="num"><b>${fmt(c.removed)}</b></td><td class="small muted">${esc(c.note || "")}</td></tr>`).join("")}</tbody>`;
  $("#dtLeak").innerHTML = `<thead><tr><th>Feature group</th><th>Decision</th><th>Why</th></tr></thead><tbody>${a.leakage.map(l =>
    `<tr><td><b>${esc(l.group)}</b></td><td><span class="tag ${l.decision.startsWith("EXCL") ? "fail" : l.decision.startsWith("SAFE") ? "pass" : ""}">${esc(l.decision)}</span></td><td class="small">${esc(l.why)}</td></tr>`).join("")}</tbody>`;
  const g = Object.entries(S.meta.feature_groups);
  Plotly.react("dtGroups", [{ type: "bar", orientation: "h", x: g.map(x => x[1]), y: g.map(x => x[0]), text: g.map(x => x[1]), textposition: "outside", marker: { color: "#1e4fd8" } }],
    layout({ margin: { l: 190, r: 30, t: 4, b: 30 } }), PLOT_CFG);
}

/* ------------------------------------------------------------------ batch */
function loadBatch() {
  if (!S.btModels.length) S.btModels = [S.meta.default_model];
  $("#btModels").innerHTML = S.meta.models.map(m => `<button class="chip model ${S.btModels.includes(m.name) ? "on" : ""}" data-m="${esc(m.name)}">${esc(m.name)}</button>`).join("");
  $$("#btModels .chip").forEach(c => c.onclick = () => {
    const m = c.dataset.m;
    S.btModels = S.btModels.includes(m) ? S.btModels.filter(x => x !== m) : [...S.btModels, m];
    if (!S.btModels.length) S.btModels = [S.meta.default_model];
    loadBatch();
  });
  if (S.loaded.batch) return;
  S.loaded.batch = true;
  const dz = $("#dropzone"), fi = $("#fileInput");
  const setFile = f => { S.btFile = f; $("#dzTitle").textContent = f.name; $("#dzSub").textContent = `${fmt(f.size / 1024)} KB · ready`; $("#btRun").disabled = false; };
  fi.onchange = () => fi.files[0] && setFile(fi.files[0]);
  ["dragover", "dragenter"].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add("drag"); }));
  ["dragleave", "drop"].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove("drag"); }));
  dz.addEventListener("drop", e => e.dataTransfer.files[0] && setFile(e.dataTransfer.files[0]));
  $("#btRun").onclick = runBatch;
}

async function runBatch() {
  const fd = new FormData();
  fd.append("file", S.btFile); fd.append("models", S.btModels.join("|"));
  $("#btStatus").textContent = "Valuing…"; $("#btRun").disabled = true;
  try {
    const r = await api("/api/batch", { method: "POST", body: fd });
    $("#btStatus").textContent = `${fmt(r.n)} rows valued${r.failed ? `, ${r.failed} without a known BBL skipped` : ""}`;
    const blob = URL.createObjectURL(new Blob([r.csv], { type: "text/csv" }));
    const acc = r.mdape ? `<div class="stat-cards" style="margin-bottom:14px">${Object.entries(r.mdape).map(([m, v]) =>
      `<div class="card stat"><div class="k">${esc(m)}</div><div class="v">${v.toFixed(1)}%</div><div class="s">median abs. % error on your file</div></div>`).join("")}</div>` : "";
    $("#btResult").innerHTML = `${acc}<div class="card"><div class="card-pad" style="display:flex;justify-content:space-between;align-items:center">
      <div><h3>Results</h3><div class="card-sub">Showing up to 500 rows</div></div><a class="btn primary" href="${blob}" download="casacast_valuations.csv">Download CSV</a></div>
      <div class="table-wrap"><table><thead><tr>${r.columns.map(c => `<th>${esc(c)}</th>`).join("")}</tr></thead>
      <tbody>${r.rows.map(row => `<tr>${row.map((v, i) => `<td>${r.columns[i].startsWith("pred_") ? money(v) : r.columns[i] === "gap_pct" ? `<b style="color:${v > 0 ? "#dc2626" : "#2563eb"}">${pct(v, 0)}</b>` : esc(v ?? "—")}</td>`).join("")}</tr>`).join("")}</tbody></table></div></div>`;
  } catch (e) { $("#btStatus").innerHTML = `<span class="error">${esc(e.message)}</span>`; }
  finally { $("#btRun").disabled = false; }
}

/* ------------------------------------------------------------------ boot */
(async function boot() {
  try {
    S.meta = await api("/api/meta");
    $("#statusDot").classList.add("ok");
    $("#statusText").textContent = `${S.meta.models.length} models · ${fmt(S.meta.n_total)} sales`;
    route();
    await initEstimate();
  } catch (e) {
    $("#statusDot").classList.add("err");
    $("#statusText").textContent = "Backend not reachable";
    console.error(e);
  }
})();
