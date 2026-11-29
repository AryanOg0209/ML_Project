/* CasaCast frontend: talks to the FastAPI backend in webapp/server.py */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const money = v => (v == null || isNaN(v)) ? "—" : "$" + Math.round(v).toLocaleString("en-US");
const kmoney = v => v >= 1e6 ? "$" + (v / 1e6).toFixed(2) + "M" : "$" + Math.round(v / 1000) + "k";
const fmt = (v, d = 0) => (v == null || isNaN(v)) ? "—" : Number(v).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d });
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
  for (const [k, v] of Object.entries(extra)) out[k] = (typeof v === "object" && !Array.isArray(v) && out[k]) ? { ...out[k], ...v } : v;
  return out;
};
const MODEL_COLORS = {
  "CatBoost": "#1e4fd8", "Gradient Boosting": "#0ea5e9", "XGBoost": "#6366f1", "LightGBM": "#14b8a6",
  "AdaBoost": "#a855f7", "Random Forest": "#e11d48", "Ridge (baseline)": "#f59e0b", "PCA + Ridge": "#84cc16",
  "Decision Tree": "#78716c",
};
const QUAL_TEXT = ["", "Very poor", "Poor", "Fair", "Below average", "Average", "Above average", "Good", "Very good", "Excellent", "Very excellent"];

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
  meta: null, house: {}, model: null, last: null, reqId: 0,
  wiFeature: "OverallQual", wiModels: [], btModels: [], btFile: null,
  bench: null, benchSort: { key: "RMSE", asc: true }, mdMetric: "RMSE",
  market: null, insights: null, inKey: "eda", loaded: {},
};

const PRESETS = {
  starter: { Neighborhood: "Edwards", BldgType: "1Fam", HouseStyle: "1Story", MSZoning: "RL", Foundation: "CBlock",
    "1stFlrSF": 950, "2ndFlrSF": 0, TotalBsmtSF: 850, LotArea: 7800, GarageCars: 1, OverallQual: 5, OverallCond: 6,
    ExterQual: "TA", KitchenQual: "TA", BsmtQual: "TA", HeatingQC: "TA", YearBuilt: 1958, YearRemodAdd: 1992,
    YrSold: 2008, BedroomAbvGr: 2, FullBath: 1, HalfBath: 0, Fireplaces: 0, CentralAir: "Y", SaleCondition: "Normal" },
  family: { Neighborhood: "CollgCr", BldgType: "1Fam", HouseStyle: "2Story", MSZoning: "RL", Foundation: "PConc",
    "1stFlrSF": 1100, "2ndFlrSF": 850, TotalBsmtSF: 1050, LotArea: 9800, GarageCars: 2, OverallQual: 7, OverallCond: 5,
    ExterQual: "Gd", KitchenQual: "Gd", BsmtQual: "Gd", HeatingQC: "Ex", YearBuilt: 2003, YearRemodAdd: 2003,
    YrSold: 2008, BedroomAbvGr: 3, FullBath: 2, HalfBath: 1, Fireplaces: 1, CentralAir: "Y", SaleCondition: "Normal" },
  luxury: { Neighborhood: "NridgHt", BldgType: "1Fam", HouseStyle: "2Story", MSZoning: "RL", Foundation: "PConc",
    "1stFlrSF": 1900, "2ndFlrSF": 1150, TotalBsmtSF: 1850, LotArea: 14000, GarageCars: 3, OverallQual: 9, OverallCond: 5,
    ExterQual: "Ex", KitchenQual: "Ex", BsmtQual: "Ex", HeatingQC: "Ex", YearBuilt: 2007, YearRemodAdd: 2007,
    YrSold: 2008, BedroomAbvGr: 4, FullBath: 3, HalfBath: 1, Fireplaces: 2, CentralAir: "Y", SaleCondition: "Normal" },
};
const FORM_KEYS = ["Neighborhood", "BldgType", "HouseStyle", "MSZoning", "Foundation", "1stFlrSF", "2ndFlrSF",
  "TotalBsmtSF", "LotArea", "GarageCars", "OverallQual", "OverallCond", "ExterQual", "KitchenQual", "BsmtQual",
  "HeatingQC", "YearBuilt", "YearRemodAdd", "YrSold", "BedroomAbvGr", "FullBath", "HalfBath", "Fireplaces",
  "CentralAir", "SaleCondition"];

/* ------------------------------------------------------------------ routing */
function route() {
  const page = (location.hash || "#estimate").slice(1);
  const valid = ["estimate", "whatif", "market", "models", "insights", "batch"];
  const p = valid.includes(page) ? page : "estimate";
  $$(".page").forEach(el => el.classList.toggle("active", el.id === "page-" + p));
  $$("#nav a").forEach(a => a.classList.toggle("active", a.dataset.page === p));
  if (!S.meta) return;
  ({ whatif: loadWhatIf, market: loadMarket, models: loadModels, insights: loadInsights, batch: loadBatch }[p] || (() => { }))();
  window.scrollTo({ top: 0 });
}
window.addEventListener("hashchange", route);

/* ------------------------------------------------------------------ estimator form */
function buildForm() {
  const { options, defaults } = S.meta;
  for (const [name, opts] of Object.entries(options)) {
    const sel = $(`select[name="${name}"]`);
    if (!sel) continue;
    sel.innerHTML = opts.map(o => `<option value="${esc(o.value)}">${esc(o.label)}</option>`).join("");
  }
  $$(".seg").forEach(seg => {
    seg.innerHTML = seg.dataset.options.split("|").map(p => {
      const [v, l] = p.split(":");
      return `<button type="button" data-v="${esc(v)}">${esc(l)}</button>`;
    }).join("");
    seg.addEventListener("click", e => {
      const b = e.target.closest("button"); if (!b) return;
      setField(seg.dataset.name, seg.dataset.type === "num" ? +b.dataset.v : b.dataset.v); changed();
    });
  });
  $$(".stepper").forEach(st => {
    st.innerHTML = `<button type="button" data-d="-1" aria-label="decrease">−</button><span></span><button type="button" data-d="1" aria-label="increase">+</button>`;
    st.addEventListener("click", e => {
      const b = e.target.closest("button"); if (!b) return;
      const v = Math.min(+st.dataset.max, Math.max(+st.dataset.min, (S.house[st.dataset.name] || 0) + +b.dataset.d));
      setField(st.dataset.name, v); changed();
    });
  });
  $("#houseForm").addEventListener("input", e => {
    const el = e.target; if (!el.name) return;
    let v = el.type === "checkbox" ? (el.checked ? "Y" : "N") : el.value;
    if (el.type === "number" || el.type === "range" || el.dataset.type === "num") {
      if (v === "") return;
      v = +v;
    }
    S.house[el.name] = v;
    if (el.type === "range") updateSliderLabel(el.name);
    $$(".preset").forEach(p => p.classList.remove("active"));
    changed();
  });
  $$(".preset").forEach(b => b.addEventListener("click", () => applyPreset(b.dataset.preset)));
  const ms = $("#modelSelect");
  ms.innerHTML = S.meta.models.map(m => `<option value="${esc(m.name)}">${esc(m.name)}${m.name === S.meta.best_model ? " ★" : ""}</option>`).join("");
  ms.addEventListener("change", () => { S.model = ms.value; changed(0); });

  const d = {};
  for (const k of FORM_KEYS) d[k] = defaults[k];
  d.YrSold = 2008;
  S.typical = d;
  applyPreset("family");
}

function applyPreset(name) {
  const base = name === "typical" ? S.typical : { ...S.typical, ...PRESETS[name] };
  for (const k of FORM_KEYS) setField(k, base[k]);
  $$(".preset").forEach(p => p.classList.toggle("active", p.dataset.preset === name));
  changed(0);
}

function setField(name, v) {
  S.house[name] = v;
  const el = $(`[name="${name}"]`);
  if (el) {
    if (el.type === "checkbox") el.checked = v === "Y";
    else el.value = v;
    if (el.tagName === "SELECT" && el.value !== String(v)) {  // unseen value: add it
      el.insertAdjacentHTML("beforeend", `<option value="${esc(v)}">${esc(v)}</option>`); el.value = v;
    }
    if (el.type === "range") updateSliderLabel(name);
  }
  const seg = $(`.seg[data-name="${name}"]`);
  if (seg) $$("button", seg).forEach(b => b.classList.toggle("on", b.dataset.v === String(v)));
  const st = $(`.stepper[data-name="${name}"] span`);
  if (st) st.textContent = v;
}

function updateSliderLabel(name) {
  const v = +S.house[name];
  $(`.slider-val[data-for="${name}"]`).innerHTML = `<b>${v}</b>/10 · ${QUAL_TEXT[v] || ""}`;
}

let debounce;
function changed(delay = 220) {
  clearTimeout(debounce);
  $("#price").classList.add("loading");
  debounce = setTimeout(predict, delay);
}

async function predict() {
  const id = ++S.reqId;
  try {
    const r = await post("/api/predict", { house: S.house, model: S.model });
    if (id !== S.reqId) return;  // a newer request is in flight
    S.last = r;
    renderEstimate(r);
    S.loaded.whatif = false;  // house changed, so What-if should refresh next time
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
  $("#priceRange").innerHTML = `Likely between <b>${money(r.low)}</b> and <b>${money(r.high)}</b>`;
  const lo = r.low * 0.85, hi = r.high * 1.15, span = hi - lo;
  $("#rangeFill").style.left = ((r.low - lo) / span * 100) + "%";
  $("#rangeFill").style.width = ((r.high - r.low) / span * 100) + "%";
  $("#rangeMarker").style.left = `calc(${(r.price - lo) / span * 100}% - 1.5px)`;
  $("#rangeMin").textContent = kmoney(lo); $("#rangeMax").textContent = kmoney(hi);

  $("#kPpsf").textContent = money(r.price_per_sqft);
  $("#kArea").textContent = `${fmt(r.living_area)} sq ft living area`;
  $("#kCons").textContent = money(r.consensus);
  $("#kSpread").textContent = `models agree within ±${r.spread_pct.toFixed(1)}%`;
  const diff = (r.price / r.comparables_median - 1) * 100;
  $("#kComp").textContent = (diff >= 0 ? "+" : "") + diff.toFixed(0) + "%";
  $("#kComp").style.color = Math.abs(diff) < 10 ? "var(--pos)" : "var(--warn)";
  $("#kCompS").textContent = `comps median ${money(r.comparables_median)}`;

  // drivers
  const box = $("#drivers");
  if (!r.explanation) {
    box.innerHTML = `<div class="callout"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M12 8v4m0 4h.01"/></svg><div><b>${esc(r.model)}</b> doesn't support per-house explanations. AdaBoost and PCA-based features have no fast exact SHAP. Pick another model to see the drivers.</div></div>`;
    $("#driverLegend").style.display = "none";
    $("#driverSub").textContent = "How each attribute moves the price compared with an average Ames home (SHAP values)";
  } else {
    $("#driverLegend").style.display = "";
    $("#driverSub").innerHTML = `Starting from the average Ames home (<b>${money(r.explanation.baseline)}</b>), each attribute pushes the ${esc(r.model)} estimate up or down`;
    const items = r.explanation.items;
    const maxAbs = Math.max(...items.map(i => Math.abs(i.pct)), 1);
    box.innerHTML = items.map(it => {
      const w = Math.abs(it.pct) / maxAbs * 50, pos = it.pct >= 0;
      const other = it.feature.includes("other features");
      return `<div class="driver ${other ? "other" : ""}">
        <div class="name" title="${esc(it.label)}">${esc(it.label)}${it.value !== "" ? `<small>${esc(it.value)}</small>` : ""}</div>
        <div class="bar-wrap"><div class="axis"></div><div class="bar ${pos ? "pos" : "neg"}" style="left:${pos ? 50 : 50 - w}%;width:${w}%"></div></div>
        <div class="pct ${pos ? "pos" : "neg"}">${pos ? "+" : ""}${it.pct.toFixed(1)}%</div></div>`;
    }).join("");
  }

  // all models
  const maxP = Math.max(...r.all_models.map(m => m.price));
  const minP = Math.min(...r.all_models.map(m => m.price)) * 0.8;
  $("#modelList").innerHTML = [...r.all_models].reverse().map(m => `
    <div class="model-row ${m.model === r.model ? "current" : ""}" data-model="${esc(m.model)}">
      <span>${esc(m.model)}</span>
      <div><div class="bar" style="width:${(m.price - minP) / (maxP - minP) * 100}%"></div></div>
      <span class="val">${money(m.price)}</span></div>`).join("");
  $$("#modelList .model-row").forEach(row => row.addEventListener("click", () => {
    S.model = row.dataset.model; $("#modelSelect").value = S.model; changed(0);
  }));
  $("#modelSelect").value = r.model;

  // comparables
  const sameNeighborhood = r.comparables.every(row => row.Neighborhood === S.house.Neighborhood);
  const location = sameNeighborhood ? esc(r.neighborhood_label) : "Ames";
  $("#compSub").innerHTML = `The closest matches that actually sold in <b>${location}</b>: similar size, quality and age. Their median sale price was <b>${money(r.comparables_median)}</b>.`;
  const cols = [["Living area", "GrLivArea", v => fmt(v) + " sq ft"], ["Basement", "TotalBsmtSF", v => fmt(v) + " sq ft"],
    ["Quality", "OverallQual", v => v + "/10"], ["Built", "YearBuilt", v => v], ["Beds", "BedroomAbvGr", v => v],
    ["Baths", "FullBath", v => v], ["Garage", "GarageCars", v => v + " car" + (v === 1 ? "" : "s")],
    ["Sold", "YrSold", v => v], ["Sale price", "SalePrice", v => `<b>${money(v)}</b>`]];
  $("#compTable").innerHTML = `<thead><tr>${cols.map(c => `<th class="${c[1] === "SalePrice" ? "num" : ""}">${c[0]}</th>`).join("")}</tr></thead>
    <tbody>${r.comparables.map(row => `<tr>${cols.map(c => `<td class="${c[1] === "SalePrice" ? "num" : ""}">${c[2](row[c[1]])}</td>`).join("")}</tr>`).join("")}</tbody>`;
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

/* ------------------------------------------------------------------ what-if */
function loadWhatIf() {
  const wf = S.meta.whatif_features;
  if (!S.wiModels.length) S.wiModels = [S.meta.best_model, "Random Forest", "Ridge (baseline)", "Decision Tree"];
  $("#wiFeatures").innerHTML = Object.entries(wf).map(([k, f]) =>
    `<button class="chip ${k === S.wiFeature ? "on" : ""}" data-f="${k}">${esc(f.label)}</button>`).join("");
  $("#wiModels").innerHTML = S.meta.models.map(m =>
    `<button class="chip model ${S.wiModels.includes(m.name) ? "on" : ""}" data-m="${esc(m.name)}">${esc(m.name)}</button>`).join("");
  $$("#wiFeatures .chip").forEach(c => c.onclick = () => { S.wiFeature = c.dataset.f; loadWhatIf(); });
  $$("#wiModels .chip").forEach(c => c.onclick = () => {
    const m = c.dataset.m;
    S.wiModels = S.wiModels.includes(m) ? S.wiModels.filter(x => x !== m) : [...S.wiModels, m];
    if (!S.wiModels.length) S.wiModels = [S.meta.best_model];
    loadWhatIf();
  });
  const h = S.house, nb = S.meta.options.Neighborhood.find(o => o.value === h.Neighborhood);
  $("#wiHouse").innerHTML = `<span class="muted" style="background:none;padding-left:0">Your house:</span>` +
    [nb ? nb.label : h.Neighborhood, `${fmt(h["1stFlrSF"] + h["2ndFlrSF"])} sq ft`, `quality ${h.OverallQual}/10`,
    `built ${h.YearBuilt}`, `${h.BedroomAbvGr} bed`, `${h.FullBath} bath`, `${h.GarageCars}-car garage`].map(s => `<span>${esc(s)}</span>`).join("") +
    ` <a href="#estimate" class="small" style="margin-left:6px">Edit →</a>`;
  runWhatIf();
}

let whatIfRequest = 0;
async function runWhatIf() {
  const id = ++whatIfRequest;
  const el = $("#wiChart");
  try {
    const r = await post("/api/whatif", { house: S.house, feature: S.wiFeature, models: S.wiModels });
    if (id !== whatIfRequest) return;
    const f = S.meta.whatif_features[r.feature];
    const current = r.current;
    const traces = Object.entries(r.curves).map(([m, ys]) => ({
      x: r.grid, y: ys, name: m, mode: "lines+markers", line: { width: 2.6, color: MODEL_COLORS[m], shape: "linear" },
      marker: { size: 5 }, hovertemplate: `<b>${m}</b><br>${f.label}: %{x}<br>Price: $%{y:,.0f}<extra></extra>`,
    }));
    Plotly.react(el, traces, layout({
      xaxis: { title: { text: `${f.label}${f.unit ? " (" + f.unit + ")" : ""}` } },
      yaxis: { title: { text: "Predicted price" }, tickprefix: "$", tickformat: ",.0f" },
      shapes: current != null ? [{ type: "line", x0: current, x1: current, yref: "paper", y0: 0, y1: 1, line: { dash: "dot", color: "#0f172a", width: 1.5 } }] : [],
      annotations: current != null ? [{ x: current, yref: "paper", y: 1.02, text: "your house", showarrow: false, font: { size: 11 } }] : [],
      margin: { l: 80, r: 20, t: 24, b: 50 }, legend: { orientation: "h", y: -0.2 },
    }), PLOT_CFG);
    // summary: effect of moving from the current value one step up
    const idx = r.grid.reduce((bi, g, i) => Math.abs(g - current) < Math.abs(r.grid[bi] - current) ? i : bi, 0);
    $("#wiSummary").innerHTML = Object.entries(r.curves).map(([m, ys]) => {
      const total = ys[ys.length - 1] - ys[0];
      const up = idx < ys.length - 1 ? ys[idx + 1] - ys[idx] : null;
      return `<div class="wi-card" style="border-left-color:${MODEL_COLORS[m]}">
        <div class="m">${esc(m)}</div>
        <div class="d">${up == null ? "—" : (up >= 0 ? "+" : "−") + money(Math.abs(up))}</div>
        <div class="r">for +${f.step} ${esc(f.unit || "")} from your house · full range ${total >= 0 ? "+" : "−"}${kmoney(Math.abs(total))}</div></div>`;
    }).join("");
    S.loaded.whatif = true;
  } catch (e) {
    if (id !== whatIfRequest) return;
    el.innerHTML = `<div class="error">${esc(e.message)}</div>`;
  }
}

/* ------------------------------------------------------------------ market */
async function loadMarket() {
  if (S.loaded.market) return;
  const m = S.market = await api("/api/market");
  S.loaded.market = true;
  const s = m.summary;
  $("#mkStats").innerHTML = [
    ["Sales in dataset", fmt(s.n), "Ames, Iowa · 2006–2010"],
    ["Median sale price", money(s.median), `mean ${money(s.mean)}`],
    ["Median price / sq ft", money(s.ppsf), "of above-ground living area"],
    ["Price range", `${kmoney(s.min)} – ${kmoney(s.max)}`, "cheapest to most expensive"],
  ].map(([k, v, sub]) => `<div class="card stat"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${sub}</div></div>`).join("");

  const nb = [...m.neighborhoods].reverse();
  Plotly.react("mkNb", [{
    type: "bar", orientation: "h", x: nb.map(n => n.median_price), y: nb.map(n => n.label),
    marker: { color: nb.map(n => n.price_per_sqft), colorscale: [[0, "#c7d7fe"], [1, "#1e3a8a"]], showscale: true,
      colorbar: { title: { text: "$/sq ft", side: "right" }, thickness: 10, len: 0.5, tickprefix: "$" } },
    customdata: nb.map(n => [n.count, n.price_per_sqft, n.median_year, n.median_area]),
    hovertemplate: "<b>%{y}</b><br>Median price: $%{x:,.0f}<br>$/sq ft: $%{customdata[1]:.0f}<br>Sales: %{customdata[0]}<br>Typical build year: %{customdata[2]:.0f}<br>Typical size: %{customdata[3]:,.0f} sq ft<extra></extra>",
  }], layout({ margin: { l: 150, r: 10, t: 4, b: 40 }, xaxis: { tickprefix: "$", tickformat: ".3~s" }, yaxis: { tickfont: { size: 11 } } }), PLOT_CFG);

  const sel = $("#mkFilter");
  sel.innerHTML = `<option value="">All neighbourhoods</option>` + m.neighborhoods.slice().sort((a, b) => a.label.localeCompare(b.label))
    .map(n => `<option value="${esc(n.Neighborhood)}">${esc(n.label)}</option>`).join("");
  sel.onchange = drawScatter;
  drawScatter();

  Plotly.react("mkYear", [{
    x: m.yearly.year, y: m.yearly.median, mode: "lines+markers+text", text: m.yearly.median.map(kmoney), textposition: "top center",
    line: { color: "#0f766e", width: 3 }, marker: { size: 8 }, hovertemplate: "%{x}: $%{y:,.0f}<extra></extra>",
  }], layout({ margin: { l: 60, r: 16, t: 20, b: 30 }, yaxis: { tickprefix: "$", tickformat: ".3~s", range: [140000, 180000] }, xaxis: { dtick: 1 } }), PLOT_CFG);
}

function drawScatter() {
  const p = S.market.points, f = $("#mkFilter").value;
  const idx = p.Neighborhood.map((n, i) => (!f || n === f) ? i : -1).filter(i => i >= 0);
  const pick = k => idx.map(i => p[k][i]);
  Plotly.react("mkScatter", [{
    type: "scatter", mode: "markers", x: pick("GrLivArea"), y: pick("SalePrice"),
    marker: { size: f ? 8 : 5, color: pick("OverallQual"), colorscale: "Viridis", cmin: 1, cmax: 10, opacity: 0.7,
      colorbar: { title: { text: "Quality" }, thickness: 10, len: 0.7 } },
    customdata: idx.map(i => [p.OverallQual[i], p.YearBuilt[i], p.Neighborhood[i]]),
    hovertemplate: "%{x:,} sq ft · $%{y:,.0f}<br>Quality %{customdata[0]} · built %{customdata[1]}<br>%{customdata[2]}<extra></extra>",
  }], layout({ xaxis: { title: { text: "Above-ground living area (sq ft)" } }, yaxis: { tickprefix: "$", tickformat: ".3~s" }, margin: { l: 60, r: 10, t: 6, b: 44 } }), PLOT_CFG);
}

/* ------------------------------------------------------------------ models */
const GUIDE = {
  "Ridge (baseline)": "Linear regression with an L2 penalty that shrinks coefficients to avoid overfitting. Predicts log price as a weighted sum of all features. Fast and transparent, and surprisingly strong here thanks to the log target and engineered features.",
  "PCA + Ridge": "First compresses the 224 standardised features into a few uncorrelated principal components (directions of maximum variance), then fits Ridge on them. Removes multicollinearity but can discard signal that is useful for price.",
  "Decision Tree": "A single tree of yes/no questions (e.g. 'quality > 7?') chosen to reduce prediction error the most at each split. Easy to read, but it predicts in coarse steps and overfits easily.",
  "Random Forest": "Bagging: hundreds of deep trees, each trained on a bootstrap sample with a random subset of features, then averaged. Averaging reduces variance compared with one tree.",
  "AdaBoost": "Boosting by re-weighting: each new tree focuses on the houses the previous ones predicted worst, and trees get weighted votes. The earliest boosting algorithm.",
  "Gradient Boosting": "Boosting by gradient descent: each shallow tree is fit to the residual errors of the ensemble so far, and a learning rate shrinks each step.",
  "XGBoost": "An optimised gradient boosting with second-order gradients, L1/L2 regularisation on leaf weights, column subsampling and histogram-based splits.",
  "LightGBM": "Gradient boosting that grows trees leaf-wise (always splitting the most useful leaf) with histogram binning. Very fast, here the fastest booster to train.",
  "CatBoost": "Gradient boosting with symmetric (oblivious) trees and ordered boosting to reduce target leakage. Robust defaults, and the best model on this data.",
};

async function loadModels() {
  if (!S.bench) S.bench = (await api("/api/benchmark")).rows;
  const b = S.bench, best = [...b].sort((x, y) => x.RMSE - y.RMSE)[0];
  const fastest = [...b].sort((x, y) => x.Train_time_s - y.Train_time_s)[0];
  const smallest = [...b].sort((x, y) => x.Size_KB - y.Size_KB)[0];
  $("#mdIntro").textContent = `Nine models were tuned with 5-fold cross-validation on ${fmt(S.meta.train_rows)} training houses, then scored once on ${fmt(S.meta.test_rows)} houses they had never seen.`;
  $("#mdStats").innerHTML = [
    ["Most accurate", best.Model, `RMSE ${money(best.RMSE)} · R² ${best.R2.toFixed(3)}`],
    ["Typical error", best.MAPE_.toFixed(1) + "%", `mean absolute % error (${best.Model})`],
    ["Fastest to train", fastest.Model, `${fastest.Train_time_s.toFixed(2)} s · RMSE ${money(fastest.RMSE)}`],
    ["Smallest model", smallest.Model, `${fmt(smallest.Size_KB)} KB on disk`],
  ].map(([k, v, s]) => `<div class="card stat"><div class="k">${k}</div><div class="v" style="font-size:${v.length > 12 ? 20 : 25}px">${esc(v)}</div><div class="s">${s}</div></div>`).join("");
  renderBenchTable();

  const metrics = { RMSE: "RMSE ($)", MAE: "MAE ($)", MAPE_: "MAPE (%)", R2: "R²", Train_time_s: "Train time", Size_KB: "Size" };
  $("#mdMetric").innerHTML = Object.entries(metrics).map(([k, l]) => `<button class="chip ${k === S.mdMetric ? "on" : ""}" data-k="${k}">${l}</button>`).join("");
  $$("#mdMetric .chip").forEach(c => c.onclick = () => { S.mdMetric = c.dataset.k; loadModels(); });
  const k = S.mdMetric, higher = k === "R2";
  const sorted = [...b].sort((x, y) => higher ? x[k] - y[k] : y[k] - x[k]);
  const fmtV = v => k === "RMSE" || k === "MAE" ? money(v) : k === "R2" ? v.toFixed(3) : k === "MAPE_" ? v.toFixed(2) + "%" : k === "Size_KB" ? fmt(v) + " KB" : v.toFixed(2) + " s";
  Plotly.react("mdBar", [{
    type: "bar", orientation: "h", y: sorted.map(r => r.Model), x: sorted.map(r => r[k]),
    marker: { color: sorted.map(r => MODEL_COLORS[r.Model]) }, text: sorted.map(r => fmtV(r[k])), textposition: "outside", cliponaxis: false,
    hovertemplate: "%{y}: %{text}<extra></extra>",
  }], layout({
    margin: { l: 130, r: 70, t: 4, b: 36 },
    xaxis: { type: (k === "Train_time_s" || k === "Size_KB") ? "log" : "linear", rangemode: "tozero" },
  }), PLOT_CFG);

  const maxSize = Math.max(...b.map(r => r.Size_KB));
  Plotly.react("mdScatter", [{
    type: "scatter", mode: "markers+text", x: b.map(r => r.Train_time_s), y: b.map(r => r.RMSE), text: b.map(r => r.Model),
    textposition: "top center", textfont: { size: 11 },
    marker: { size: b.map(r => 12 + Math.sqrt(r.Size_KB / maxSize) * 46), color: b.map(r => MODEL_COLORS[r.Model]), opacity: 0.8, line: { color: "#fff", width: 1.5 } },
    customdata: b.map(r => [r.Size_KB, r.Latency_ms_per_row]),
    hovertemplate: "<b>%{text}</b><br>Train: %{x:.2f}s<br>RMSE: $%{y:,.0f}<br>Size: %{customdata[0]:,.0f} KB<br>Latency: %{customdata[1]:.1f} ms/house<extra></extra>",
  }], layout({ xaxis: { type: "log", title: { text: "Training time (s, log scale)" } }, yaxis: { title: { text: "Test RMSE" }, tickprefix: "$", tickformat: ",.0f" }, margin: { l: 70, r: 20, t: 10, b: 50 } }), PLOT_CFG);

  $("#mdGuide").innerHTML = b.map(r => `<div class="card"><h4>${esc(r.Model)} <span class="tag ${r.Family}">${r.Family}</span></h4><p>${GUIDE[r.Model] || ""}</p>
    <p class="muted small" style="margin-top:8px">Test RMSE ${money(r.RMSE)} · R² ${r.R2.toFixed(3)} · ${esc(r.Complexity)}</p></div>`).join("");
}

function renderBenchTable() {
  const cols = [
    ["Model", "Model", null], ["Family", "Family", null], ["CV RMSLE", "CV_RMSLE", v => v.toFixed(4), "min"],
    ["Test RMSE", "RMSE", money, "min"], ["MAE", "MAE", money, "min"], ["MAPE", "MAPE_", v => v.toFixed(2) + "%", "min"],
    ["R²", "R2", v => v.toFixed(4), "max"], ["Train (s)", "Train_time_s", v => v.toFixed(2), "min"],
    ["Latency (ms)", "Latency_ms_per_row", v => v.toFixed(1), "min"], ["Size (KB)", "Size_KB", v => fmt(v), "min"],
  ];
  const { key, asc } = S.benchSort;
  const rows = [...S.bench].sort((a, b) => (typeof a[key] === "string" ? a[key].localeCompare(b[key]) : a[key] - b[key]) * (asc ? 1 : -1));
  const bestVal = {};
  cols.forEach(c => { if (c[3]) bestVal[c[1]] = (c[3] === "min" ? Math.min : Math.max)(...S.bench.map(r => r[c[1]])); });
  const bestModel = [...S.bench].sort((a, b) => a.RMSE - b.RMSE)[0].Model;
  $("#mdTable").innerHTML = `<thead><tr>${cols.map(c => `<th class="sortable ${c[2] ? "num" : ""}" data-k="${c[1]}">${c[0]}${key === c[1] ? (asc ? " ↑" : " ↓") : ""}</th>`).join("")}</tr></thead>
  <tbody>${rows.map(r => `<tr>${cols.map(c => {
    if (c[1] === "Model") return `<td><b>${esc(r.Model)}</b>${r.Model === bestModel ? '<span class="badge-best">BEST</span>' : ""}</td>`;
    if (c[1] === "Family") return `<td><span class="tag ${r.Family}">${r.Family}</span></td>`;
    return `<td class="num ${bestVal[c[1]] === r[c[1]] ? "best" : ""}">${c[2](r[c[1]])}</td>`;
  }).join("")}</tr>`).join("")}</tbody>`;
  $$("#mdTable th").forEach(th => th.onclick = () => {
    const k = th.dataset.k;
    S.benchSort = { key: k, asc: S.benchSort.key === k ? !S.benchSort.asc : !["R2"].includes(k) };
    renderBenchTable();
  });
}

/* ------------------------------------------------------------------ insights */
const FIG_CAPTIONS = {
  eda_target_distribution: "Sale price is right-skewed, and the log transform makes it symmetric",
  eda_missing_values: "Missing values: most mean 'feature absent', not 'unknown'",
  eda_key_relationships: "Price vs living area, quality, year built and neighbourhood",
  eda_target_correlation: "Correlation of each numeric feature with log price",
  eda_correlation_heatmap: "Multicollinearity among the top features",
  eda_feature_distributions: "Distributions of key numeric features",
  eda_sale_condition: "Abnormal and family sales sell for less",
  ablation_drop_group: "A1 · Error increase when each feature group is removed",
  ablation_single_group: "A2 · Accuracy using a single feature group",
  ablation_topk: "A4 · Accuracy vs number of top features kept",
  ablation_pca: "A5 · PCA scree plot and accuracy vs number of components",
  viz_class_separation: "B1 · Price tiers in PCA and t-SNE space",
  viz_pred_vs_actual: "B2 · Predicted vs actual for every model",
  viz_residuals: "B3 · Residual diagnostics",
  viz_error_by_segment: "B4 · Where errors are largest: price tier and neighbourhood",
  viz_residual_correlation: "B5 · Do models make the same mistakes?",
  efficiency_tradeoff: "C · Accuracy vs training cost",
  efficiency_bars: "C · Training time, latency and model size",
  decision_tree_structure: "C · Structure of the tuned decision tree (top levels)",
  interp_permutation_importance: "F1 · Permutation importance across all 9 models",
  interp_shap_compare: "F2 · SHAP importance compared across models",
  interp_shap_beeswarm: "F2 · SHAP beeswarm for the best model",
  interp_shap_waterfall_expensive: "F3 · Explaining the most expensive test house",
  interp_shap_waterfall_cheap: "F3 · Explaining the cheapest test house",
  interp_partial_dependence: "F4 · Partial dependence and ICE curves",
};

async function loadInsights() {
  if (!S.insights) S.insights = await api("/api/insights");
  $("#inTabs").innerHTML = S.insights.map(s => `<button class="chip ${s.key === S.inKey ? "on" : ""}" data-k="${s.key}">${esc(s.title)}</button>`).join("");
  $$("#inTabs .chip").forEach(c => c.onclick = () => { S.inKey = c.dataset.k; loadInsights(); });
  const sec = S.insights.find(s => s.key === S.inKey);
  $("#inTitle").textContent = sec.title;
  $("#inText").innerHTML = sec.html || "";
  $("#inFigs").innerHTML = sec.figures.map(f => `<div class="card fig" data-src="/figures/${f}.png">
    <img src="/figures/${f}.png" alt="${esc(FIG_CAPTIONS[f] || f)}" loading="lazy"><div class="cap">${esc(FIG_CAPTIONS[f] || f)}</div></div>`).join("");
  $$("#inFigs .fig").forEach(el => el.onclick = () => { $("#lightbox img").src = el.dataset.src; $("#lightbox").classList.add("open"); });
}
$("#lightbox").onclick = () => $("#lightbox").classList.remove("open");
document.addEventListener("keydown", e => { if (e.key === "Escape") $("#lightbox").classList.remove("open"); });

/* ------------------------------------------------------------------ batch */
function loadBatch() {
  if (!S.btModels.length) S.btModels = [S.meta.best_model];
  $("#btModels").innerHTML = S.meta.models.map(m => `<button class="chip model ${S.btModels.includes(m.name) ? "on" : ""}" data-m="${esc(m.name)}">${esc(m.name)}</button>`).join("");
  $$("#btModels .chip").forEach(c => c.onclick = () => {
    const m = c.dataset.m;
    S.btModels = S.btModels.includes(m) ? S.btModels.filter(x => x !== m) : [...S.btModels, m];
    if (!S.btModels.length) S.btModels = [S.meta.best_model];
    loadBatch();
  });
  if (S.loaded.batch) return;
  S.loaded.batch = true;
  const dz = $("#dropzone"), input = $("#fileInput");
  const setFile = f => {
    if (!f) return;
    S.btFile = f;
    $("#dzTitle").textContent = f.name;
    $("#dzSub").textContent = `${(f.size / 1024).toFixed(1)} KB · click to choose another file`;
    $("#btRun").disabled = false;
  };
  input.onchange = () => setFile(input.files[0]);
  ["dragenter", "dragover"].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add("drag"); }));
  ["dragleave", "drop"].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove("drag"); }));
  dz.addEventListener("drop", e => setFile(e.dataTransfer.files[0]));
  $("#btRun").onclick = runBatch;
}

async function runBatch() {
  if (!S.btFile) return;
  const fd = new FormData();
  fd.append("file", S.btFile);
  fd.append("models", S.btModels.join("|"));
  $("#btRun").disabled = true;
  $("#btStatus").innerHTML = `<span class="spinner"></span> Valuing houses…`;
  try {
    const r = await api("/api/batch", { method: "POST", body: fd });
    $("#btStatus").textContent = "";
    const pcols = r.columns.filter(c => c.startsWith("pred_"));
    const avgs = pcols.map(c => { const i = r.columns.indexOf(c); const vals = r.rows.map(x => x[i]); return vals.reduce((a, b) => a + b, 0) / vals.length; });
    const blob = URL.createObjectURL(new Blob([r.csv], { type: "text/csv" }));
    $("#btResult").innerHTML = `
      <div class="stat-cards">
        <div class="card stat"><div class="k">Houses valued</div><div class="v">${fmt(r.n)}</div><div class="s">${r.missing_filled ? r.missing_filled + " missing columns filled with typical values" : "all columns provided"}</div></div>
        ${pcols.slice(0, 2).map((c, i) => `<div class="card stat"><div class="k">Average estimate · ${esc(c.slice(5))}</div><div class="v">${money(avgs[i])}</div><div class="s">across ${fmt(r.rows.length)} shown rows</div></div>`).join("")}
        ${r.mape ? Object.entries(r.mape).slice(0, 1).map(([m, v]) => `<div class="card stat"><div class="k">Accuracy vs your SalePrice</div><div class="v">${v.toFixed(1)}%</div><div class="s">MAPE · ${esc(m)}</div></div>`).join("") : ""}
      </div>
      ${r.missing_filled > 20 ? `<div class="callout" style="margin-bottom:14px"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M12 8v4m0 4h.01"/></svg><div>${r.missing_filled} columns weren't in your file, so typical values were used. Estimates are less precise with fewer attributes.</div></div>` : ""}
      <div class="card">
        <div class="card-pad" style="display:flex;justify-content:space-between;align-items:center;padding-bottom:8px">
          <div><h3>Results</h3><div class="card-sub">${r.n > r.rows.length ? `Showing first ${r.rows.length} of ${r.n}. Download for all rows.` : `${r.n} rows`}</div></div>
          <a class="btn primary" href="${blob}" download="casacast_predictions.csv"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 3v12m0 0-4-4m4 4 4-4M4 17v3h16v-3"/></svg>Download CSV</a>
        </div>
        <div class="table-wrap" style="max-height:520px;overflow:auto"><table>
          <thead><tr>${r.columns.map(c => `<th class="${c.startsWith("pred_") || c === "SalePrice" ? "num" : ""}">${esc(c.startsWith("pred_") ? c.slice(5) : c)}</th>`).join("")}</tr></thead>
          <tbody>${r.rows.map(row => `<tr>${row.map((v, i) => { const c = r.columns[i]; const num = c.startsWith("pred_") || c === "SalePrice"; return `<td class="${num ? "num" : ""}">${num ? money(v) : esc(v)}</td>`; }).join("")}</tr>`).join("")}</tbody>
        </table></div>
      </div>`;
  } catch (e) {
    $("#btStatus").textContent = "";
    $("#btResult").innerHTML = `<div class="error">${esc(e.message)}</div>`;
  } finally {
    $("#btRun").disabled = false;
  }
}

/* ------------------------------------------------------------------ boot */
(async function boot() {
  try {
    S.meta = await api("/api/meta");
    S.model = S.meta.best_model;
    $("#statusDot").className = "status-dot ok";
    $("#statusText").textContent = `${S.meta.models.length} models loaded`;
    buildForm();
    route();
  } catch (e) {
    $("#statusDot").className = "status-dot err";
    $("#statusText").textContent = "Backend offline";
    $("main").insertAdjacentHTML("afterbegin", `<div class="error" style="margin-bottom:16px">Couldn't reach the CasaCast API (${esc(e.message)}). Start it with <code>uvicorn webapp.server:app --port 8000</code>.</div>`);
    route();
  }
})();
