import { drawBars, drawLines, drawMap, drawScatter } from "./charts.js";

const $ = (q, root = document) => root.querySelector(q);
const $$ = (q, root = document) => [...root.querySelectorAll(q)];
const safe = (v = "") => String(v ?? "").replace(/[&<>"']/g, c => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
})[c]);
const usd = v => v == null ? "Unavailable" : new Intl.NumberFormat("en-US", {
  style: "currency", currency: "USD", maximumFractionDigits: 0
}).format(v);
const count = n => Number(n).toLocaleString("en-US");
const pct = n => (100 * n).toFixed(2) + "%";
const title = s => String(s).replaceAll("_", " ").replace(/\b\w/g, c => c.toUpperCase());
const pages = {valuation:"Property valuation", market:"Market Explorer", research:"Model Research",
  "what-if":"What-if Analysis", batch:"Batch Valuation", methods:"Methodology"};
const names = {locked_ensemble:"CasaCast full stack", limited_gbm:"Limited-input GBM", stack_top5:"Top-five stack",
  stack_boost4:"Lightweight stack", pca_ridge:"PCA Ridge", gbm:"GBM", xgboost:"XGBoost", lightgbm:"LightGBM",
  catboost:"CatBoost", adaboost:"AdaBoost", core_ols:"Core OLS", full_ridge:"Baseline Ridge"};
const warnings = {
  missing_location:"Verified coordinates were not supplied. Local coverage and comparables may be limited.",
  thin_spatial_support:"Few training sales support this location.",
  rare_borough_type:"This borough and property-type combination had limited training support.",
  impossible_geometry:"The supplied lot or building measurements are inconsistent.",
  geometry_sensitive:"Inconsistent frontage or depth is masked by the locked full model.",
  range_extrapolation:"One or more facts are beyond the development range.",
  unseen_category:"A supplied category has limited support.",
  high_missingness:"Several property inputs are missing.",
  high_disagreement:"The constituent models disagree more than usual.",
  numerical_boundary:"The estimate is close to a numerical support limit.",
  unsupported_contract:"Some property facts are outside the supported model scope.",
  limited_luxury_interval_coverage:"The full interval covered 49.44% of independent 2024 luxury sales.",
  unsupported_extreme_low_price:"Neither mode covered any of the 34 independent sales at or below $25,000.",
  limited_borough_interval_coverage:"Brooklyn and Manhattan had below-nominal interval coverage in 2024.",
  unit_count_and_property_type_disagree:"The unit count and declared property type disagree.",
  outside_observed_calibration_year:"2024 is a supported historical evaluation year. Interval parameters were fitted on 2023 sales, so this date requires a review caution."
};
let meta, latestProperty, current, loaded = {};
let marketSequence = 0, researchSequence = 0;
let batchURL;

async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const fields = data.errors?.map(e => e.field.replace(/^body\./, "") + " — " + e.message).join(" ");
    throw new Error(fields || data.detail || "The request could not be completed.");
  }
  return data;
}
const json = body => ({method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
const modeName = mode => mode === "full" ? "Full inputs" : "Limited inputs";
const name = k => names[k] || title(k);
const opts = entries => Object.entries(entries).map(([key, label]) =>
  '<option value="' + safe(key) + '">' + safe(label) + '</option>').join("");
function message(el, text, error = false) {
  el.textContent = text;
  el.classList.toggle("error", error);
}
function setBusy(form, busy, label) {
  const button = $('button[type="submit"]', form);
  if (!button) return;
  button.dataset.label ||= button.textContent;
  button.textContent = busy ? label : button.dataset.label;
  button.disabled = busy;
  form.setAttribute("aria-busy", String(busy));
}
function table(heads, rows, label) {
  return '<div class="table-wrap" tabindex="0" aria-label="' + safe(label) + '"><table><thead><tr>' +
    heads.map((h,i) => '<th scope="col"' + (i ? ' class="num"' : '') + '>' + safe(h) + '</th>').join("") +
    '</tr></thead><tbody>' +
    rows.map(({cells, emphasize}) => '<tr' + (emphasize ? ' class="emphasis"' : '') + '>' +
      cells.map((cell,i) => i ? '<td class="num">' + safe(cell) + '</td>' :
        '<th scope="row">' + safe(cell) + '</th>').join("") + '</tr>').join("") +
    '</tbody></table></div>';
}
function panel(titleText, sub, id, map = false) {
  return '<figure class="panel chart-card"><h2>' + safe(titleText) + '</h2><p>' + safe(sub) +
    '</p><canvas id="' + safe(id) + '" role="img" aria-label="' + safe(titleText) + '"' +
    (map ? ' class="map"' : '') + '></canvas><figcaption id="' + safe(id) + '-caption"></figcaption></figure>';
}
const fact = (label, value) => '<div><dt>' + safe(label) + '</dt><dd>' + safe(value) + '</dd></div>';

function setPage() {
  const requested = location.hash.slice(1);
  if (requested === "main-content") return;
  const page = pages[requested] ? requested : "valuation";
  if (page !== current) {
    current = page;
    $$(".page").forEach(s => {s.hidden = s.id !== page;});
    $$("nav a").forEach(a => {
      if (a.hash === "#" + page) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    });
    document.title = pages[page] + " · CasaCast";
    window.scrollTo(0, 0);
  }
  if (!meta || loaded[page]) return;
  if (page === "market") { loaded[page] = true; loadMarket(); }
  if (page === "research") { loaded[page] = true; loadResearch(); loadInsights(); }
}
window.addEventListener("hashchange", setPage);
setPage();

function fieldHTML(field) {
  const suffix = ["ft", "ft²"].includes(field.unit) ? " (" + field.unit + ")" : "";
  const label = safe(field.label + suffix);
  if (field.categories) {
    return '<label data-extra="' + String(!field.limited) + '">' + label +
      '<select name="' + safe(field.id) + '" data-value-type="category"><option value="">Unknown</option>' +
      field.categories.map(x => '<option>' + safe(x) + '</option>').join("") + '</select></label>';
  }
  const min = {latitude:40.4, longitude:-74.3, yearbuilt:1600, unitsres:1, numfloors:0.1};
  const max = {latitude:41, longitude:-73.65, yearbuilt:2024, unitsres:3, residential_floor_share:1};
  const bounds = ' min="' + (min[field.id] ?? (field.required ? 1 : 0)) + '"' +
    (max[field.id] !== undefined ? ' max="' + max[field.id] + '"' : "");
  const step = ["yearbuilt","unitsres","numbldgs"].includes(field.id) ? "1" : "any";
  return '<label data-extra="' + String(!field.limited) + '">' + label + '<input type="number" name="' +
    safe(field.id) + '" data-value-type="number" step="' + step + '"' + bounds +
    (field.required ? ' required placeholder="Enter area"' : ' placeholder="Unknown"') + '></label>';
}

function formMarkup(form, scenario = false) {
  const borough = opts(meta.boroughs), types = opts(meta.property_types);
  const indexed = Object.fromEntries(meta.fields.map(f => [f.id,f]));
  const order = ["bldgarea","lotarea","yearbuilt","unitsres","numfloors"];
  const primary = order.map(key => fieldHTML(indexed[key])).join("");
  const position = ["latitude","longitude"].map(key => fieldHTML(indexed[key])).join("");
  const extra = meta.fields.filter(f => !f.limited).map(fieldHTML).join("");
  $("[data-property-fields]", form).innerHTML =
    '<fieldset class="form-section"><legend>Location and date</legend><div class="fields">' +
    '<label>Borough<select name="borough" required><option value="">Select borough</option>' + borough + '</select></label>' +
    '<label>Property type<select name="property_type" required><option value="">Select property type</option>' + types + '</select></label>' +
    '<label>Valuation date<input name="valuation_date" type="date" min="' + meta.start + '" max="' + meta.end + '" required></label>' +
    '<label>Input mode<select name="mode"><option value="limited">Limited inputs</option><option value="full">Full inputs</option></select></label></div>' +
    '<p class="hint" data-date-note>Choose a historical date from 2023 or 2024.</p></fieldset>' +
    '<fieldset class="form-section"><legend>Building and lot</legend><div class="fields">' + primary + '</div></fieldset>' +
    '<details class="form-section"><summary>Parcel and geographic details</summary><div class="fields">' + position +
    '<label class="span-2">Borough, block and lot (BBL)<input name="bbl" inputmode="numeric" pattern="[1-5][0-9]{9}" maxlength="10" placeholder="10 digits"><span class="input-note">Coordinates and BBL help find nearby recorded sales and exclude the same parcel.</span></label></div></details>' +
    '<fieldset class="form-section" data-full hidden><legend>Historical source details</legend><p class="hint">Enter the date these source facts became available. Full inputs require a source date on or before the valuation date.</p>' +
    '<div class="fields"><label class="span-2">Source facts available on<input type="date" name="source_available_on"></label>' + extra + '</div></fieldset>' +
    (scenario ? "" : '<details class="form-section"><summary>Compare with a recorded or asking price</summary><div class="fields">' +
      '<label>Observed amount (USD)<input name="observed_price_usd" type="number" min="1" step="any" placeholder="Enter amount"></label>' +
      '<label>Amount type<select name="observed_price_kind"><option value="sale">Recorded sale</option><option value="listing">Asking price</option></select></label></div>' +
      '<p class="hint">This amount is used only to flag discrepancies after estimating the property value.</p></details>');
  const valuationDate = form.elements.valuation_date;
  const dateNote = $("[data-date-note]", form);
  const refreshDate = () => {
    const value = valuationDate.value;
    dateNote.textContent = value?.startsWith("2024") ?
      "2024 is supported for historical analysis. Intervals were calibrated on 2023 sales." :
      "The model supports historical valuations in 2023 and 2024.";
    form.elements.source_available_on.max = value || meta.end;
    const year = Number(value?.slice(0,4));
    if (year) form.elements.yearbuilt.max = year;
  };
  const mode = form.elements.mode;
  const refreshMode = () => {
    const full = mode.value === "full";
    $("[data-full]", form).hidden = !full;
    form.elements.source_available_on.required = full;
    $$("[data-full] input, [data-full] select", form).forEach(el => { el.disabled = !full; });
  };
  valuationDate.addEventListener("change", refreshDate);
  mode.addEventListener("change", refreshMode);
  form.addEventListener("invalid", event => {
    const instruction = {source_available_on:"Enter the historical source date to use full inputs.",
      valuation_date:"Enter a valuation date between January 2023 and December 2024."}[event.target.name];
    if (instruction) message($("[data-message]",form),instruction,true);
  }, true);
  refreshMode();
}

function collect(form) {
  const data = new FormData(form);
  const output = {valuation_date:data.get("valuation_date"), borough:data.get("borough"),
    property_type:data.get("property_type"), mode:data.get("mode"), fields:{}};
  for (const field of meta.fields) {
    const value = data.get(field.id);
    if (value !== null && value !== "") output.fields[field.id] = field.categories ? value : Number(value);
  }
  for (const key of ["bbl","source_available_on","observed_price_kind"]) if (data.get(key)) output[key] = data.get(key);
  if (data.get("observed_price_usd")) output.observed_price_usd = Number(data.get("observed_price_usd"));
  return output;
}

function fill(form, data) {
  for (const input of $$("[data-property-fields] input, [data-property-fields] select", form)) {
    const value = data[input.name] ?? data.fields?.[input.name];
    if (input.name === "observed_price_kind" && value == null) input.value = "sale";
    else input.value = value ?? "";
  }
  form.elements.mode.dispatchEvent(new Event("change"));
  form.elements.valuation_date.dispatchEvent(new Event("change"));
}

function valuationEmpty() {
  $("#valuation-result").innerHTML = '<p class="eyebrow">Valuation result</p><h2>Your estimate will appear here</h2>' +
    '<p class="muted">Enter the property details to generate a historical estimate and prediction interval.</p>' +
    '<dl class="facts">' + fact("Estimated value","USD") + fact("Prediction interval","80% nominal") +
    fact("Comparable transactions","When available") + '</dl>';
}
valuationEmpty();

function coverageMarkup(rows) {
  const all = rows.filter(r => r.group === "overall");
  const luxury = rows.find(r => r.mode === "full" && r.segment === "above_2m");
  const cheap = rows.find(r => r.mode === "full" && r.segment === "at_or_below_25k");
  return '<div class="coverage-grid">' + all.map(r => '<div><strong>' + pct(r.coverage) + '</strong><span>' +
    modeName(r.mode) + ' observed coverage</span></div>').join("") +
    '</div><p>At an 80% nominal level, full-input coverage fell to <strong>' + pct(luxury.coverage) +
    '</strong> above $2 million and covered <strong>' + cheap.covered + ' of ' + cheap.rows +
    '</strong> sales at or below $25,000.</p>';
}

function valuationResult(result) {
  const price = result.interval_usd ? result.interval_usd.map(usd).join(" – ") : "Unavailable";
  const codes = result.warnings || [];
  const notable = codes.map(k => warnings[k] || title(k));
  const missing = result.missing_features.map(k => meta.fields.find(f => f.id === k)?.label || title(k));
  const comp = result.comparable_sales || [];
  const gap = result.discrepancy;
  let discrepancy = "";
  if (gap) {
    const label = {
      review_required:"Price discrepancy requires review", potentially_above_estimate:"Amount above the estimated range",
      potentially_below_estimate:"Amount below the estimated range", within_estimated_range:"Amount within the estimated range",
      outside_interval_below_practical_threshold:"Outside the interval, with a small relative difference"
    }[gap.status] || title(gap.status);
    discrepancy = '<div class="notice"><strong>' + safe(label) + '</strong><p>' +
      (gap.price_kind === "sale" ? "Recorded sale" : "Asking price") + ' differs by ' + usd(gap.gap_usd) +
      ' (' + gap.gap_percent_of_estimate.toFixed(1) + '% of the estimate). Review the transaction circumstances.</p></div>';
  }
  $("#valuation-result").innerHTML = '<p class="eyebrow">Estimated property value</p><div class="valuation-main">' +
    usd(result.estimate_usd) + '</div><dl class="facts">' + fact("Historical valuation date",result.valuation_date) +
    fact(Math.round(result.nominal_level * 100) + "% nominal prediction interval",price) +
    fact("Input mode",modeName(result.input_mode)) + '</dl><p class="interval-caption">An interval is not a guaranteed probability for this individual property.</p>' +
    (notable.length ? '<div class="notice"><strong>Review the input and coverage warnings</strong><ul>' +
      notable.map(n => "<li>" + safe(n) + "</li>").join("") + '</ul></div>' : "") + discrepancy +
    '<details class="result-details"><summary>Model and input details</summary><p class="muted small-text">' +
    safe(result.version) + ' · ' + safe(name(result.predictor)) + ' · run ' + safe(result.run_id.slice(0,12)) + '</p>' +
    '<p class="small-text">' + (missing.length ? 'Missing values handled by the frozen pipeline: ' + safe(missing.join(", ")) :
      "No model input fields were missing.") + '</p>' +
    (result.model_disagreement_log1p == null ? "" : '<p class="small-text">Constituent dispersion on log₁ₚ scale: ' +
      result.model_disagreement_log1p.toFixed(3) + '.</p>') + '<p class="small-text">' + safe(result.explanation) + '</p></details>' +
    '<details class="result-details"><summary>Comparable historical sales (' + comp.length + ')</summary>' +
    (comp.length ? table(["Recorded sale","Amount","Distance","Recorded availability"],
      comp.map(c => ({cells:[c.sale_date, usd(c.sale_price_usd), c.distance_km.toFixed(2) + " km", c.observable_date]})),
      "Historical comparable sales") : '<p class="muted small-text">No matching records are available at this valuation date. Supply both coordinates and the parcel BBL to search the dated reference.</p>') +
    '</details>';
}

async function loadMarket() {
  const seq = ++marketSequence;
  const form = $("#market-form"), query = new URLSearchParams();
  for (const [k,v] of new FormData(form)) if (v) query.set(k,v);
  message($("#market-status"),"Loading recorded sales…");
  setBusy(form,true,"Applying…");
  try {
    const data = await api("/api/market?" + query);
    if (seq !== marketSequence) return;
    const source = safe(data.source);
    $("#market-content").innerHTML = '<div class="market-summary"><div><strong>' +
      (data.summary.rows >= data.minimum_group ? count(data.summary.rows) : "Insufficient data") +
      '</strong><span>Eligible sales in selection</span></div><div><strong>' + usd(data.summary.median_usd) +
      '</strong><span>Median recorded sale</span></div></div><div class="chart-grid">' +
      panel("Quarterly median prices","Recorded sale price in nominal USD","market-trend") +
      panel("Median price by borough","Map reflects the year and property-type filters","market-map",true) +
      '</div>' + (data.trend.length ? '<details class="result-details"><summary>Quarterly sales data</summary>' +
        table(["Quarter","Eligible sales","Median price"],data.trend.map(r => ({cells:[r.period,count(r.rows),usd(r.median_usd)]})),
          "Quarterly sales data") + '</details>' : '') + '<section class="panel result-panel research-card"><h2>Sales by borough</h2>' +
      (data.regions.length ? table(["Borough","Eligible sales","Median price"],data.regions.map(r => ({
        cells:[meta.boroughs[r.borough_name],count(r.rows),usd(r.median_usd)], emphasize:r.borough_name === query.get("borough")
      })),"Market borough statistics") : '<p class="muted">No borough has enough observations for these filters.</p>') +
      '<p class="hint">' + source + ' Price statistics require at least ' + data.minimum_group + ' sales.</p></section>';
    const trend = data.trend;
    if (trend.length) drawLines($("#market-trend"), trend.map(x => x.period),
      [{label:"Median sale",values:trend.map(x => x.median_usd)}], "usd");
    $("#market-trend-caption").textContent = trend.length ? (trend[0].period + " to " + trend.at(-1).period) :
      "No quarter has enough sales for this selection.";
    const mapURL = "/boroughs.geojson";
    const boundaries = await api(mapURL);
    if (seq !== marketSequence) return;
    drawMap($("#market-map"), boundaries, data.regions);
    $("#market-map-caption").innerHTML = 'Darker green indicates a higher median. Grey indicates insufficient observations. ' +
      '<a href="https://data.cityofnewyork.us/d/gthc-hcne">NYC Planning borough boundaries</a>.';
    message($("#market-status"),trend.length ? "" : "No quarterly price trend is available for these filters.");
  } catch (err) { if (seq === marketSequence) message($("#market-status"),err.message,true); }
  finally { if (seq === marketSequence) setBusy(form,false); }
}

async function loadResearch() {
  const seq = ++researchSequence;
  const view = $('#research-controls [name="view"]').value;
  const segment = $('#research-controls [name="segment"]');
  const metric = $('#research-controls [name="metric"]');
  segment.disabled = view === "development";
  for (const op of [...metric.options]) op.disabled = view === "development" && !["rmsle","mae"].includes(op.value);
  if (metric.selectedOptions[0].disabled) metric.value = "rmsle";
  const query = new URLSearchParams({view});
  if (view === "final" && segment.value) query.set("segment",segment.value);
  message($("#research-status"),"Loading verified benchmarks…");
  try {
    const payload = await api("/api/benchmark?" + query);
    if (seq !== researchSequence) return;
    if (payload.segments) {
      const initial = segment.value;
      segment.innerHTML = '<option value="">All eligible transactions</option>' +
        payload.segments.map(r => '<option value="' + safe(r.segment) + '">' + safe(title(r.segment)) + '</option>').join("");
      segment.value = initial;
    }
    const stats = payload.rows.map(r => view === "development" ?
      {model:r.model, rows:r.rows_2022, rmsle:r.rmsle_2022, mae:r.mae_2022_usd, source:r.earlier_evidence} : r);
    const key = metric.value;
    stats.sort((a,b) => (a[key]-b[key]) * (key === "r2" ? -1 : 1));
    const properties = view === "development" ? ["rmsle","mae"] : ["rmsle","mae","rmse","mdape_pct","mape_pct","r2","bias"];
    const labels = {rmsle:"RMSLE",mae:"MAE",rmse:"RMSE",mdape_pct:"MdAPE",mape_pct:"MAPE",r2:"R²",bias:"Mean bias"};
    const text = (k, v) => v == null ? "Unavailable" :
      ["mae","rmse","bias"].includes(k) ? usd(v) : k.endsWith("_pct") ? v.toFixed(2)+"%" : v.toFixed(4);
    $("#research-content").innerHTML = '<section class="panel result-panel"><p class="eyebrow">' + safe(payload.period) +
      '</p><h2>Method benchmark</h2><p class="muted small-text">The locked CasaCast stack is highlighted. The 2024 results did not change its selection.</p>' +
      table(["Method","Rows",...properties.map(k => labels[k])],stats.map(r => ({
        cells:[name(r.model), count(r.rows), ...properties.map(k => text(k,r[k]))],emphasize:r.model === "locked_ensemble"
      })),"Model benchmark") +
      '<details class="result-details"><summary>Metric definitions</summary><p>RMSLE measures log-scale error. MAE is average absolute dollar error. RMSE gives larger misses more weight. MdAPE and MAPE summarize percentage errors. Bias is the estimate minus the recorded amount.</p></details></section>' +
      '<div class="research-card">' + panel("Comparison by "+labels[key],"Leading methods for the selected measure","research-chart") + '</div>';
    drawBars($("#research-chart"), stats.slice(0,7).map(r => [name(r.model),r[key]]),
      ["mae","rmse"].includes(key) ? "usd" : key.endsWith("_pct") ? "percent" : "number");
    message($("#research-status"),"");
  } catch (err) { if (seq === researchSequence) message($("#research-status"),err.message,true); }
}

async function loadInsights() {
  const root = $("#insights-content");
  try {
    const payload = await api("/api/insights");
    const observations = payload.coverage.filter(r => r.group === "overall" || r.segment === "above_2m" || r.segment === "at_or_below_25k");
    root.innerHTML = '<section class="panel result-panel research-card"><h2>Calibration and error analysis</h2>' +
      table(["Input and subgroup","Covered","Observed coverage","Median width"],observations.map(r => ({
        cells:[modeName(r.mode) + " · " + title(r.segment),r.covered + " / " + count(r.rows),pct(r.coverage),usd(r.median_width_usd)]
      })),"Final interval coverage") +
      '<div class="chart-grid figure-images">' + payload.figures.map(f =>
        '<img width="650" height="430" loading="lazy" src="' + safe(f.url) + '" alt="' + safe(f.alt) + '">').join("") +
      '</div><p class="hint">The 2024 date caution routes all observed-price comparisons to review.</p>' +
      '<a class="text-link" href="/api/review.csv">Download aggregate review results</a></section>' +
      '<div class="chart-grid research-card">' + panel("Model speed and error","Phase 10 development evidence","efficiency-plot") +
      panel("Feature group sensitivity","Phase 10 provisional top-five stack","importance-plot") + '</div>' +
      '<p class="hint">Development explainability describes model behavior across earlier rows. Individual feature attributions for the locked predictor are unavailable.</p>';
    drawScatter($("#efficiency-plot"), payload.efficiency.map(r => [r.warm_single_p50_ms, r.rmsle, r.pareto_rmsle_vs_latency]));
    $("#efficiency-plot-caption").textContent = "Lower latency and lower RMSLE are preferable. Green points mark the measured Pareto frontier.";
    drawBars($("#importance-plot"),payload.importance.map(r => [title(r.feature_or_group),r.mean_delta_rmsle]),"number");
    $("#importance-plot-caption").textContent = "Increase in RMSLE when a group was permuted. Analysis uses the earlier provisional model.";
  } catch(err) { root.textContent = err.message; }
}

function setRange() {
  const form = $("#scenario-form"), field = form.elements.sweep_field.value;
  const [label, lo, hi] = meta.sweeps[field];
  const base = Number(form.elements[field]?.value || latestProperty?.fields[field] || meta.preset.fields[field]);
  const integer = field === "unitsres";
  const low = Math.max(lo, integer ? Math.floor(base)-1 : Math.round(base*.8*100)/100);
  const high = Math.min(hi, integer ? Math.ceil(base)+1 : Math.round(base*1.2*100)/100);
  for (const n of ["sweep_min","sweep_max"]) { form.elements[n].min = lo; form.elements[n].max = hi; form.elements[n].step = integer ? "1" : "any"; }
  form.elements.sweep_min.value = low < high ? low : lo;
  form.elements.sweep_max.value = low < high ? high : hi;
  $("#sweep-hint").textContent = label + " supports a range from " + count(lo) + " to " + count(hi) + ".";
}

function scenarioResults(payload) {
  const palette = ["#285541","#9a6b46"];
  const labels = payload.inputs.map(x => count(x));
  const notable = [...new Set(payload.series.flatMap(series => series.values.flatMap(value => value.warnings)))];
  $("#scenario-result").innerHTML = '<p class="eyebrow">Scenario results</p><h2>' + safe(meta.sweeps[payload.field][0]) +
    '</h2><div class="chart-key">' + payload.series.map((r,i) => '<span><i class="swatch" style="background:' +
      palette[i] + '"></i>' + modeName(r.mode) + '</span>').join("") +
    '</div><canvas id="scenario-chart" role="img" aria-label="Property what-if estimates by input mode"></canvas>' +
    table(["Scenario","Estimated value","80% nominal interval","Warnings"],payload.series.flatMap(r =>
      r.values.map((v,i) => ({cells:[labels[i]+" · "+modeName(r.mode),usd(v.estimate_usd),
        v.interval_usd?.map(usd).join(" – ") || "Unavailable",String(v.warnings.length)]}))),"Scenario values") +
    '<p class="hint">Dependent inputs were recomputed. Treat changes as model associations. Warning counts indicate estimates requiring review.</p>' +
    (notable.length ? '<details class="result-details"><summary>Scenario warnings</summary><ul>' +
      notable.map(code => '<li>' + safe(warnings[code] || title(code)) + '</li>').join('') + '</ul></details>' : '');
  drawLines($("#scenario-chart"),labels,payload.series.map((r,i) => ({
    label:modeName(r.mode), values:r.values.map(v => v.estimate_usd), color:palette[i]})),"usd");
}

$("#market-form").addEventListener("submit", e => {e.preventDefault();loadMarket();});
$("#research-controls").addEventListener("change",loadResearch);
$("#batch-form").addEventListener("submit", async e => {
  e.preventDefault();
  const form=e.currentTarget, status=$("#batch-status"), file=form.elements.file.files[0];
  if (!file || !meta) return;
  if (!/\.csv$/i.test(file.name) || file.size > meta.batch_max_bytes) {
    message(status,"Choose a CSV file under 256 KiB.",true); return;
  }
  setBusy(form,true,"Processing…");
  message(status,"Validating and valuing the rows…");
  try {
    const data=await api("/api/batch",{method:"POST",body:new FormData(form)});
    if (batchURL) URL.revokeObjectURL(batchURL);
    batchURL=URL.createObjectURL(new Blob([data.csv],{type:"text/csv;charset=utf-8"}));
    $("#batch-result").innerHTML = '<p class="eyebrow">Results preview</p><h2>' + data.successful + ' of ' +
      data.rows.length + ' rows valued</h2><p class="hint">The download includes the full response for each row.</p>' +
      '<p><a class="button primary small" href="' + safe(batchURL) + '" download="casacast-valuations.csv">Download results</a></p>' +
      table(["Input ID","Row status","Estimate","Interval"], data.rows.slice(0,15).map(r => ({
        cells:[r.input_id || "Row "+r.row,r.error || "Valid",r.estimate_usd == null ? "—" : usd(r.estimate_usd),
          r.lower_usd == null ? "—" : usd(r.lower_usd)+" – "+usd(r.upper_usd)]
      })),"Batch row results");
    message(status,"CSV processing complete.");
  } catch(err) {message(status,err.message,true);}
  finally {setBusy(form,false);}
});

async function init() {
  meta = await api("/api/meta");
  $$("[data-boroughs]").forEach(el => el.insertAdjacentHTML("beforeend",opts(meta.boroughs)));
  $$("[data-types]").forEach(el => el.insertAdjacentHTML("beforeend",opts(meta.property_types)));
  const form = $("#valuation-form"), scenario = $("#scenario-form");
  formMarkup(form);
  formMarkup(scenario,true);
  $("#preset").disabled = false;
  $("#copy-property").disabled = false;
  $("button[type=submit]",form).disabled = false;
  $("button[type=submit]",scenario).disabled = false;
  $("#coverage-summary").innerHTML=coverageMarkup(meta.coverage);
  $("#methods-coverage").innerHTML='<div class="coverage-summary">'+coverageMarkup(meta.coverage)+'</div>';
  $("#field-definitions").innerHTML=table(["Field","Meaning","Unit"],meta.fields.map(f => ({
    cells:[f.label,f.description,f.unit]
  })),"Field definitions");
  $("#batch-limit").textContent="Up to " + meta.batch_max_rows + " rows and 256 KiB per file. Use a unique ID for each property.";
  $("#sweep-field").innerHTML=opts(Object.fromEntries(Object.entries(meta.sweeps).map(([k,v]) => [k,v[0]])));
  $("#sweep-field").addEventListener("change",setRange);
  $("#preset").addEventListener("click",() => {
    fill(form,meta.preset);
    message($("[data-message]",form),"Illustrative profile from " + count(meta.preset_rows) +
      " Queens single-family development sales. Coordinates are left unknown.");
  });
  $("#copy-property").addEventListener("click",() => {
    const vals=collect(form);
    const base=vals.borough && vals.property_type ? vals : meta.preset;
    fill(scenario,base);
    setRange();
    message($("[data-message]",scenario),base === meta.preset ? "Illustrative profile loaded from development sales." : "Valuation details loaded.");
  });
  form.addEventListener("submit",async e => {
    e.preventDefault();
    const status=$("[data-message]",form);
    setBusy(form,true,"Estimating…");
    message(status,"Running the locked predictor…");
    try {
      const payload=collect(form);
      const result=await api("/api/predict",json(payload));
      latestProperty=payload;
      valuationResult(result);
      message(status,"Estimate ready.");
      const resultPanel = $("#valuation-result");
      const top = resultPanel.getBoundingClientRect().top;
      if (top < 0 || top > window.innerHeight - 220) resultPanel.scrollIntoView({block:"start"});
    } catch(err) { valuationEmpty(); message(status,err.message,true); }
    finally {setBusy(form,false);}
  });
  scenario.addEventListener("submit",async e => {
    e.preventDefault();
    const status=$("[data-message]",scenario);
    const field=scenario.elements.sweep_field.value;
    const lo=Number(scenario.elements.sweep_min.value), hi=Number(scenario.elements.sweep_max.value);
    if (lo >= hi) { message(status,"End must be greater than Start.",true); return; }
    const values=field === "unitsres" ?
      Array.from({length:hi-lo+1},(_,i) => lo+i) :
      Array.from({length:5},(_,i) => Math.round((lo+(hi-lo)*i/4)*10000)/10000);
    setBusy(scenario,true,"Running…");
    message(status,"Recomputing property scenarios…");
    try {
      const data=await api("/api/whatif",json({property:collect(scenario),field,values,
        compare_modes:scenario.elements.compare_modes.checked}));
      scenarioResults(data);
      message(status,"Scenarios ready.");
    } catch(err) {message(status,err.message,true);}
    finally {setBusy(scenario,false);}
  });
  setRange();
  setPage();
}
init().catch(err => {
  const banner=$("#app-error");
  banner.hidden=false;
  banner.textContent="CasaCast could not load verified application data. " + err.message + " Refresh after checking the local service.";
});
