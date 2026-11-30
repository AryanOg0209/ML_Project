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
const pages = {valuation:"Estimate", market:"Past sales", research:"Model results",
  "what-if":"What-if", batch:"Many homes", methods:"About"};
const names = {locked_ensemble:"CasaCast (detailed)", limited_gbm:"CasaCast (basic)", stack_top5:"Combined: 5 models",
  stack_boost4:"Combined: 4 models", ridge:"Ridge regression", pca_ridge:"Ridge with PCA", tree:"Decision tree",
  forest:"Random forest", gbm:"Gradient boosting", xgboost:"XGBoost", lightgbm:"LightGBM", catboost:"CatBoost",
  adaboost:"AdaBoost", core_ols:"Simple linear model", full_ridge:"Baseline ridge regression",
  global_mean:"Overall average price", global_median:"Overall middle price", local_median:"Local middle price",
  comparables:"Similar past sales"};
const metrics = {
  rmsle:["Relative error (RMSLE)","Compares errors relative to price, so cheap and expensive homes can be compared. Lower is better."],
  mae:["Average error (MAE)","The average difference from the sale price, in dollars. Lower is better."],
  rmse:["Big-miss error (RMSE)","Like average error, but big misses count more. Lower is better."],
  mdape_pct:["Typical error (MdAPE)","Half of the estimates had a smaller percentage error than this. Lower is better."],
  mape_pct:["Average % error (MAPE)","The average percentage error. Very low sale prices can make it much larger. Lower is better."],
  r2:["Fit (R²)","How well estimates explain differences in sale prices. 1 is perfect; higher is better."],
  bias:["Bias","Below zero means estimates were too low on average. Above zero means too high."]
};
const detailGroups = {size_and_units:"Size and units", acs_tract_context:"Neighborhood (Census)",
  location_coords:"Location", structure_and_age:"Building and age", zoning:"Zoning", sale_time:"Sale month",
  engineered_ratios:"Area ratios"};
const simpleGroups = {bottom_1pct:"Lowest-priced 1%", bottom_10pct:"Lowest-priced 10%",
  top_10pct:"Highest-priced 10%", top_1pct:"Highest-priced 1%"};
const reasons = {
  missing_location:"The location is missing, so the estimate may be less reliable.",
  thin_spatial_support:"The model learned from few or no sales in this area.",
  rare_borough_type:"The model learned from few homes of this type in this borough.",
  impossible_geometry:"The lot or building measurements do not seem to match.",
  geometry_sensitive:"The lot width, depth and area do not match. The detailed model ignores the width and depth.",
  range_extrapolation:"At least one detail is outside the range the model learned from.",
  unseen_category:"The model has not seen one of the selected options before.",
  high_missingness:"Many details are missing.",
  high_disagreement:"The models disagree more than usual.",
  numerical_boundary:"This estimate is at the limit of what the model can predict.",
  unsupported_contract:"Some details are outside what the model supports.",
  unit_count_and_property_type_disagree:"The number of housing units does not match the home type.",
  outside_observed_calibration_year:"The price range was set using sales from an earlier year, so check this result carefully."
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
const modeName = mode => mode === "full" ? "Detailed" : "Basic";
const target = () => Math.round(meta.coverage_nominal * 100) + "%";
const sizeLimit = () => Math.round(meta.batch_max_bytes / 1024) + " KB";
const dateText = day => new Intl.DateTimeFormat("en-US", {dateStyle:"long", timeZone:"UTC"}).format(new Date(day + "T00:00:00Z"));
const groupName = key => ({all:"All homes", above_2m:"Homes above " + usd(meta.support.luxury_price),
  at_or_below_25k:"Homes at or below " + usd(meta.support.low_price)})[key] ||
  simpleGroups[key] || meta.boroughs[key] || meta.property_types[key] || title(key);
const tested = (mode, segment) => meta.coverage.find(r => r.mode === mode && r.segment === segment);
function warningText(code, mode) {
  const where = {limited_luxury_interval_coverage:["above_2m"], unsupported_extreme_low_price:["at_or_below_25k"],
    limited_borough_interval_coverage:meta.support.low_support_boroughs}[code];
  if (!where) return reasons[code] || title(code);
  return "Price ranges are less reliable for this group. In the " + meta.evaluation_year + " test, they included the sale price for " +
    where.map(key => { const r = tested(mode, key); return count(r.covered) + " of " + count(r.rows) + " (" + groupName(key) + ")"; }).join("; ") + ".";
}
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
  const bounds = ' min="' + (field.min ?? 0) + '"' + (field.max == null ? "" : ' max="' + field.max + '"');
  const step = field.whole ? "1" : "any";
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
    '<label>Home type<select name="property_type" required><option value="">Select home type</option>' + types + '</select></label>' +
    '<label>Estimate date<input name="valuation_date" type="date" min="' + meta.start + '" max="' + meta.end + '" required></label>' +
    '<label>Details to use<select name="mode">' +
    ["limited","full"].filter(m => meta.modes.includes(m)).map(m => '<option value="' + m + '">' + modeName(m) + '</option>').join("") + '</select></label></div>' +
    '<p class="hint" data-date-note></p></fieldset>' +
    '<fieldset class="form-section"><legend>Building and lot</legend><div class="fields">' + primary + '</div></fieldset>' +
    '<details class="form-section"><summary>Exact location (optional)</summary><div class="fields">' + position +
    '<label class="span-2">NYC property number (BBL)<input name="bbl" inputmode="numeric" pattern="[1-5][0-9]{9}" maxlength="10" placeholder="10 digits"><span class="input-note">Enter latitude, longitude and BBL to look for similar past sales nearby.</span></label></div></details>' +
    '<fieldset class="form-section" data-full hidden><legend>More home details</legend><p class="hint">Enter the date when all these details were publicly available. It cannot be after the estimate date. Leave unknown details blank.</p>' +
    '<div class="fields"><label class="span-2">Details available by<input type="date" name="source_available_on"></label>' + extra + '</div></fieldset>' +
    (scenario ? "" : '<details class="form-section"><summary>Compare with a sale or asking price (optional)</summary><div class="fields">' +
      '<label>Price (USD)<input name="observed_price_usd" type="number" min="1" step="any" placeholder="Enter amount"></label>' +
      '<label>Price type<select name="observed_price_kind"><option value="sale">Sale price</option><option value="listing">Asking price</option></select></label></div>' +
      '<p class="hint">This price never changes the estimate.</p></details>');
  const valuationDate = form.elements.valuation_date;
  const dateNote = $("[data-date-note]", form);
  const refreshDate = () => {
    const value = valuationDate.value;
    dateNote.textContent = "Choose a date from " + dateText(meta.start) + " to " + dateText(meta.end) + ".";
    form.elements.source_available_on.max = value || meta.end;
    const year = Number(value?.slice(0,4));
    form.elements.yearbuilt.max = year || Number(meta.end.slice(0,4));
  };
  const mode = form.elements.mode;
  const refreshMode = () => {
    const full = mode.value === "full";
    $("[data-full]", form).hidden = !full;
    const compare = $("[data-compare]", form);
    if (compare) compare.hidden = !full;
    form.elements.source_available_on.required = full;
    $$("[data-full] input, [data-full] select", form).forEach(el => { el.disabled = !full; });
  };
  valuationDate.addEventListener("change", refreshDate);
  mode.addEventListener("change", refreshMode);
  form.addEventListener("invalid", event => {
    const instruction = {source_available_on:"Enter the date when these details were available.",
      valuation_date:"Choose a date from " + dateText(meta.start) + " to " + dateText(meta.end) + "."}[event.target.name];
    if (instruction) message($("[data-message]",form),instruction,true);
  }, true);
  refreshMode();
  refreshDate();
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
  $("#valuation-result").innerHTML = '<h2>Your estimate will appear here</h2>' +
    '<p class="muted">Enter the home details, then select Estimate property value.</p>';
}
valuationEmpty();

function coverageMarkup() {
  const rows = ["above_2m","at_or_below_25k",...meta.support.low_support_boroughs].map(key => ({cells:[groupName(key),
    ...["full","limited"].map(mode => { const r = tested(mode,key); return pct(r.coverage) + " (" + r.covered + " of " + count(r.rows) + ")"; })]}));
  return '<p>The goal was for <strong>' + target() + '</strong> of real sale prices to fall inside the price range. Results on ' +
    count(tested("full","all").rows) + ' homes sold in ' + meta.evaluation_year + ':</p><div class="coverage-grid">' +
    ["full","limited"].map(mode => '<div><strong>' + pct(tested(mode,"all").coverage) + '</strong><span>' +
      modeName(mode) + '</span></div>').join("") + '</div><details><summary>Where it is less reliable</summary>' +
    table(["Group",modeName("full"),modeName("limited")],rows,"Groups with less reliable price ranges") + '</details>';
}

function valuationResult(result) {
  const price = result.interval_usd ? result.interval_usd.map(usd).join(" – ") : "Unavailable";
  const notable = (result.warnings || []).map(code => warningText(code,result.input_mode));
  const missing = result.missing_features.map(k => meta.fields.find(f => f.id === k)?.label).filter(Boolean);
  const comp = result.comparable_sales || [];
  const gap = result.discrepancy;
  let discrepancy = "";
  if (gap) {
    const label = {
      review_required:"Check this price carefully", potentially_above_estimate:"This price is above the estimated range",
      potentially_below_estimate:"This price is below the estimated range", within_estimated_range:"This price is inside the estimated range",
      outside_interval_below_practical_threshold:"This price is just outside the estimated range"
    }[gap.status] || title(gap.status);
    const direction = gap.gap_usd < 0 ? "below" : "above";
    discrepancy = '<div class="notice"><strong>' + safe(label) + '</strong><p>The ' +
      (gap.price_kind === "sale" ? "sale price" : "asking price") + ' is ' + usd(Math.abs(gap.gap_usd)) + ' (' +
      Math.abs(gap.gap_percent_of_estimate).toFixed(1) + '%) ' + direction +
      ' the estimate. This does not prove the home is overpriced or underpriced.</p></div>';
  }
  const info = meta.comparables;
  const noComparables = 'No similar sales to show. To search, enter latitude, longitude and BBL. At least ' + info.minimum +
    ' matches from the ' + count(info.max_age_days) + ' days before the estimate date are needed. Data covers ' +
    info.boroughs.map(key => meta.boroughs[key]).join(", ") + '. The newest sale is from ' + dateText(info.last_sale) + '.';
  $("#valuation-result").innerHTML = '<h2>Estimated price</h2><div class="valuation-main">' +
    usd(result.estimate_usd) + '</div><dl class="facts">' + fact("Price range (" + target() + " target)",price) +
    fact("Estimate date",dateText(result.valuation_date)) + fact("Details used",modeName(result.input_mode)) +
    '</dl><p class="interval-caption">The real sale price can fall outside this range.</p>' +
    (notable.length ? '<div class="notice"><strong>Before you use this estimate</strong><ul>' +
      notable.map(n => "<li>" + safe(n) + "</li>").join("") + '</ul></div>' : "") + discrepancy +
    (missing.length ? '<details class="result-details"><summary>Missing details (' + missing.length + ')</summary><p class="small-text">' +
      safe(missing.join(", ")) + '</p></details>' : "") +
    '<details class="result-details"><summary>Similar past sales (' + comp.length + ')</summary>' +
    (comp.length ? table(["Sale date","Sale price","Distance","Record published"],
      comp.map(c => ({cells:[c.sale_date, usd(c.sale_price_usd), c.distance_km.toFixed(2) + " km", c.observable_date]})),
      "Similar past sales") : '<p class="muted small-text">' + safe(noComparables) + '</p>') + '</details>';
}

async function loadMarket() {
  const seq = ++marketSequence;
  const form = $("#market-form"), query = new URLSearchParams();
  for (const [k,v] of new FormData(form)) if (v) query.set(k,v);
  message($("#market-status"),"Loading sales…");
  setBusy(form,true,"Applying…");
  try {
    const data = await api("/api/market?" + query);
    if (seq !== marketSequence) return;
    const source = safe(data.source);
    $("#market-content").innerHTML = '<div class="market-summary"><div><strong>' +
      (data.summary.rows >= data.minimum_group ? count(data.summary.rows) : "Not enough sales") +
      '</strong><span>Sales found</span></div><div><strong>' + usd(data.summary.median_usd) +
      '</strong><span>Middle (median) sale price</span></div></div><div class="chart-grid">' +
      panel("Prices over time","Middle (median) price for each three-month period, not adjusted for inflation","market-trend") +
      panel("Prices by borough","Middle (median) price. The borough filter does not change this map.","market-map",true) +
      '</div>' + (data.trend.length ? '<details class="result-details"><summary>See the numbers</summary>' +
        table(["Quarter","Sales","Middle price"],data.trend.map(r => ({cells:[r.period,count(r.rows),usd(r.median_usd)]})),
          "Quarterly sales data") + '</details>' : '') + '<section class="panel result-panel research-card"><h2>Sales by borough</h2>' +
      (data.regions.length ? table(["Borough","Sales","Middle price"],data.regions.map(r => ({
        cells:[meta.boroughs[r.borough_name],count(r.rows),usd(r.median_usd)], emphasize:r.borough_name === query.get("borough")
      })),"Market borough statistics") : '<p class="muted">No borough has enough sales for these filters.</p>') +
      '<p class="hint">' + source + ' Prices are shown only for groups with at least ' + data.minimum_group + ' sales.</p></section>';
    const trend = data.trend;
    if (trend.length) drawLines($("#market-trend"), trend.map(x => x.period),
      [{label:"Middle price",values:trend.map(x => x.median_usd)}], "usd");
    $("#market-trend-caption").textContent = trend.length ? (trend[0].period + " to " + trend.at(-1).period) :
      "No quarter has enough sales for this selection.";
    const mapURL = "/boroughs.geojson";
    const boundaries = await api(mapURL);
    if (seq !== marketSequence) return;
    drawMap($("#market-map"), boundaries, data.regions);
    $("#market-map-caption").innerHTML = 'Darker green means higher prices. Grey means there are not enough sales. ' +
      '<a href="https://data.cityofnewyork.us/d/gthc-hcne">Map data: NYC Planning</a>.';
    message($("#market-status"),trend.length ? "" : "There are not enough sales to show prices over time.");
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
  message($("#research-status"),"Loading results…");
  try {
    const payload = await api("/api/benchmark?" + query);
    if (seq !== researchSequence) return;
    if (payload.segments) {
      const initial = segment.value;
      segment.innerHTML = '<option value="">All homes</option>' +
        payload.segments.map(r => '<option value="' + safe(r.segment) + '">' + safe(groupName(r.segment)) + '</option>').join("");
      segment.value = initial;
    }
    const stats = [...payload.rows];
    const key = metric.value;
    stats.sort((a,b) => (a[key]-b[key]) * (key === "r2" ? -1 : 1));
    const properties = Object.keys(metrics).filter(k => stats.some(r => r[k] != null));
    const text = (k, v) => v == null ? "Unavailable" :
      ["mae","rmse","bias"].includes(k) ? usd(v) : k.endsWith("_pct") ? v.toFixed(2)+"%" : v.toFixed(4);
    $("#research-content").innerHTML = '<section class="panel result-panel"><h2>' + safe(payload.period) +
      '</h2><p class="muted small-text">The highlighted row is the detailed model used in this app.</p>' +
      table(["Model","Homes",...properties.map(k => metrics[k][0].match(/\((.*)\)/)?.[1] || metrics[k][0])],stats.map(r => ({
        cells:[name(r.model), count(r.rows), ...properties.map(k => text(k,r[k]))],emphasize:r.model === "locked_ensemble"
      })),"Model results") + '<details class="result-details"><summary>What do these numbers mean?</summary><ul>' +
      properties.map(k => '<li><strong>' + safe(metrics[k][0]) + ':</strong> ' + safe(metrics[k][1]) + '</li>').join("") +
      '</ul></details></section><div class="research-card">' +
      panel(metrics[key][0],metrics[key][1] + " The chart shows the best results for this measure.","research-chart") + '</div>';
    drawBars($("#research-chart"), stats.slice(0,7).map(r => [name(r.model),r[key]]),
      ["mae","rmse"].includes(key) ? "usd" : key.endsWith("_pct") ? "percent" : "number");
    message($("#research-status"),"");
  } catch (err) { if (seq === researchSequence) message($("#research-status"),err.message,true); }
}

async function loadInsights() {
  const root = $("#insights-content");
  try {
    const payload = await api("/api/insights");
    root.innerHTML = '<section class="panel result-panel research-card"><h2>Results for ' + meta.evaluation_year + '</h2>' +
      '<div class="chart-grid figure-images">' + payload.figures.map(f => '<figure><img width="650" height="430" loading="lazy" src="' +
        safe(f.url) + '" alt="' + safe(f.alt) + '"><figcaption>' + safe(f.alt) + '</figcaption></figure>').join("") + '</div></section>' +
      '<div class="chart-grid research-card">' + panel("Speed and accuracy","Each dot is a model tested on sales from " + meta.validation_year + ".","efficiency-plot") +
      panel("Which details matter most?","A longer bar means the model relied more on that group of details.","importance-plot") + '</div>';
    drawScatter($("#efficiency-plot"), payload.efficiency.map(r => [r.warm_single_p50_ms, r.rmsle, r.pareto_rmsle_vs_latency]));
    $("#efficiency-plot-caption").textContent = "Left is faster; lower is more accurate. No other model beats a green dot on both. These are earlier versions of the models.";
    drawBars($("#importance-plot"),payload.importance.map(r => [detailGroups[r.feature_or_group] || title(r.feature_or_group),r.mean_delta_rmsle]),"number");
    $("#importance-plot-caption").textContent = "This shows how much the error (RMSLE) grew when each group was shuffled. It uses an earlier model and does not explain individual estimates.";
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
  $("#sweep-hint").textContent = label + ": choose from " + count(lo) + " to " + count(hi) + ".";
}

function scenarioResults(payload) {
  const palette = ["#285541","#9a6b46"];
  const labels = payload.inputs.map(x => count(x));
  const notable = [...new Set(payload.series.flatMap(series => series.values.flatMap(value =>
    value.warnings.map(code => warningText(code,series.mode)))))];
  $("#scenario-result").innerHTML = '<h2>' + safe(meta.sweeps[payload.field][0]) +
    '</h2><div class="chart-key">' + payload.series.map((r,i) => '<span><i class="swatch" style="background:' +
      palette[i] + '"></i>' + modeName(r.mode) + '</span>').join("") +
    '</div><canvas id="scenario-chart" role="img" aria-label="What-if estimates"></canvas>' +
    table(["Value tested","Estimated price","Price range (" + target() + " target)","Warnings"],payload.series.flatMap(r =>
      r.values.map((v,i) => ({cells:[labels[i]+" · "+modeName(r.mode),usd(v.estimate_usd),
        v.interval_usd?.map(usd).join(" – ") || "Unavailable",String(v.warnings.length)]}))),"Scenario values") +
    '<p class="hint">Related details, such as area per floor, are updated too.</p>' +
    (notable.length ? '<details class="result-details"><summary>What the warnings mean</summary><ul>' +
      notable.map(text => '<li>' + safe(text) + '</li>').join('') + '</ul></details>' : '');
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
    message(status,"Choose a CSV file no larger than " + sizeLimit() + ".",true); return;
  }
  setBusy(form,true,"Processing…");
  message(status,"Estimating prices…");
  try {
    const data=await api("/api/batch",{method:"POST",body:new FormData(form)});
    if (batchURL) URL.revokeObjectURL(batchURL);
    batchURL=URL.createObjectURL(new Blob([data.csv],{type:"text/csv;charset=utf-8"}));
    $("#batch-result").innerHTML = '<h2>' + data.successful + ' of ' +
      data.rows.length + ' homes estimated</h2><p class="hint">This table shows up to 15 rows. Download the file to see every row.</p>' +
      '<p><a class="button primary small" href="' + safe(batchURL) + '" download="casacast-valuations.csv">Download results</a></p>' +
      table(["Home ID","Status","Estimated price","Price range"], data.rows.slice(0,15).map(r => ({
        cells:[r.input_id || "Row "+r.row,r.error || "Done",r.estimate_usd == null ? "—" : usd(r.estimate_usd),
          r.lower_usd == null ? "—" : usd(r.lower_usd)+" – "+usd(r.upper_usd)]
      })),"Batch row results");
    message(status,"Finished.");
  } catch(err) {message(status,err.message,true);}
  finally {setBusy(form,false);}
});

async function init() {
  meta = await api("/api/meta");
  $$("[data-boroughs]").forEach(el => el.insertAdjacentHTML("beforeend",opts(meta.boroughs)));
  $$("[data-types]").forEach(el => el.insertAdjacentHTML("beforeend",opts(meta.property_types)));
  $("[data-years]").insertAdjacentHTML("beforeend",meta.market_years.map(y => '<option>' + y + '</option>').join(""));
  [$("#market-form").elements.published_by.min, $("#market-form").elements.published_by.max] = meta.market_cutoffs;
  $("[data-date-range]").textContent = dateText(meta.start) + " – " + dateText(meta.end);
  $('#research-controls [name="view"]').innerHTML = opts({final:"Final test: " + meta.evaluation_year,
    development:"Earlier check: " + meta.validation_year});
  $('#research-controls [name="metric"]').innerHTML = opts(Object.fromEntries(
    Object.entries(metrics).filter(([key]) => key !== "bias").map(([key,[label]]) => [key,label])));
  $("#about-scope").textContent = "It covers " + Object.values(meta.property_types).map(x => x.toLowerCase()).join(", ") +
    " homes in NYC, for dates from " + dateText(meta.start) + " to " + dateText(meta.end) + ".";
  const form = $("#valuation-form"), scenario = $("#scenario-form");
  formMarkup(form);
  formMarkup(scenario,true);
  $("#preset").disabled = false;
  $("#copy-property").disabled = false;
  $("button[type=submit]",form).disabled = false;
  $("button[type=submit]",scenario).disabled = false;
  $("#coverage-summary").innerHTML=coverageMarkup();
  $("#methods-coverage").innerHTML='<div class="coverage-summary">'+coverageMarkup()+'</div>';
  $("#field-definitions").innerHTML=table(["Field","Meaning","Unit"],meta.fields.map(f => ({
    cells:[f.label,f.description,f.unit]
  })),"Field definitions");
  $("#batch-limit").textContent="Up to " + meta.batch_max_rows + " homes and " + sizeLimit() + " per file. Give each home its own ID.";
  $("#sweep-field").innerHTML=opts(Object.fromEntries(Object.entries(meta.sweeps).map(([k,v]) => [k,v[0]])));
  $("#sweep-field").addEventListener("change",setRange);
  $("#preset").addEventListener("click",() => {
    fill(form,meta.preset);
    message($("[data-message]",form),"This made-up example uses typical (median) details from " + count(meta.preset_rows) + " " +
      meta.property_types[meta.preset.property_type].toLowerCase() + " home sales in " + meta.boroughs[meta.preset.borough] +
      ". It is not a real home and has no exact location.");
  });
  $("#copy-property").addEventListener("click",() => {
    const vals=collect(form);
    const base=vals.borough && vals.property_type ? vals : meta.preset;
    fill(scenario,base);
    setRange();
    message($("[data-message]",scenario),base === meta.preset ? "Example loaded." : "Your home details are loaded.");
  });
  form.addEventListener("submit",async e => {
    e.preventDefault();
    const status=$("[data-message]",form);
    setBusy(form,true,"Estimating…");
    message(status,"Estimating the price…");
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
    if (lo >= hi) { message(status,"To must be greater than From.",true); return; }
    const values=field === "unitsres" ?
      Array.from({length:hi-lo+1},(_,i) => lo+i) :
      Array.from({length:5},(_,i) => Math.round((lo+(hi-lo)*i/4)*10000)/10000);
    setBusy(scenario,true,"Comparing…");
    message(status,"Comparing estimates…");
    try {
      const data=await api("/api/whatif",json({property:collect(scenario),field,values,
        compare_modes:scenario.elements.compare_modes.checked}));
      scenarioResults(data);
      message(status,"Results ready.");
    } catch(err) {message(status,err.message,true);}
    finally {setBusy(scenario,false);}
  });
  setRange();
  setPage();
}
init().catch(err => {
  const banner=$("#app-error");
  banner.hidden=false;
  banner.textContent="CasaCast could not load its data. " + err.message + " Check that the app is running, then refresh this page.";
});
