// Build the editable slides from slide_data.json. See deliverables/source/README.md.
const fs = require("fs"), path = require("path");
const pptxgen = require("pptxgenjs");
const D = JSON.parse(fs.readFileSync(path.join(__dirname, "slide_data.json"), "utf8"));
const v = D.v, out = path.join(__dirname, "..", "presentation", "CasaCast_Presentation.pptx");
const THEME = { name: "CasaCast Academic", headFontFace: "Times New Roman", bodyFontFace: "Arial",
  colors: { dk1: "000000", lt1: "FFFFFF", dk2: "333333", lt2: "EFEFEF", accent1: "222222", accent2: "777777",
    accent3: "B5B5B5", accent4: "555555", accent5: "999999", accent6: "D9D9D9", hlink: "222222", folHlink: "555555" } };
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Predicting Real Estate Prices — CasaCast";
pres.author = "Hemant Jagnani; Surya Karthik; Aryan Malik; Aangir Doshi";
const C = pres.SchemeColor;
const ph = (name, type, x, y, w, h, o) => ({ placeholder: { options: { name, type, x, y, w, h, margin: 0, ...o }, text: "" } });
pres.defineSlideMaster({ title: "TITLE", background: { color: C.background1 }, objects: [
  ph("title", "title", 0.9, 1.5, 11.5, 1.6, { fontSize: 42, bold: true, color: C.text1, align: "left", valign: "bottom" }),
  ph("body", "body", 0.9, 3.5, 11.5, 2.8, { fontSize: 22, color: C.text2, align: "left", valign: "top", bullet: false })] });
pres.defineSlideMaster({ title: "CONTENT", background: { color: C.background1 },
  slideNumber: { x: 12.3, y: 7.0, w: 0.5, h: 0.25, fontSize: 10, color: C.text2, align: "right" },
  objects: [ph("title", "title", 0.7, 0.4, 11.9, 0.85, { fontSize: 36, bold: true, color: C.text1, align: "left", valign: "middle" })] });
const sections = ["Introduction", "Data and method", "Models", "Analysis", "Results", "Conclusion"];
let section;
function slide(title, name) {
  if (name && name !== section) { section = name; pres.addSection({ title: name }); }
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}
const text = (s, t, x, y, w, h, o = {}) => s.addText(t, { x, y, w, h, isTextBox: true, margin: 0, fontSize: 16, color: C.text1, valign: "top", ...o });
const list = (s, items, x, y, w, h, o = {}) => text(s, items.map((t, i) => ({ text: t, options: {
  bullet: true, breakLine: i < items.length - 1 } })), x, y, w, h, { fontSize: 18, paraSpaceAfter: 10, ...o });
function card(s, big, small, x, y, w, h = 1.7) {
  s.addShape(pres.ShapeType.rect, { x, y, w, h, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: "Card " + small });
  text(s, big, x + 0.2, y + 0.18, w - 0.4, 0.7, { fontSize: 30, bold: true, fontFace: undefined });
  text(s, small, x + 0.2, y + 0.95, w - 0.4, h - 1.05, { fontSize: 14, color: C.text2 });
}
const axis = (extra = {}) => ({ catAxisLabelColor: C.text1, valAxisLabelColor: C.text1, catAxisLabelFontSize: 12,
  valAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
  legendFontFace: "+mn-lt", legendFontSize: 12, legendColor: C.text1, dataLabelColor: C.text1, dataLabelFontSize: 12,
  valGridLine: { color: "D9D9D9", size: 0.5 }, catGridLine: { style: "none" }, showTitle: false, ...extra });
const cell = (t, o = {}) => ({ text: String(t), options: { color: C.text1, fontSize: 14, margin: 0.06,
  border: [{ type: "none" }, { type: "none" }, { type: "solid", pt: 0.5, color: C.accent3 }, { type: "none" }], ...o } });
const grid = (s, rows, x, y, w, colW, o = {}) => s.addTable(rows.map((r, i) => r.map((t, j) =>
  cell(t, { bold: i === 0, align: j && !o.left ? "right" : "left" }))), { x, y, w, colW, rowH: o.rowH || 0.42 });
const parse = t => t.split("\n").filter((_, i) => i !== 1).map(r => r.split("|").slice(1, -1).map(x => x.trim().replace(/^-(?=[$\d])/, "−")));

section = sections[0]; pres.addSection({ title: section });
let s = pres.addSlide({ masterName: "TITLE", sectionTitle: section });
s.addText("Predicting Real Estate Prices — CasaCast", { placeholder: "title" });
s.addText([["Submitted by:", true], ["Hemant Jagnani — BT2024226"], ["Surya Karthik — BT2024230"], ["Aryan Malik — BT2024006"],
  ["Aangir Doshi — BT2024078"]].map(([t, b], i) => ({ text: t, options: { bold: !!b, breakLine: i < 4 } })), { placeholder: "body" });

s = slide("Estimate past home prices and flag unusual ones");
[["Predict", "Estimate the recorded sale price of a one- to three-family home in New York City."],
 ["Show uncertainty", "Give an 80% nominal price range and warn when an estimate may be unreliable."],
 ["Compare", "Compare a sale or asking price with the estimate without changing the estimate."]].forEach(([h, t], i) => {
  const x = 0.7 + i * 4.1;
  s.addShape(pres.ShapeType.rect, { x, y: 1.75, w: 3.7, h: 3.1, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: h });
  text(s, h, x + 0.25, 2.0, 3.2, 0.5, { fontSize: 22, bold: true });
  text(s, t, x + 0.25, 2.7, 3.2, 1.9, { fontSize: 18 });
});
text(s, "Dates covered by the application: January 2023 to December 2024. It does not estimate current prices or replace an appraisal.", 0.7, 5.35, 11.9, 0.8, { fontSize: 18 });

s = slide(`${v.clean} cleaned sales and ${v.features} features`, sections[1]);
[[v.raw, "raw sales records, 2019–2024"], [v.scope, "one- to three-family homes"], [v.clean, "cleaned sales"],
 [v.active, "active sales after separating repeat parcels"]].forEach(([b, t], i) => card(s, b, t, 0.7 + i * 3.05, 1.6, 2.75));
grid(s, [["Source", "What it provides"], ["NYC Department of Finance", "Sales and recorded prices"],
  ["NYC PLUTO archives", `${v.n_pluto} building, lot, zoning and location features`], ["Census ACS", `${v.n_acs} neighbourhood features`],
  ["Engineered and calendar", `${v.n_engineered} area ratios and sale month`], ["ACRIS", "Publication dates for comparable sales"]],
  0.7, 3.7, 7.5, [2.9, 4.6], { left: true });
text(s, `Sales below $10,000 were excluded in every year. The final cleaning stage kept ${v.keep2019} of 2019 records and ${v.keep2024} of 2024 records, so selection bias is possible.`, 8.7, 3.8, 3.9, 2.4, { fontSize: 16 });

s = slide("Test on later sales, not randomly mixed years");
[["2019–2021", "Train and tune", v.active_train], ["2022", "Validate", v.active_validation], ["2023", "Set price ranges", v.active_calibration],
 ["2024", "Final test", v.active_final]].forEach(([y, t, n], i) => {
  const x = 0.7 + i * 3.05;
  s.addShape(pres.ShapeType.homePlate, { x, y: 1.6, w: 2.85, h: 1.75, fill: { color: i === 3 ? C.accent1 : C.background2 },
    line: { color: i === 3 ? C.accent1 : C.background2 }, objectName: "Period " + y });
  const color = i === 3 ? C.background1 : C.text1;
  text(s, y, x + 0.2, 1.75, 2.1, 0.4, { fontSize: 20, bold: true, color });
  text(s, [{ text: t, options: { breakLine: true } }, { text: n + " active sales" }], x + 0.2, 2.25, 2.1, 0.9, { fontSize: 14, color });
});
list(s, ["Use only property records published by the valuation date",
  "Keep each parcel in only one active period",
  "Use comparable prices only after they were published",
  "Fit preprocessing and PCA on training data only",
  "Exclude price per area, assessed values and mortgage rates without a verified release history"], 0.7, 3.9, 11.9, 2.7);

s = slide("Box-Cox prices gave the lowest error");
grid(s, [["RMSLE (lower is better)", "Dollars", "Log", "Box-Cox"],
  ["CatBoost", v.tgt_catboost_raw, v.tgt_catboost_log1p, v.tgt_catboost_boxcox],
  ["Ridge", v.tgt_ridge_raw, v.tgt_ridge_log1p, v.tgt_ridge_boxcox]], 0.7, 1.7, 6.6, [2.7, 1.3, 1.3, 1.3], { rowH: 0.55 });
card(s, `${v.skew_raw} → ${v.skew_bc}`, "price skewness before and after Box-Cox", 7.9, 1.7, 4.7, 1.65);
list(s, [`Median and mean imputation scored almost the same (CatBoost: ${v.imp_catboost_median} and ${v.imp_catboost_mean})`,
  "Median imputation was chosen because prices and property sizes are skewed",
  `One-hot encoding beat frequency encoding for Ridge (${v.imp_ridge_median} and ${v.freq_ridge})`,
  `One lot-width error made Ridge predict ${v.bad_pred} for a ${v.bad_actual} home, so inconsistent lot widths and depths are treated as missing in the final model`],
  0.7, 4.0, 11.9, 2.6);

s = slide("Gradient Boosting was the best single model", sections[2]);
s.addChart(pres.charts.BAR, [{ name: "2022 RMSLE", labels: [...D.bench.labels].reverse(), values: [...D.bench.values].reverse() }],
  axis({ x: 0.6, y: 1.35, w: 8.0, h: 5.5, barDir: "bar", chartColors: ["555555"], valAxisMinVal: 0, valAxisMaxVal: 0.8, valAxisLabelFormatCode: "0.0", showLegend: false, objectName: "2022 RMSLE chart",
    altText: "2022 RMSLE for nine models and two local baselines" }));
text(s, "2022 RMSLE: lower is better", 9.0, 1.7, 3.6, 0.4, { fontSize: 14, color: C.text2 });
list(s, [`${v.search} tuning fits: nine models, 15 settings and five time windows`, "Five tree ensembles beat comparable sales",
  "Ridge, PCA + Ridge, Decision Tree and AdaBoost did not"], 9.0, 2.35, 3.6, 3.8);

s = slide("PCA increased the error");
s.addChart(pres.charts.BAR, [{ name: "No PCA", labels: D.pca.labels, values: D.pca.off },
  { name: "PCA, 99% variance", labels: D.pca.labels, values: D.pca.on }],
  axis({ x: 0.6, y: 1.4, w: 7.4, h: 5.2, barDir: "col", chartColors: [C.accent1, C.accent3], valAxisMinVal: 0, valAxisMaxVal: 0.8, valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "b", objectName: "PCA chart",
    altText: "RMSLE with and without PCA for three models" }));
text(s, "RMSLE on later time windows: lower is better", 8.4, 1.7, 4.2, 0.5, { fontSize: 14, color: C.text2 });
list(s, [`${v.pc99} components kept 99% of the variance`, "High-variance components are not always useful for predicting price",
  "Mixing features makes simple tree splits less effective", "PCA was tested but not used in the final model"], 8.4, 2.4, 4.2, 4.0);

s = slide("The final ensemble combines four models");
grid(s, [["Development step", "Nested RMSLE"], ["Gradient Boosting alone", parse(D.tables.ensemble).find(r => r[0] === "Gradient Boosting alone")[1]],
  ["Five models, all features", v.nest_top5], ["Remove Census features", v.nest_acs5], ["Remove LightGBM", v.nest_acs4],
  ["Handle inconsistent lot sizes (final)", v.nest_final]], 0.7, 1.7, 6.6, [4.8, 1.8], { rowH: 0.5 });
[["Gradient Boosting", v.w_gbm], ["Random Forest", v.w_forest], ["XGBoost", v.w_xgboost], ["CatBoost", v.w_catboost]].forEach(([n, w], i) =>
  card(s, w, n + " weight", 7.9 + (i % 2) * 2.45, 1.7 + Math.floor(i / 2) * 1.75, 2.25, 1.5));
list(s, [`Final model: ${v.lock_features} features, trained on ${v.lock_rows} sales from 2019–2022`,
  "The last three differences are very small. Earlier findings, including 2022 results, guided the choices, so this does not prove the model is the best possible"], 0.7, 5.35, 11.9, 1.4);

s = slide("Location and Census data overlap", sections[3]);
s.addChart(pres.charts.BAR, Object.entries(D.ablation.series).map(([name, values]) => ({ name, labels: D.ablation.labels, values })),
  axis({ x: 0.6, y: 1.4, w: 7.7, h: 5.3, barDir: "col", chartColors: [C.accent3, C.accent2, C.accent1], valAxisMinVal: 0, valAxisMaxVal: 0.08, valAxisLabelFormatCode: "0.00",
    showLegend: true, legendPos: "b", objectName: "Feature ablation chart", altText: "RMSLE change after removing each feature group" }));
text(s, "RMSLE change after removal: above zero means worse", 8.7, 1.7, 3.9, 0.6, { fontSize: 14, color: C.text2 });
list(s, ["Coordinates and Census data contain similar location information", "Ridge relied heavily on Census features",
  `Removing Census data changed the five-model stack's RMSLE by ${v.ab_acs_stack.replace("-", "−")}`,
  "These are prediction results, not proof of cause and effect"], 8.7, 2.5, 3.9, 4.0);

s = slide("The stack handled missing data best");
s.addChart(pres.charts.LINE, Object.entries(D.missing.series).map(([name, values]) => ({ name, labels: D.missing.labels, values })),
  axis({ x: 0.6, y: 1.4, w: 6.5, h: 4.4, chartColors: [C.accent1, C.accent2, C.accent3], lineSize: 2.25, lineDataSymbolSize: 8,
    valAxisMinVal: 0.4, valAxisMaxVal: 0.56, valAxisLabelFormatCode: "0.00", showLegend: true, legendPos: "b", objectName: "Missing data chart",
    altText: "2022 RMSLE with increasing missing data" }));
text(s, "2022 RMSLE as missing data increases. The axis starts at 0.40.", 0.7, 5.95, 6.4, 0.35, { fontSize: 12, color: C.text2 });
const eff = parse(D.tables.efficiency), pickRows = ["Five-model stack", "Four-booster stack", "Gradient Boosting", "LightGBM"];
grid(s, [["Model", "Train (s)", "Predict (ms)", "MB"], ...pickRows.map(n => eff.find(r => r[0] === n).slice(0, 4))], 7.5, 1.6, 5.1, [2.1, 1.0, 1.2, 0.8]);
list(s, [`With 20% numeric noise, Ridge RMSLE reached ${v.rb_ridge_noise}`, `Holding out a whole borough gave a mean LightGBM RMSLE of ${v.geo_leave_borough_out}, compared with ${v.geo_spatial_block_groupkfold} for held-out blocks`],
  7.5, 4.2, 5.1, 1.9, { fontSize: 16 });
text(s, "These results use development models, including the earlier five-model stack, not the final model.", 0.7, 6.5, 11.5, 0.35, { fontSize: 14 });

s = slide("The final model had the lowest 2024 MAE", sections[4]);
[[v.f_rmsle, "RMSLE"], [v.f_mae, "average error (MAE)"], [v.f_mdape, "typical error (MdAPE)"], [v.f_r2, "R²"]].forEach(([b, t], i) =>
  card(s, b, t, 0.7 + i * 3.05, 1.5, 2.75, 1.45));
s.addChart(pres.charts.BAR, [{ name: "MAE", labels: [...D.final.labels].reverse(), values: [...D.final.values].reverse() }],
  axis({ x: 0.6, y: 3.2, w: 7.4, h: 3.6, barDir: "bar", chartColors: ["555555"], valAxisLabelFormatCode: '"$"0"k"', valAxisMinVal: 0, valAxisMaxVal: 400, valAxisMajorUnit: 100, showLegend: false, objectName: "Final MAE chart",
    altText: "2024 mean absolute error by model" }));
list(s, [`${v.n_final} sales; the model was fixed before evaluation`, `Lowest observed RMSLE and MAE among ${v.f_count} methods`,
  "No clear RMSLE advantage over the limited-input model: the 95% interval includes zero"], 8.4, 3.4, 4.2, 3.2);

s = slide("Price ranges are weak for some groups");
s.addChart(pres.charts.BAR, [{ name: "Coverage", labels: [...D.coverage.labels].reverse(), values: [...D.coverage.values].reverse() }],
  axis({ x: 0.6, y: 1.4, w: 7.8, h: 5.2, barDir: "bar", chartColors: ["555555"], valAxisLabelFormatCode: '0"%"', valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 20, showLegend: false,
    objectName: "Coverage chart", altText: "2024 full-input interval coverage by group; target is 80 percent" }));
text(s, "2024 full-input coverage; the target is 80%", 8.8, 1.7, 3.8, 0.5, { fontSize: 14, color: C.text2 });
list(s, [`Above $2 million: ${v.cov_lux} of ${v.n_lux} sales`, `At or below $25,000: ${v.cov_low} of ${v.n_low} sales`,
  "The target applies on average if future sales are similar; it does not apply to every group or home",
  "The ranges were not changed after the final test"], 8.8, 2.5, 3.8, 4.0);

s = slide("A working app uses the final models");
s.addImage({ path: path.join(__dirname, "figures", "app.png"), x: 0.7, y: 1.5, w: 6.36, h: 5.3, altText: "CasaCast estimate page", objectName: "App screenshot" });
list(s, ["Estimates, price ranges and warnings", "Basic and detailed input", "Similar past sales, published before the valuation date",
  "Past-sales charts and a borough map", "Model comparison and what-if results", "Up to 100 homes in one CSV file",
  "Comparable sales end in December 2021 and exclude Staten Island"], 7.6, 1.6, 5.0, 5.0);

s = slide("Useful overall, but not for every home", sections[5]);
[["What worked", ["Property records matched by publication date", "Testing on later sales", "Combining accurate models with different errors"]],
 ["Main limits", ["One city and one final test year", "No verified interior condition or appraisals", "Excludes sales below $10,000; some groups are small"]],
 ["Next steps", ["Better condition and transaction data", "Price ranges that adapt to market changes", "A new test period for any updated model"]]].forEach(([h, t], i) => {
  const x = 0.7 + i * 4.1;
  s.addShape(pres.ShapeType.rect, { x, y: 1.6, w: 3.7, h: 3.7, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: h });
  text(s, h, x + 0.25, 1.85, 3.2, 0.5, { fontSize: 22, bold: true });
  list(s, t, x + 0.25, 2.55, 3.2, 2.6, { fontSize: 16 });
});
text(s, "CasaCast did better than the simple baselines on the 2024 test. Its estimates and price ranges are less reliable for luxury homes, very low prices and groups with few sales.", 0.7, 5.75, 11.9, 0.9, { fontSize: 18 });

pres.writeFile({ fileName: out }).then(async () => {
  if (process.env.PPTX_SKILL) await require(path.join(process.env.PPTX_SKILL, "scripts/apply_theme.js")).applyTheme(out, THEME);
  console.log("written", out);
});
