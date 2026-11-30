# CasaCast NYC inference contract

This contract covers retrospective, academic valuation of NYC single-, two- and three-family parcels. Prices are nominal US dollars, parcel and building areas are in square feet, and locations use WGS84 degrees. The serving window starts after the final development sale date and ends December 31, 2024. Requests dated after 2023 receive an explicit temporal-support warning. The service does not provide live market estimates, cross-city valuations, or independent appraisals.

## Inputs and outputs

The serving entry point is `src.phase11_serving.predict_price(bundle, Request(...))` with `src.phase11_serving.ServingBundle`. It verifies the original predictor and interval parameters and binds them to the versioned support disclosure. The typed request carries New York calendar valuation date, borough, property type, input mode and a dictionary of property attributes. Lot and building areas are required in both modes. A resolved BBL or its consistent Phase 04 parcel hash is optional. Comparable lookup requires this key so that the same parcel can be excluded. A caller may supply an observed recorded sale amount or an asking price separately, with its kind declared. The point predictor never receives it.

| Mode | Data expected | Handling |
|---|---|---|
| Limited | Lot and building area, with available unit count, year built, floors and verified coordinates | No invented structural or neighborhood facts. Train-fitted preprocessing handles missing values. Date and ratios are recomputed. |
| Full | Canonical historical data assembled by a trusted provider with certified publication availability | Apply the locked schema, feature selection and dated provider rules. Unavailable fields stay missing and receive the locked preprocessing. |

A full request declares the latest availability date of all supplied source facts. The caller certifies the upstream archive or lineage against that date. A date assertion alone does not establish provenance. Automated address lookup and live parcel refresh belong to later serving integration. The limited form should use a resolved parcel or validated location where available. Neither mode infers missing coordinates from a guess. [Feature source and availability rules](../reports/phase02b/feature_availability_contract.csv) · [Canonical cleaning schema](../reports/phase03/canonical_schema.csv)

The response returns schema version, model lock and data digests, predictor name, date, units and mode, positive point estimate, calibrated prediction interval and nominal level, missing features, warnings, optional log-scale model disagreement, optional discrepancy, and comparable status and references. Where an interval is unavailable, its value is null. The explanation field labels results as historical associations. Development explanation evidence is measured on earlier models and does not substitute for per-request attribution from the locked predictor. [Phase 10 explanation evidence](../reports/phase10/analysis_f_interpretability.md)

## Guardrails

Invalid units, impossible core inputs, unknown property types and unsupported dates are rejected. The model recomputes areas per unit and floor, and date-derived month. The bounded what-if function recomputes dependencies, including residential floor share where the original area components are available. Changes represent modeled associations. Numeric inverse transforms use the development support bounds recorded in the lock.

Warnings cover missing or thin location support, rare borough and property-type combinations, unusual or inconsistent geometry, missing fields, unknown categorical values, range extrapolation, numerical limits and unusual disagreement where an ensemble supplies it. Warnings are heuristic review cues. Near-identical model predictions cannot establish confidence. Borough support is measured within New York, with particularly thin support in some Manhattan strata.

Both modes display that the nominal level describes marginal calibration. They display a luxury coverage warning when the modeled upper bound or separately supplied amount exceeds $2 million, an extreme low-price warning when the estimate or supplied amount is at or below $25,000, and a borough coverage warning in Manhattan and Brooklyn. A supplied amount can change the warning or review flag only after the estimate and interval have been computed. An affected discrepancy is escalated to review. The same disclosure applies to what-if results. [Support policy](../configs/phase11_support.json) · [Forward-check audit](../reports/phase11/forward_check_audit.json)

Potential above- or below-estimate review flags require crossing the interval and a signed gap larger than 10% of the estimate. Gap percent divides observed minus estimated dollars by the estimate. The standardized gap uses the appropriate log1p half width. Warnings or an unbounded interval trigger review instead of a directional flag. A listing comparison stays labeled as an asking-price comparison. Thin, unusual or nominal transfers and luxury properties merit particular review.

Comparable sales must be full-parcel recorded sales with documented public availability strictly before the valuation date. The frozen search filters borough, property type, proximity, relative size, age and same-parcel exclusion. A result exposes dates, amounts, distances and size without address or document ID. It returns an explicit absence when the key or sufficient references are unavailable. [Comparable study](../reports/comparables_study.md)

## Reproduce and load

Run these commands from the project root with the verified Phase 03 and Phase 04 development inputs. A serving bundle verifies its source and model artifacts before loading and binds its interval parameters to the predictor hash. Joblib model files must come from the verified project checkpoint. The ignored reference and score files stay local. The historical reference is recovered through the public ACRIS source under the earlier development-only filters.

```powershell
.venv/Scripts/python.exe -m src.cli lock-models
.venv/Scripts/python.exe -m src.cli fit-final-development
.venv/Scripts/python.exe -m src.cli calibrate
.venv/Scripts/python.exe -m src.cli inference-smoke
```

The calibrated interval is a marginal statistical procedure under appropriate exchangeability. Temporal market and recording shifts can change coverage. The 2023 forward check and segment results establish the observed bounds of evidence. [Frozen predictor](../reports/selection_lock.json) · [Calibration evidence](../reports/calibration_report.md)
