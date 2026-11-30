"""Secondary analyst view for the same locked CasaCast NYC serving adapter."""
from csv import Error as CSVError
from datetime import date
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from webapp.nyc_service import ArtifactUnavailable, SweepInput, ValuationInput, csv_results, get_product, report_table, template


def evaluate(payload, product=None):
    return (product or get_product()).predict(ValuationInput.model_validate(payload))


def price(value):
    return f"${value:,.0f}" if value is not None else "Unavailable"


def valuation_tab(product, metadata):
    mode = st.radio("Input mode", ["limited", "full"], horizontal=True,
                    format_func=lambda x: x.title() + " inputs")
    with st.form("property"):
        left, right = st.columns(2)
        borough = left.selectbox("Borough", list(metadata["boroughs"]), index=3,
                                 format_func=metadata["boroughs"].__getitem__)
        kind = right.selectbox("Property type", list(metadata["property_types"]),
                               format_func=metadata["property_types"].__getitem__)
        day = left.date_input("Historical valuation date", value=None,
                              min_value=date.fromisoformat(metadata["start"]), max_value=date.fromisoformat(metadata["end"]))
        source = (right.date_input("Source facts available on", value=None,
                                   max_value=date.fromisoformat(metadata["end"])) if mode == "full" else None)
        entered = {}
        main = ["bldgarea", "lotarea", "yearbuilt", "unitsres", "numfloors"]
        options = {f["id"]: f for f in metadata["fields"]}
        with st.expander("Geography and optional observed price"):
            location = st.columns(2)
            for i, key in enumerate(("latitude", "longitude")):
                entered[key] = location[i].number_input(options[key]["label"], value=None, format="%.5f")
            bbl = st.text_input("Borough, block and lot (BBL)", max_chars=10)
            observed = st.number_input("Observed amount (USD)", min_value=1., value=None)
            price_kind = st.selectbox("Amount type", ["sale", "listing"])
        for i, key in enumerate(main):
            field = options[key]
            column = left if i % 2 == 0 else right
            entered[key] = column.number_input(field["label"] + (f" ({field['unit']})" if key in {"bldgarea", "lotarea"} else ""),
                                               value=None, min_value=0.)
        if mode == "full":
            with st.expander("Historical source fields", expanded=True):
                for field in metadata["fields"]:
                    if field["limited"]:
                        continue
                    label, key = field["label"], field["id"]
                    if field["categories"]:
                        entered[key] = st.selectbox(label, field["categories"], index=None, key=key)
                    else:
                        entered[key] = st.number_input(label, value=None, min_value=0., key=key)
        submit = st.form_submit_button("Estimate value", type="primary")
    if submit:
        try:
            payload = {"valuation_date": day, "borough": borough, "property_type": kind, "mode": mode,
                       "fields": {k: v for k, v in entered.items() if v is not None},
                       "source_available_on": source, "bbl": bbl or None,
                       "observed_price_usd": observed, "observed_price_kind": price_kind}
            with st.spinner("Running the locked predictor"):
                result = evaluate(payload, product)
            st.session_state["casacast_result"] = result
            st.session_state["casacast_property"] = payload
        except ValueError as exc:
            st.session_state.pop("casacast_result", None)
            st.error(str(exc))
    result = st.session_state.get("casacast_result")
    if result:
        st.metric("Estimated value (USD)", price(result["estimate_usd"]))
        st.write("Historical date", result["valuation_date"])
        if result["interval_usd"]:
            st.write("80% nominal prediction interval", " – ".join(map(price, result["interval_usd"])))
        if result["date_context"] == "final_evaluation_year":
            st.warning("2024 is a supported historical evaluation year. The interval was calibrated on 2023 sales.")
        if result["warnings"]:
            st.warning("Review " + ", ".join(v.replace("_", " ") for v in result["warnings"]))
        if result["discrepancy"]:
            st.write("Price discrepancy", result["discrepancy"]["status"].replace("_", " "))
        if result["comparable_sales"]:
            with st.expander("Dated comparable sales"):
                st.dataframe(result["comparable_sales"], width="stretch", hide_index=True)
        else:
            st.caption("No dated comparables are available for this request.")
        with st.expander("Model and input details"):
            st.write(result["version"], result["input_mode"], result["run_id"])
            st.write(result["explanation"])
            st.write("Missing fields", result["missing_features"])


def main():
    st.set_page_config(page_title="CasaCast NYC Analyst", layout="wide")
    st.title("CasaCast · NYC analyst")
    st.caption("Historical home valuations in 2023 and 2024. Academic use.")
    try:
        product = get_product()
        metadata = product.metadata()
    except (OSError, ValueError, ArtifactUnavailable):
        st.error("Verified valuation artifacts are unavailable in this checkout.")
        return
    valuation, market, research, scenarios, batch = st.tabs(
        ["Valuation", "Market", "Research", "What-if", "Batch"])
    with valuation:
        overall = {row["mode"]: row["coverage"] for row in metadata["coverage"] if row["group"] == "overall"}
        luxury = next(row for row in metadata["coverage"] if row["mode"] == "full" and row["segment"] == "above_2m")
        low = next(row for row in metadata["coverage"] if row["mode"] == "full" and row["segment"] == "at_or_below_25k")
        st.caption(f"2024 observed coverage was {overall['full']:.2%} full and {overall['limited']:.2%} limited "
                   f"at 80% nominal. Full-input coverage was {luxury['coverage']:.2%} above $2 million and "
                   f"{low['covered']} of {low['rows']} for sales at or below $25,000.")
        valuation_tab(product, metadata)
    with market:
        left, right = st.columns(2)
        year = left.selectbox("Recorded sale year", [None, 2019, 2020, 2021, 2022],
                              format_func=lambda choice: str(choice) if choice else "All years")
        cutoff = right.date_input("Published before (optional)", value=None, min_value=date(2019, 1, 1),
                                  max_value=date(2024, 12, 31))
        trend = product.market(year=year, published_by=cutoff)
        st.caption(trend["source"])
        if trend["trend"]:
            st.line_chart(pd.DataFrame(trend["trend"]).set_index("period")["median_usd"])
            st.dataframe(trend["regions"], width="stretch", hide_index=True)
        else:
            st.info("No period has enough records for that filter.")
    with research:
        st.subheader("2024 independent evaluation")
        selected = st.selectbox("Rank by", ["rmsle", "mae", "rmse", "mdape_pct", "r2"])
        st.dataframe(report_table("benchmark").sort_values(selected, ascending=selected != "r2"),
                     width="stretch", hide_index=True)
        with st.expander("Interval and subgroup results"):
            st.dataframe(report_table("coverage"), width="stretch", hide_index=True)
    with scenarios:
        st.write("Changes show modelled associations. Start with a completed valuation.")
        props = st.session_state.get("casacast_property")
        if props and st.button("Compare building area at 90%, 100% and 110%"):
            try:
                base = props["fields"]["bldgarea"]
                payload = SweepInput(property=props, field="bldgarea", values=[base * x for x in (.9, 1., 1.1)])
                view = product.sweep(payload)["series"][0]["values"]
                st.dataframe([{"building_area_sqft": area, "estimate_usd": row["estimate_usd"]}
                              for area, row in zip(payload.values, view, strict=True)], hide_index=True)
            except ValueError as exc:
                st.error(str(exc))
    with batch:
        st.download_button("Download CSV template", template(product), file_name="casacast-template.csv")
        with st.form("batch"):
            uploaded = st.file_uploader("Property CSV", type=["csv"])
            go = st.form_submit_button("Process CSV")
        if go and uploaded:
            try:
                data = product.batch(uploaded.getvalue())
                st.dataframe(data, hide_index=True, width="stretch")
                st.download_button("Download results", csv_results(data), file_name="casacast-valuations.csv")
            except (ValueError, CSVError) as exc:
                st.error(str(exc))


if __name__ == "__main__":
    main()
