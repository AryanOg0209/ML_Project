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
    mode = st.radio("Details to use", ["limited", "full"], horizontal=True,
                    format_func={"limited": "Basic", "full": "Detailed"}.__getitem__)
    with st.form("property"):
        left, right = st.columns(2)
        borough = left.selectbox("Borough", list(metadata["boroughs"]), index=3,
                                 format_func=metadata["boroughs"].__getitem__)
        kind = right.selectbox("Property type", list(metadata["property_types"]),
                               format_func=metadata["property_types"].__getitem__)
        day = left.date_input("Estimate date", value=None,
                              min_value=date.fromisoformat(metadata["start"]), max_value=date.fromisoformat(metadata["end"]))
        source = (right.date_input("Details available by", value=None,
                                   max_value=date.fromisoformat(metadata["end"])) if mode == "full" else None)
        entered = {}
        main = ["bldgarea", "lotarea", "yearbuilt", "unitsres", "numfloors"]
        options = {f["id"]: f for f in metadata["fields"]}
        with st.expander("Exact location and price to compare (optional)"):
            location = st.columns(2)
            for i, key in enumerate(("latitude", "longitude")):
                entered[key] = location[i].number_input(options[key]["label"], value=None, format="%.5f")
            bbl = st.text_input("NYC property number (BBL)", max_chars=10)
            observed = st.number_input("Price to compare (USD)", min_value=1., value=None)
            price_kind = st.selectbox("Price type", ["sale", "listing"])
        for i, key in enumerate(main):
            field = options[key]
            column = left if i % 2 == 0 else right
            entered[key] = column.number_input(field["label"] + (f" ({field['unit']})" if key in {"bldgarea", "lotarea"} else ""),
                                               value=None, min_value=0.)
        if mode == "full":
            with st.expander("More home details", expanded=True):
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
            with st.spinner("Estimating the price"):
                result = evaluate(payload, product)
            st.session_state["casacast_result"] = result
            st.session_state["casacast_property"] = payload
        except ValueError as exc:
            st.session_state.pop("casacast_result", None)
            st.error(str(exc))
    result = st.session_state.get("casacast_result")
    if result:
        st.metric("Estimated price (USD)", price(result["estimate_usd"]))
        st.write("Estimate date", result["valuation_date"])
        if result["interval_usd"]:
            st.write(f"Price range ({result['nominal_level']:.0%} target)", " – ".join(map(price, result["interval_usd"])))
        if result["date_context"] == "final_evaluation_year":
            st.warning("The price range was set using sales from an earlier year, so check this result carefully.")
        if result["warnings"]:
            st.warning("Please check: " + ", ".join(v.replace("_", " ") for v in result["warnings"]))
        if result["discrepancy"]:
            st.write("Price check", result["discrepancy"]["status"].replace("_", " "))
        if result["comparable_sales"]:
            with st.expander("Similar past sales"):
                st.dataframe(result["comparable_sales"], width="stretch", hide_index=True)
        else:
            st.caption("No similar past sales to show.")
        if result["missing_features"]:
            with st.expander("Missing details"):
                labels = {field["id"]: field["label"] for field in metadata["fields"]}
                st.write(", ".join(labels[key] for key in result["missing_features"] if key in labels))


def main():
    st.set_page_config(page_title="CasaCast NYC Analyst", layout="wide")
    st.title("CasaCast")
    st.caption("Estimate NYC home sale prices on past dates. This is an academic project, not a professional appraisal.")
    try:
        product = get_product()
        metadata = product.metadata()
    except (OSError, ValueError, ArtifactUnavailable):
        st.error("Required app files are missing or have changed.")
        return
    valuation, market, research, scenarios, batch = st.tabs(
        ["Valuation", "Market", "Research", "What-if", "Batch"])
    with valuation:
        overall = {row["mode"]: row["coverage"] for row in metadata["coverage"] if row["group"] == "overall"}
        luxury = next(row for row in metadata["coverage"] if row["mode"] == "full" and row["segment"] == "above_2m")
        low = next(row for row in metadata["coverage"] if row["mode"] == "full" and row["segment"] == "at_or_below_25k")
        support = metadata["support"]
        st.caption(f"Price range test on {metadata['evaluation_year']} sales (target {metadata['coverage_nominal']:.0%}): "
                   f"the range included the sale price for {overall['full']:.2%} of homes (Detailed) and "
                   f"{overall['limited']:.2%} (Basic). Detailed results were weaker above "
                   f"{price(support['luxury_price']).replace('$', chr(92) + '$')} ({luxury['coverage']:.2%}) and at or below "
                   f"{price(support['low_price']).replace('$', chr(92) + '$')} ({low['covered']} of {low['rows']}).")
        valuation_tab(product, metadata)
    with market:
        left, right = st.columns(2)
        year = left.selectbox("Sale year", [None, *metadata["market_years"]],
                              format_func=lambda choice: str(choice) if choice else "All years")
        cutoff = right.date_input("Deed published before (optional)", value=None,
                                  min_value=date.fromisoformat(metadata["market_cutoffs"][0]),
                                  max_value=date.fromisoformat(metadata["market_cutoffs"][1]))
        trend = product.market(year=year, published_by=cutoff)
        st.caption(trend["source"])
        if trend["trend"]:
            st.line_chart(pd.DataFrame(trend["trend"]).set_index("period")["median_usd"])
            st.dataframe(trend["regions"], width="stretch", hide_index=True)
        else:
            st.info("There are not enough sales for these filters.")
    with research:
        st.subheader(f"Model results for {metadata['evaluation_year']}")
        selected = st.selectbox("Rank by", ["rmsle", "mae", "rmse", "mdape_pct", "r2"])
        st.dataframe(report_table("benchmark").sort_values(selected, ascending=selected != "r2"),
                     width="stretch", hide_index=True)
        with st.expander("Price range results by group"):
            st.dataframe(report_table("coverage"), width="stretch", hide_index=True)
    with scenarios:
        st.write("See how building area changes the estimate. Estimate a home's price first.")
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
