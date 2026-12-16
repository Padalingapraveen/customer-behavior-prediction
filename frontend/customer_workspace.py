"""Individual customer search and explanation workspace."""

import logging
from dataclasses import asdict
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from api.database import DatabaseManager
from frontend.customer_service import parse_customer_id, search_customer
from frontend.data_service import DashboardDataError
from src.utils.config import load_config

logger = logging.getLogger(__name__)


@st.cache_data(ttl=load_config()["dashboard"]["cache"]["ttl_seconds"], show_spinner=False)
def get_explanation_dataset() -> pd.DataFrame:
    """Load historical features only when an explanation is requested."""
    from frontend.customer_explanation_service import load_explanation_dataset

    return load_explanation_dataset()


def render_contributions(
    frame: pd.DataFrame, value: str, title: str, axis: str, key: str,
    settings: dict[str, Any],
) -> None:
    """Render signed contributions with method-specific units."""
    display = frame.iloc[::-1]
    labels = display["feature_name"].str.replace("numeric__", "", regex=False)
    values = display[value].tolist()
    figure = go.Figure(go.Bar(
        x=values, y=labels.tolist(), orientation="h",
        marker_color=["#DC2626" if v > 0 else "#16A34A" if v < 0 else "#64748B"
                      for v in values],
    ))
    figure.update_layout(
        title=title, xaxis_title=axis, height=450,
        template=settings["visualization"]["template"],
        yaxis={"categoryorder": "array", "categoryarray": labels.tolist()},
    )
    st.plotly_chart(figure, width="stretch", key=key)


def render_explanations(payload: dict[str, Any], settings: dict[str, Any]) -> None:
    """Display validated SHAP and LIME results without mixing their scales."""
    shap_table = payload["shap_table"]
    lime = payload["lime"]
    comparison = payload["comparison"]
    st.subheader("SHAP feature contributions")
    render_contributions(
        shap_table.head(10), "shap_value", "Top 10 SHAP contributions",
        "Log-odds contribution", "individual_shap_chart", settings,
    )
    st.caption("Positive values increase the model's churn score; negative values decrease it. "
               "These are not causal effects or probability-point changes.")
    with st.expander("All SHAP contributions"):
        st.dataframe(shap_table, hide_index=True, width="stretch")
    st.subheader("LIME local explanation")
    a, b, c = st.columns(3)
    a.metric("LIME surrogate output", f"{lime['local_prediction']:.2%}")
    b.metric("Local fidelity (R²)", f"{lime['fidelity_r2']:.4f}")
    c.metric("Absolute approximation error", f"{lime['approximation_error'] * 100:.2f} pp")
    if not lime["classification_agreement"]:
        st.warning("LIME disagrees with the classifier. The stored model decision remains authoritative.")
    if not 0 <= lime["local_prediction"] <= 1:
        st.warning("The surrogate output is outside [0, 1] and is not a valid probability.")
    st.caption("LIME is an approximate local surrogate. Low fidelity indicates weak local fit, "
               "even when the predicted class agrees. Weights are not SHAP log-odds.")
    lime_table = pd.DataFrame(lime["contributions"])
    render_contributions(
        lime_table, "weight", "LIME feature weights", "Local surrogate weight",
        "individual_lime_chart", settings,
    )
    st.dataframe(lime_table, hide_index=True, width="stretch")
    st.subheader("SHAP–LIME comparison")
    a, b = st.columns(2)
    a.metric("Top feature overlap", f"{comparison['overlap_count']}/{comparison['top_k']}")
    direction = comparison["direction_agreement_percentage"]
    b.metric("Direction agreement", "N/A" if direction is None else f"{direction:.2f}%")
    st.dataframe(pd.DataFrame(comparison["features"]), hide_index=True, width="stretch")
    st.caption("Country SHAP contributions are combined for comparison. "
               "The two methods use different contribution scales.")


def render_customer_workspace(
    database: DatabaseManager, customers: pd.DataFrame, settings: dict[str, Any],
) -> None:
    """Search the complete snapshot and generate explanations on demand."""
    st.header("Individual customer explainability")
    with st.form("individual_customer_search"):
        raw = st.text_input("Customer ID", key="individual_customer_id")
        submitted = st.form_submit_button("Search customer")
    if submitted:
        st.session_state.pop("individual_explanation", None)
        st.session_state.pop("individual_selected_id", None)
        try:
            st.session_state["individual_selected_id"] = parse_customer_id(raw)
        except ValueError as exc:
            st.warning(str(exc))
            return
    selected = st.session_state.get("individual_selected_id")
    if selected is None:
        st.info("Enter a customer ID to retrieve the historical prediction.")
        return
    try:
        customer = search_customer(database, customers, selected)
    except DashboardDataError:
        st.session_state.pop("individual_explanation", None)
        logger.exception("Individual customer search failed")
        st.error("Unable to retrieve the customer profile.")
        return
    if customer.status != "scored" or customer.profile is None:
        st.session_state.pop("individual_explanation", None)
        if customer.status == "not_found":
            st.warning(f"Customer {selected} was not found.")
        else:
            st.info(f"Customer {selected} ({customer.country}) has no prediction in this snapshot.")
        return
    profile = customer.profile
    st.subheader(f"Customer #{selected}")
    st.write(f"{customer.country} | {profile['segment_name']} | {profile['value_tier']}")
    a, b, c = st.columns(3)
    a.metric("Predicted churn probability", f"{profile['churn_probability']:.2%}")
    symbol = settings["visualization"]["currency_symbol"]
    b.metric("Predicted CLV", f"{symbol}{profile['predicted_clv']:,.2f}")
    c.metric("Model classification", "Churn" if profile["churn_class"] else "Non-churn")
    st.caption(f"Snapshot: {profile['prediction_date']} | Horizon: "
               f"{profile['prediction_horizon_days']} days | Threshold: "
               f"{profile['churn_threshold']:.2%}")
    # Keep results session-local and invalidate them when the stored profile changes.
    payload = st.session_state.get("individual_explanation")
    if payload is not None and payload["profile"] != profile:
        st.session_state.pop("individual_explanation", None)
        payload = None
    if st.button("Generate SHAP and LIME explanations", key="individual_generate"):
        st.session_state.pop("individual_explanation", None)
        payload = None
        try:
            from frontend.customer_explanation_service import explain_customer_shap
            from frontend.customer_lime_service import explain_customer_lime

            with st.spinner("Preparing individual explanations..."):
                dataset = get_explanation_dataset()
                _, table = explain_customer_shap(customer, dataset)
                lime, comparison = explain_customer_lime(customer, dataset)
                payload = {"profile": profile.copy(), "shap_table": table,
                           "lime": asdict(lime), "comparison": asdict(comparison)}
                st.session_state["individual_explanation"] = payload
        except Exception:
            logger.exception("Individual explanation generation failed")
            st.error("Unable to generate verified explanations for this customer.")
            return
    if payload is not None:
        render_explanations(payload, settings)
