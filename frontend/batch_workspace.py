"""Streamlit CSV batch prediction workspace using the existing API."""

import hashlib
import logging
from typing import Any

import httpx
import streamlit as st

from api.schemas.batch import BatchPredictionResponse
from api.services.csv_service import CSVValidationError, REQUIRED_CSV_COLUMNS
from frontend.batch_client import BatchClientError, batch_results_frame, submit_batch, summarize_batch

logger = logging.getLogger(__name__)


def render_batch_results(
    result: BatchPredictionResponse, settings: dict[str, Any],
) -> None:
    """Display verified prediction records and record-level metrics."""
    summary = summarize_batch(result)
    currency = settings["visualization"]["currency_symbol"]
    st.success(f"Successfully processed {result.total_records:,} records from {result.filename}.")
    a, b, c = st.columns(3)
    a.metric("Processed records", f"{summary['total_records']:,}")
    b.metric("Unique customers", f"{summary['unique_customers']:,}")
    c.metric("Predicted churn records", f"{summary['predicted_churn_records']:,}")
    a, b, c = st.columns(3)
    a.metric("Predicted non-churn records", f"{summary['predicted_non_churn_records']:,}")
    b.metric("Predicted churn rate", f"{summary['churn_rate']:.2%}")
    c.metric("Total predicted CLV", f"{currency}{summary['total_predicted_clv']:,.2f}")
    st.caption("Metrics describe prediction records, not deduplicated customer value. "
               "Repeated customer IDs may contribute more than once.")
    st.dataframe(batch_results_frame(result), hide_index=True, width="stretch")
    render_report_downloads(result)


def render_report_downloads(result: BatchPredictionResponse) -> None:
    """Offer CSV immediately and prepare the PDF only when requested."""
    from frontend.report_service import build_batch_csv, build_batch_pdf

    st.download_button("Download prediction CSV", build_batch_csv(result),
                       file_name="batch_predictions.csv", mime="text/csv",
                       key="batch_csv_download", on_click="ignore")
    # Bind prepared report to the exact validated response, not the filename.
    fingerprint = hashlib.sha256(result.model_dump_json().encode("utf-8")).hexdigest()
    cached = st.session_state.get("batch_pdf_report")
    if st.button("Prepare PDF report", key="batch_prepare_pdf"):
        try:
            with st.spinner("Preparing PDF report..."):
                cached = (fingerprint, build_batch_pdf(result))
                st.session_state["batch_pdf_report"] = cached
        except Exception:
            logger.exception("PDF report generation failed")
            st.error("Unable to generate the PDF report. CSV remains available.")
    if cached is not None and cached[0] == fingerprint:
        st.download_button("Download prediction PDF", cached[1],
                           file_name="batch_predictions.pdf", mime="application/pdf",
                           key="batch_pdf_download", on_click="ignore")


def render_batch_workspace(
    api_config: dict[str, Any], settings: dict[str, Any],
) -> None:
    """Require explicit submission and preserve results across reruns."""
    st.header("Batch customer prediction")
    limits = api_config["batch"]
    st.caption(f"UTF-8 CSV | Maximum {limits['max_rows']:,} records | "
               f"Maximum {limits['max_upload_bytes'] / 1048576:g} MiB")
    st.info("Successful submissions save predictions to PostgreSQL. "
            "Use an isolated test backend for trial uploads.")
    with st.expander("Required CSV columns"):
        st.code(",".join(REQUIRED_CSV_COLUMNS), language="text")
    uploaded = st.file_uploader("Customer feature CSV", type=["csv"], key="batch_csv")
    if uploaded is None:
        return
    content = uploaded.getvalue()
    if not content or len(content) > limits["max_upload_bytes"]:
        st.warning("CSV is empty or exceeds the configured upload size limit.")
        return
    digest = hashlib.sha256(content).hexdigest()
    # Session-only submission guard, not server-side idempotency.
    ledger = st.session_state.setdefault("batch_submission_ledger", {})
    previous = st.session_state.get("batch_latest_result")
    if ledger.get(digest) == "success":
        if previous is not None and previous[0] == digest:
            render_batch_results(previous[1], settings)
        else:
            st.info("This file content has already been submitted in this session.")
        return
    if ledger.get(digest) == "uncertain":
        st.warning("A previous submission may already have saved predictions. "
                   "Check the backend before attempting another submission.")
        return
    st.caption(f"Selected file: {uploaded.name} ({len(content):,} bytes)")
    confirmed = st.checkbox("I confirm that this batch will save predictions to PostgreSQL.",
                            key=f"batch_confirm_{digest}")
    if not st.button("Submit batch prediction", key="batch_submit", disabled=not confirmed):
        return
    if not confirmed:
        return
    base_url = f"http://{api_config['host']}:{api_config['port']}"
    timeout = settings.get("batch", {}).get("request_timeout_seconds", 60.0)
    # Mark the request uncertain before network activity; never retry automatically.
    ledger[digest] = "uncertain"
    try:
        with st.spinner("Validating and submitting batch predictions..."):
            with httpx.Client(base_url=base_url, timeout=timeout, trust_env=False) as client:
                result = submit_batch(uploaded.name, content, api_config, client=client)
    except CSVValidationError as exc:
        ledger.pop(digest, None)
        st.error(f"Invalid CSV: {exc}")
        return
    except BatchClientError as exc:
        if not exc.outcome_uncertain:
            ledger.pop(digest, None)
        st.error(str(exc))
        return
    except Exception:
        logger.exception("Unexpected batch submission failure")
        st.error("Batch outcome could not be verified. Check the backend before resubmitting.")
        return
    ledger[digest] = "success"
    st.session_state["batch_latest_result"] = (digest, result)
    render_batch_results(result, settings)
