"""Verify batch workspace submission and session-state behavior without writes."""

from contextlib import nullcontext
import json
from unittest.mock import Mock

import pytest

from api.schemas.batch import BatchPredictionResponse
from api.services.csv_service import CSVValidationError
from frontend import batch_workspace
from frontend.batch_client import BatchClientError


@pytest.fixture
def workspace(monkeypatch):
    """Replace Streamlit and network interfaces with controlled test doubles."""
    ui = Mock()
    ui.session_state = {}
    ui.expander.return_value = nullcontext()
    ui.spinner.return_value = nullcontext()
    ui.columns.side_effect = lambda count: [ui] * count
    ui.file_uploader.return_value = None
    ui.checkbox.return_value = False
    ui.button.return_value = False
    upload = Mock()
    upload.name = "customers.csv"
    upload.getvalue.return_value = b"synthetic CSV bytes"
    prediction = {
        "prediction_id": 1, "customer_id": 14096,
        "prediction_date": "2011-09-01", "prediction_horizon_days": 90,
        "churn_probability": 0.6, "churn_threshold": 0.5, "churn_class": 1,
        "predicted_clv": 100.0, "churn_model_name": "lightgbm",
        "churn_experiment_id": "test-churn", "clv_model_name": "clv_regression",
        "clv_experiment_id": "test-clv",
    }
    result = BatchPredictionResponse.model_validate_json(json.dumps({
        "filename": "customers.csv", "total_records": 2,
        "successful_predictions": 2, "predictions": [prediction, dict(
            prediction, prediction_id=2, churn_probability=0.2,
            churn_class=0, predicted_clv=-20.0,
        )],
    }))
    submit = Mock(return_value=result)
    client = Mock()
    factory = Mock(return_value=nullcontext(client))
    monkeypatch.setattr(batch_workspace, "st", ui)
    monkeypatch.setattr(batch_workspace, "submit_batch", submit)
    monkeypatch.setattr(batch_workspace.httpx, "Client", factory)
    config = {"host": "127.0.0.1", "port": 8000,
              "batch": {"max_rows": 10000, "max_upload_bytes": 4096}}
    settings = {"visualization": {"currency_symbol": "\u00a3"}}

    def render():
        batch_workspace.render_batch_workspace(config, settings)

    def select():
        ui.file_uploader.return_value = upload

    def confirm():
        select()
        ui.checkbox.return_value = True
        ui.button.return_value = True

    return ui, upload, submit, factory, client, render, select, confirm


def test_initial(workspace):
    ui, _, submit, factory, _, render, _, _ = workspace
    render()
    ui.file_uploader.assert_called_once()
    submit.assert_not_called()
    factory.assert_not_called()


@pytest.mark.parametrize("content", [b"", b"x" * 4097])
def test_file_limits(workspace, content):
    ui, upload, submit, factory, _, render, select, _ = workspace
    select()
    upload.getvalue.return_value = content
    render()
    ui.warning.assert_called_once()
    submit.assert_not_called()
    factory.assert_not_called()


@pytest.mark.parametrize("clicked", [False, True])
def test_confirmation_required(workspace, clicked):
    ui, _, submit, factory, _, render, select, _ = workspace
    select()
    ui.button.return_value = clicked
    render()
    assert ui.button.call_args.kwargs["disabled"] is True
    submit.assert_not_called()
    factory.assert_not_called()


def test_confirmed_without_click(workspace):
    ui, _, submit, _, _, render, _, confirm = workspace
    confirm()
    ui.button.return_value = False
    render()
    assert ui.button.call_args.kwargs["disabled"] is False
    submit.assert_not_called()


def test_success(workspace):
    ui, upload, submit, factory, client, render, _, confirm = workspace
    confirm()
    render()
    factory.assert_called_once_with(base_url="http://127.0.0.1:8000",
                                    timeout=60.0, trust_env=False)
    submit.assert_called_once()
    assert submit.call_args.args[:2] == (upload.name, upload.getvalue())
    assert submit.call_args.kwargs["client"] is client
    metrics = dict(call.args for call in ui.metric.call_args_list)
    assert metrics == {"Processed records": "2", "Unique customers": "1",
                       "Predicted churn records": "1", "Predicted non-churn records": "1",
                       "Predicted churn rate": "50.00%", "Total predicted CLV": "\u00a380.00"}
    assert ui.dataframe.call_args.args[0]["prediction_id"].tolist() == [1, 2]
    assert list(ui.session_state["batch_submission_ledger"].values()) == ["success"]


def test_success_rerun_and_renamed_file(workspace):
    ui, upload, submit, factory, _, render, _, confirm = workspace
    confirm()
    render()
    render()
    upload.name = "renamed.csv"
    render()
    submit.assert_called_once()
    factory.assert_called_once()
    assert ui.dataframe.call_count == 3


def test_previous_success_not_latest(workspace):
    ui, upload, submit, _, _, render, _, confirm = workspace
    confirm()
    original = upload.getvalue.return_value
    render()
    upload.getvalue.return_value = b"different file"
    render()
    upload.getvalue.return_value = original
    render()
    assert submit.call_count == 2
    assert "already been submitted" in ui.info.call_args.args[0]
    assert ui.dataframe.call_count == 2


@pytest.mark.parametrize("error", [CSVValidationError("bad input"),
                                   BatchClientError("rejected")])
def test_definite_rejection(workspace, error):
    ui, _, submit, _, _, render, _, confirm = workspace
    confirm()
    submit.side_effect = error
    render()
    assert ui.session_state["batch_submission_ledger"] == {}
    ui.error.assert_called_once()
    ui.dataframe.assert_not_called()
    # A later explicit submission is allowed after a definite rejection.
    submit.side_effect = None
    render()
    assert submit.call_count == 2
    ui.dataframe.assert_called_once()


@pytest.mark.parametrize("error", [BatchClientError("timeout", outcome_uncertain=True),
                                   RuntimeError("unexpected failure")])
def test_uncertain_outcome_blocks_retry(workspace, error):
    ui, upload, submit, factory, _, render, _, confirm = workspace
    confirm()
    submit.side_effect = error
    render()
    ui.error.assert_called_once()
    assert list(ui.session_state["batch_submission_ledger"].values()) == ["uncertain"]
    upload.name = "renamed.csv"
    render()
    assert "may already have saved" in ui.warning.call_args.args[0]
    submit.assert_called_once()
    factory.assert_called_once()
    ui.dataframe.assert_not_called()


def test_remove_upload_preserves_session_guard(workspace):
    ui, upload, submit, _, _, render, _, confirm = workspace
    confirm()
    render()
    ui.file_uploader.return_value = None
    render()
    ui.file_uploader.return_value = upload
    render()
    submit.assert_called_once()
    assert ui.dataframe.call_count == 2

def test_csv_download_available(workspace):
    """Make the CSV available without preparing a PDF."""
    ui, _, submit, _, _, render, _, confirm = workspace

    confirm()

    ui.button.side_effect = lambda *args, **kwargs: (
        kwargs.get("key") == "batch_submit"
    )

    render()

    downloads = {
        call.kwargs["key"]: call
        for call in ui.download_button.call_args_list
    }

    assert "batch_csv_download" in downloads
    assert "batch_pdf_download" not in downloads

    csv_call = downloads["batch_csv_download"]

    assert csv_call.kwargs["mime"] == "text/csv"
    assert csv_call.kwargs["file_name"] == "batch_predictions.csv"
    assert csv_call.kwargs["on_click"] == "ignore"

    assert isinstance(csv_call.args[1], bytes)
    assert csv_call.args[1].startswith(b"\xef\xbb\xbf")

    submit.assert_called_once()


def test_prepare_pdf_download(workspace):
    """Generate a valid PDF only after explicit preparation."""
    ui, _, submit, _, _, render, _, confirm = workspace

    confirm()
    render()

    downloads = {
        call.kwargs["key"]: call
        for call in ui.download_button.call_args_list
    }

    assert "batch_pdf_download" in downloads

    pdf_call = downloads["batch_pdf_download"]

    assert pdf_call.kwargs["mime"] == "application/pdf"
    assert pdf_call.kwargs["file_name"] == "batch_predictions.pdf"
    assert pdf_call.kwargs["on_click"] == "ignore"
    assert pdf_call.args[1].startswith(b"%PDF-")

    assert "batch_pdf_report" in ui.session_state

    submit.assert_called_once()


def test_pdf_preserved_on_rerun(workspace, monkeypatch):
    """Reuse the prepared PDF without regenerating predictions."""
    from frontend import report_service

    ui, _, submit, _, _, render, _, confirm = workspace

    confirm()
    render()

    original = ui.session_state["batch_pdf_report"]

    generator = Mock(
        side_effect=AssertionError("Unexpected PDF regeneration")
    )

    monkeypatch.setattr(
        report_service,
        "build_batch_pdf",
        generator,
    )

    ui.button.return_value = False
    ui.download_button.reset_mock()

    render()

    assert ui.session_state["batch_pdf_report"] == original

    generator.assert_not_called()
    submit.assert_called_once()

    assert any(
        call.kwargs["key"] == "batch_pdf_download"
        for call in ui.download_button.call_args_list
    )


def test_new_batch_hides_previous_pdf(workspace):
    """Prevent an old PDF from appearing under a new response."""
    ui, upload, submit, _, _, render, _, confirm = workspace

    confirm()
    render()

    original = ui.session_state["batch_pdf_report"]

    previous_result = submit.return_value

    predictions = [
        prediction.model_copy(
            update={
                "prediction_id": prediction.prediction_id + 100,
            }
        )
        for prediction in previous_result.predictions
    ]

    submit.return_value = previous_result.model_copy(
        update={
            "filename": "new_customers.csv",
            "predictions": predictions,
        }
    )

    upload.name = "new_customers.csv"
    upload.getvalue.return_value = b"new synthetic CSV content"

    ui.button.side_effect = lambda *args, **kwargs: (
        kwargs.get("key") == "batch_submit"
    )

    ui.download_button.reset_mock()

    render()

    assert submit.call_count == 2

    assert ui.session_state["batch_pdf_report"] == original

    downloads = {
        call.kwargs["key"]
        for call in ui.download_button.call_args_list
    }

    assert "batch_csv_download" in downloads
    assert "batch_pdf_download" not in downloads


def test_pdf_generation_failure(workspace, monkeypatch):
    """Keep CSV available when PDF generation fails."""
    from frontend import report_service

    ui, _, submit, _, _, render, _, confirm = workspace

    generator = Mock(
        side_effect=RuntimeError("Synthetic PDF failure")
    )

    monkeypatch.setattr(
        report_service,
        "build_batch_pdf",
        generator,
    )

    confirm()
    render()

    generator.assert_called_once()
    submit.assert_called_once()

    assert any(
        "Unable to generate the PDF report" in call.args[0]
        for call in ui.error.call_args_list
    )

    downloads = {
        call.kwargs["key"]
        for call in ui.download_button.call_args_list
    }

    assert "batch_csv_download" in downloads
    assert "batch_pdf_download" not in downloads

    assert "batch_pdf_report" not in ui.session_state

    assert list(
        ui.session_state["batch_submission_ledger"].values()
    ) == ["success"]


def test_report_generation_without_resubmission(workspace):
    """Preparing a report must not trigger another API request."""
    ui, _, submit, factory, _, render, _, confirm = workspace

    confirm()

    ui.button.side_effect = lambda *args, **kwargs: (
        kwargs.get("key") == "batch_submit"
    )

    render()

    assert "batch_pdf_report" not in ui.session_state

    ui.button.side_effect = lambda *args, **kwargs: (
        kwargs.get("key") == "batch_prepare_pdf"
    )

    render()

    assert "batch_pdf_report" in ui.session_state

    submit.assert_called_once()
    factory.assert_called_once()

    assert any(
        call.kwargs["key"] == "batch_pdf_download"
        for call in ui.download_button.call_args_list
    )
