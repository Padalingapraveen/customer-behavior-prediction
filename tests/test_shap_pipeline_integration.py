
"""End-to-end integration tests for the SHAP pipeline."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scipy.special import expit

from src.explainability.shap_pipeline import (
    get_shap_protected_paths,
    run_shap_pipeline,
)
from src.explainability.shap_persistence import (
    get_shap_paths,
    verify_shap_artifacts,
)
from src.models.evaluation_pipeline import (
    calculate_file_hashes,
    verify_file_integrity,
)


def test_complete_shap_pipeline(
    tmp_path: Path,
) -> None:
    """Execute and verify the actual SHAP artifact pipeline."""

    protected_paths = get_shap_protected_paths()

    protected_hashes = calculate_file_hashes(
        protected_paths
    )

    official_paths = get_shap_paths()

    official_state = {
        key: path.exists()
        for key, path in official_paths.items()
    }

    output_directory = tmp_path / "shap_output"

    expected_paths = get_shap_paths(
        output_directory
    )

    try:

        summary = run_shap_pipeline(
            output_directory=output_directory
        )

        # Verify pipeline execution summary.

        assert summary["model_name"] == "lightgbm"

        assert summary["experiment_id"] == (
            "eba34d01aebc441f937ec833131f505d"
        )

        assert summary["evaluation_partition"] == (
            "validation"
        )

        assert summary["customer_count"] == 784

        assert summary["feature_count"] == 60

        assert summary["local_record_count"] == 47040

        assert summary["artifact_count"] == 9

        assert summary["protected_file_count"] == len(
            protected_hashes
        )

        assert summary["max_additivity_error"] <= 1e-6

        assert summary["max_probability_error"] <= 1e-6

        assert summary["execution_seconds"] > 0

        assert summary["model_retrained"] is False

        assert summary[
            "independent_test_evaluated"
        ] is False

        # Verify all nine published artifacts.

        actual_paths = {
            key: Path(path)
            for key, path in summary["artifacts"].items()
        }

        assert actual_paths == expected_paths

        verify_shap_artifacts(actual_paths)

        assert set(output_directory.iterdir()) == set(
            expected_paths.values()
        )

        # Verify metadata.

        metadata = json.loads(
            expected_paths["metadata"].read_text(
                encoding="utf-8"
            )
        )

        assert metadata["schema_version"] == "1.0.0"

        assert metadata["model"]["model_name"] == (
            "lightgbm"
        )

        assert metadata["model"]["experiment_id"] == (
            summary["experiment_id"]
        )

        assert metadata["model"]["selection_status"] == (
            "provisional"
        )

        assert metadata["dataset"]["customer_count"] == 784

        assert metadata["dataset"]["feature_count"] == 60

        assert metadata["dataset"]["local_record_count"] == (
            47040
        )

        assert metadata["explanation"][
            "evaluation_partition"
        ] == "validation"

        assert metadata["explanation"][
            "contribution_unit"
        ] == "log_odds"

        assert metadata["explanation"][
            "classification_threshold"
        ] == 0.5

        assert metadata["artifacts"] == {
            key: path.name
            for key, path in expected_paths.items()
        }

        model_hash = metadata["model"][
            "artifact_sha256"
        ]

        model_filename = metadata["model"][
            "artifact_path"
        ]

        matching_paths = [
            path
            for path in protected_hashes
            if path.name == model_filename
        ]

        assert len(matching_paths) == 1

        assert model_hash == protected_hashes[
            matching_paths[0]
        ]

        # Restore explanation tables.

        importance = pd.read_csv(
            expected_paths["global_importance"],
            float_precision="round_trip",
        )

        customers = pd.read_csv(
            expected_paths["representative_customers"],
            float_precision="round_trip",
        )

        local = pd.read_csv(
            expected_paths["customer_values"],
            float_precision="round_trip",
        )

        assert importance.shape == (60, 13)

        assert customers.shape == (3, 15)

        assert local.shape == (47040, 12)

        # Verify global importance.

        assert importance["rank"].tolist() == list(
            range(1, 61)
        )

        assert importance[
            "mean_absolute_shap"
        ].is_monotonic_decreasing

        assert (
            importance["mean_absolute_shap"] > 0
        ).sum() == 20

        np.testing.assert_allclose(
            importance["importance_share_pct"].sum(),
            100.0,
            atol=1e-10,
        )

        assert importance.iloc[0]["feature"] == (
            "numeric__engagement_score"
        )

        assert importance.iloc[1]["feature"] == (
            "numeric__recency_days"
        )

        # Verify representative customer identities.

        representative_ids = dict(
            zip(
                customers["risk_type"],
                customers["customer_id"],
            )
        )

        assert representative_ids == {
            "low_risk": 13408,
            "high_risk": 14637,
            "borderline": 16305,
        }

        # Verify complete local explanations.

        assert local["customer_id"].nunique() == 784

        assert local["feature_name"].nunique() == 60

        assert not local.isna().any().any()

        assert not local.duplicated(
            ["customer_id", "feature_index"]
        ).any()

        assert (
            local.groupby("customer_id").size() == 60
        ).all()

        assert local["direction"].value_counts().to_dict() == {
            "neutral": 31360,
            "decreases_risk": 8061,
            "increases_risk": 7619,
        }

        # Verify numerical reconstruction for all customers.

        grouped = local.groupby(
            "customer_id"
        )

        reconstructed_raw = (
            grouped["base_value"].first()
            + grouped["shap_value"].sum()
        )

        expected_raw = grouped[
            "raw_score"
        ].first()

        np.testing.assert_allclose(
            reconstructed_raw.to_numpy(),
            expected_raw.to_numpy(),
            atol=1e-6,
            rtol=1e-6,
        )

        reconstructed_probability = expit(
            reconstructed_raw.to_numpy()
        )

        expected_probability = grouped[
            "churn_probability"
        ].first().to_numpy()

        np.testing.assert_allclose(
            reconstructed_probability,
            expected_probability,
            atol=1e-6,
            rtol=1e-6,
        )

        # Verify staging cleanup.

        assert not list(
            tmp_path.glob(".shap_stage_*")
        )

        # Verify complete pipeline overwrite protection.

        published_hashes = calculate_file_hashes(
            list(expected_paths.values())
        )

        with pytest.raises(FileExistsError):

            run_shap_pipeline(
                output_directory=output_directory
            )

        verify_file_integrity(
            published_hashes
        )

        print("\n===== SHAP INTEGRATION RESULTS =====")

        print("Model:", summary["model_name"])

        print("Customers:", summary["customer_count"])

        print("Features:", summary["feature_count"])

        print("Local records:", len(local))

        print("Published artifacts:", len(actual_paths))

        print(
            "Maximum additivity error:",
            summary["max_additivity_error"],
        )

        print(
            "Maximum probability error:",
            summary["max_probability_error"],
        )

        print(
            "Pipeline execution seconds:",
            summary["execution_seconds"],
        )

        print("CSV restoration: PASSED")
        print("Metadata verification: PASSED")
        print("Numerical reconstruction: PASSED")
        print("Staging cleanup: PASSED")
        print("Overwrite protection: PASSED")

        print("\n===== TEMPORARY ARTIFACT DETAILS =====")

        total_bytes = 0

        for key, path in actual_paths.items():

            size = path.stat().st_size

            total_bytes += size

            print(
                key,
                "|",
                path.name,
                "| Bytes:",
                size,
            )

        print("Total artifact bytes:", total_bytes)

    finally:

        verify_file_integrity(
            protected_hashes
        )

        assert set(
            get_shap_protected_paths()
        ) == set(protected_paths)

        assert official_state == {
            key: path.exists()
            for key, path in official_paths.items()
        }

        print("\n===== HISTORICAL PROTECTION =====")

        print(
            "Protected files:",
            len(protected_hashes),
        )

        print("Historical integrity: PASSED")
        print("Historical inventory: PASSED")
        print("Official artifact state unchanged: PASSED")
