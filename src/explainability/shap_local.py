"""Customer-level SHAP explanations and interactive force plots."""

import logging
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
import shap

from scipy.special import expit

from src.explainability.shap_engine import (
    ShapExplanationResult,
)
from src.explainability.shap_customers import (
    validate_customer_result,
    select_representative_customers,
    validate_threshold,
)
from src.utils.config import load_config


logger = logging.getLogger(__name__)


LOCAL_COLUMNS = (
    "customer_id",
    "feature_index",
    "feature_name",
    "feature_value",
    "shap_value",
    "absolute_shap_value",
    "contribution_rank",
    "direction",
    "base_value",
    "raw_score",
    "churn_probability",
    "reconstructed_probability",
)


FORCE_PLOT_KEYS = {
    "low_risk": "low_risk_force_plot",
    "high_risk": "high_risk_force_plot",
    "borderline": "borderline_force_plot",
}


def get_customer_index(
    result: ShapExplanationResult,
    customer_id: int,
) -> int:
    """Resolve a customer ID to its explanation row."""

    if (
        isinstance(customer_id, bool)
        or not isinstance(customer_id, Integral)
        or not 0 < customer_id < 2**63
    ):
        raise ValueError("Invalid customer ID")

    try:
        return result.customer_ids.index(
            int(customer_id)
        )
    except ValueError as error:
        raise ValueError(
            f"Customer not found: {customer_id}"
        ) from error


def build_customer_records(
    result: ShapExplanationResult,
    index: int,
) -> list[dict]:
    """Build feature contribution records for one validated row."""

    contributions = result.values[index]

    ranked_indices = np.argsort(
        -np.abs(contributions),
        kind="stable",
    )

    records = []

    for rank, feature_index in enumerate(
        ranked_indices,
        start=1,
    ):

        value = float(
            contributions[feature_index]
        )

        if value > 0:
            direction = "increases_risk"
        elif value < 0:
            direction = "decreases_risk"
        else:
            direction = "neutral"

        records.append({
            "customer_id": int(
                result.customer_ids[index]
            ),
            "feature_index": int(feature_index),
            "feature_name": (
                result.feature_names[feature_index]
            ),
            "feature_value": float(
                result.feature_values[
                    index,
                    feature_index,
                ]
            ),
            "shap_value": value,
            "absolute_shap_value": abs(value),
            "contribution_rank": rank,
            "direction": direction,
            "base_value": float(
                result.base_values[index]
            ),
            "raw_score": float(
                result.raw_scores[index]
            ),
            "churn_probability": float(
                result.probabilities[index]
            ),
            "reconstructed_probability": float(
                result.reconstructed_probabilities[index]
            ),
        })

    return records


def validate_local_table(
    table: pd.DataFrame,
    result: ShapExplanationResult,
    customer_ids: tuple[int, ...],
) -> None:
    """Verify local explanation schema and numerical consistency."""

    if not isinstance(table, pd.DataFrame):
        raise ValueError("Expected a DataFrame")

    if tuple(table.columns) != LOCAL_COLUMNS:
        raise ValueError("Invalid local explanation schema")

    feature_count = len(result.feature_names)

    expected_rows = (
        len(customer_ids) * feature_count
    )

    if table.shape != (
        expected_rows,
        len(LOCAL_COLUMNS),
    ):
        raise ValueError(
            "Local explanation shape mismatch"
        )

    if table.isna().any().any():
        raise ValueError(
            "Missing local explanation values"
        )

    integer_columns = (
        "customer_id",
        "feature_index",
        "contribution_rank",
    )

    for column in integer_columns:

        if not pd.api.types.is_integer_dtype(
            table[column]
        ):
            raise ValueError(
                f"Invalid integer column: {column}"
            )

    numeric_columns = table.select_dtypes(
        include="number"
    )

    if not np.isfinite(
        numeric_columns.to_numpy()
    ).all():
        raise ValueError(
            "Non-finite local explanation values"
        )

    if table.duplicated(
        ["customer_id", "feature_index"]
    ).any():
        raise ValueError(
            "Duplicate customer-feature records"
        )

    if set(table["customer_id"]) != set(
        customer_ids
    ):
        raise ValueError(
            "Customer coverage mismatch"
        )

    settings = load_config()[
        "explainability"
    ]["shap"]

    atol = settings["additivity_atol"]
    rtol = settings["additivity_rtol"]

    def compare(
        actual: object,
        expected: object,
        message: str,
    ) -> None:
        """Compare numerical explanation values."""

        if not np.allclose(
            actual,
            expected,
            atol=atol,
            rtol=rtol,
        ):
            raise ValueError(message)

    for customer_id, group in table.groupby(
        "customer_id",
        sort=False,
    ):

        index = get_customer_index(
            result,
            customer_id,
        )

        ordered = group.sort_values(
            "feature_index"
        )

        if ordered["feature_index"].tolist() != list(
            range(feature_count)
        ):
            raise ValueError(
                "Feature index alignment mismatch"
            )

        if tuple(
            ordered["feature_name"]
        ) != result.feature_names:
            raise ValueError(
                "Feature name alignment mismatch"
            )

        compare(
            ordered["feature_value"],
            result.feature_values[index],
            "Feature value mismatch",
        )

        compare(
            ordered["shap_value"],
            result.values[index],
            "SHAP value mismatch",
        )

        compare(
            ordered["absolute_shap_value"],
            np.abs(result.values[index]),
            "Absolute contribution mismatch",
        )

        expected_order = np.argsort(
            -np.abs(result.values[index]),
            kind="stable",
        )

        ranked = group.sort_values(
            "contribution_rank"
        )

        if ranked["contribution_rank"].tolist() != list(
            range(1, feature_count + 1)
        ):
            raise ValueError(
                "Contribution rank mismatch"
            )

        if not np.array_equal(
            ranked["feature_index"].to_numpy(),
            expected_order,
        ):
            raise ValueError(
                "Contribution ordering mismatch"
            )

        expected_directions = np.where(
            result.values[index] > 0,
            "increases_risk",
            np.where(
                result.values[index] < 0,
                "decreases_risk",
                "neutral",
            ),
        )

        if not np.array_equal(
            ordered["direction"].to_numpy(),
            expected_directions,
        ):
            raise ValueError(
                "Contribution direction mismatch"
            )

        expected_fields = {
            "base_value": result.base_values[index],
            "raw_score": result.raw_scores[index],
            "churn_probability": (
                result.probabilities[index]
            ),
            "reconstructed_probability": (
                result.reconstructed_probabilities[index]
            ),
        }

        for column, expected in expected_fields.items():

            compare(
                ordered[column],
                expected,
                f"{column} mismatch",
            )

        reconstructed_raw = (
            result.base_values[index]
            + ordered["shap_value"].sum()
        )

        compare(
            reconstructed_raw,
            result.raw_scores[index],
            "Local additivity mismatch",
        )

        compare(
            expit(reconstructed_raw),
            result.probabilities[index],
            "Local probability mismatch",
        )


def build_local_explanations(
    result: ShapExplanationResult,
    customer_id: int | None = None,
) -> pd.DataFrame:
    """Generate explanations for one or all validation customers."""

    validate_customer_result(result)

    if customer_id is None:

        indices = range(
            len(result.customer_ids)
        )

        selected_ids = result.customer_ids

    else:

        index = get_customer_index(
            result,
            customer_id,
        )

        indices = [index]

        selected_ids = (
            int(customer_id),
        )

    records = []

    for index in indices:

        records.extend(
            build_customer_records(
                result,
                index,
            )
        )

    table = pd.DataFrame(
        records,
        columns=LOCAL_COLUMNS,
    )

    integer_columns = [
        "customer_id",
        "feature_index",
        "contribution_rank",
    ]

    table[integer_columns] = (
        table[integer_columns].astype(
            np.int64
        )
    )

    validate_local_table(
        table,
        result,
        selected_ids,
    )

    logger.info(
        "Generated %d local explanation records "
        "for %d customers",
        len(table),
        len(selected_ids),
    )

    return table


def save_customer_force_plot(
    result: ShapExplanationResult,
    customer_id: int,
    path: Path,
) -> Path:
    """Save a standalone interactive customer SHAP force plot."""

    validate_customer_result(result)

    index = get_customer_index(
        result,
        customer_id,
    )

    path = Path(path)

    if path.suffix.lower() != ".html":
        raise ValueError(
            "Force plot requires an HTML destination"
        )

    if path.exists() or path.is_symlink():
        raise FileExistsError(
            f"Force plot already exists: {path}"
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    visualization = shap.force_plot(
        base_value=float(
            result.base_values[index]
        ),
        shap_values=result.values[index].copy(),
        features=result.feature_values[index].copy(),
        feature_names=list(
            result.feature_names
        ),
        out_names="Churn probability",
        link="logit",
        matplotlib=False,
    )

    try:

        shap.save_html(
            str(path),
            visualization,
            full_html=True,
        )

        content = path.read_text(
            encoding="utf-8"
        )

        if (
            "<html" not in content.lower()
            or "</html>" not in content.lower()
            or "SHAP" not in content
            or path.stat().st_size == 0
        ):
            raise RuntimeError(
                "Invalid force plot HTML"
            )

    except BaseException:

        path.unlink(missing_ok=True)

        raise

    logger.info(
        "Saved force plot for customer %d: %s",
        customer_id,
        path,
    )

    return path


def save_representative_force_plots(
    result: ShapExplanationResult,
    threshold: float,
    output_directory: Path,
) -> dict[str, Path]:
    """Generate force plots for three representative customers."""

    threshold = validate_threshold(
        threshold
    )

    customers = select_representative_customers(
        result,
        threshold,
    )

    output = load_config()[
        "explainability"
    ]["shap"]["output"]

    output_directory = Path(
        output_directory
    )

    destinations = {}

    for risk_type, config_key in (
        FORCE_PLOT_KEYS.items()
    ):

        filename = output[config_key]

        if (
            not isinstance(filename, str)
            or Path(filename).name != filename
            or Path(filename).suffix.lower() != ".html"
        ):
            raise ValueError(
                "Invalid force plot filename"
            )

        destinations[risk_type] = (
            output_directory / filename
        )

    if len(set(destinations.values())) != 3:
        raise ValueError(
            "Duplicate force plot destinations"
        )

    for path in destinations.values():

        if path.exists() or path.is_symlink():
            raise FileExistsError(
                f"Force plot already exists: {path}"
            )

    generated = {}

    try:

        for row in customers.itertuples(
            index=False
        ):

            generated[row.risk_type] = (
                save_customer_force_plot(
                    result,
                    int(row.customer_id),
                    destinations[row.risk_type],
                )
            )

    except BaseException:

        for path in generated.values():
            path.unlink(missing_ok=True)

        raise

    return generated