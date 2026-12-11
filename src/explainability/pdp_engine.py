"""Partial dependence analysis for the selected churn classifier."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from sklearn.inspection import partial_dependence

from src.explainability.shap_dataset import ShapPreparedData


PDP_COLUMNS = (
    "feature",
    "grid_index",
    "feature_value",
    "mean_churn_probability",
    "baseline_probability",
    "difference_from_baseline",
    "manual_probability",
    "verification_error",
    "customer_count",
)


@dataclass(frozen=True)
class PDPSettings:
    """Configuration for partial dependence analysis."""

    evaluation_partition: str
    positive_class: int
    method: str
    grid_resolution: int
    percentiles: tuple[float, float]
    features: tuple[str, ...]


@dataclass(frozen=True)
class PDPFeatureResult:
    """Partial dependence results for one feature."""

    feature: str
    grid_values: np.ndarray
    probabilities: np.ndarray
    manual_probabilities: np.ndarray
    baseline_probability: float
    customer_count: int

    @property
    def max_verification_error(self) -> float:
        """Return maximum numerical verification error."""

        return float(
            np.max(
                np.abs(
                    self.probabilities
                    - self.manual_probabilities
                )
            )
        )

    @property
    def probability_range(self) -> float:
        """Return the range of average churn probabilities."""

        return float(
            self.probabilities.max()
            - self.probabilities.min()
        )


def validate_pdp_settings(
    settings: PDPSettings,
) -> None:
    """Validate configured PDP analysis settings."""

    if settings.evaluation_partition != "validation":
        raise ValueError(
            "PDP must use the validation partition."
        )

    if (
        type(settings.positive_class) is not int
        or settings.positive_class != 1
    ):
        raise ValueError(
            "Positive class must be integer 1."
        )

    if settings.method != "brute":
        raise ValueError(
            "PDP method must be brute."
        )

    if (
        type(settings.grid_resolution) is not int
        or settings.grid_resolution < 2
    ):
        raise ValueError(
            "Grid resolution must be an integer >= 2."
        )

    if len(settings.percentiles) != 2:
        raise ValueError(
            "Exactly two percentiles are required."
        )

    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not np.isfinite(value)
        for value in settings.percentiles
    ):
        raise ValueError(
            "Percentiles must be finite numbers."
        )

    lower, upper = settings.percentiles

    if not 0 <= lower < upper <= 1:
        raise ValueError(
            "Percentiles must satisfy 0 <= lower < upper <= 1."
        )

    if not 2 <= len(settings.features) <= 3:
        raise ValueError(
            "PDP requires two or three selected features."
        )

    if any(
        not isinstance(feature, str)
        or not feature.startswith("numeric__")
        or not feature.removeprefix("numeric__")
        for feature in settings.features
    ):
        raise ValueError(
            "PDP requires valid numeric feature names."
        )

    if len(set(settings.features)) != len(
        settings.features
    ):
        raise ValueError(
            "PDP features must be unique."
        )


def get_pdp_settings() -> PDPSettings:
    """Load PDP settings from the project configuration."""

    with Path("config/config.yaml").open(
        encoding="utf-8"
    ) as file:

        config = yaml.safe_load(file)

    section = config["explainability"]["pdp"]

    settings = PDPSettings(
        evaluation_partition=section[
            "evaluation_partition"
        ],
        positive_class=section["positive_class"],
        method=section["method"],
        grid_resolution=section["grid_resolution"],
        percentiles=tuple(section["percentiles"]),
        features=tuple(section["features"]),
    )

    validate_pdp_settings(settings)

    return settings


def validate_probabilities(
    probabilities: np.ndarray,
    expected_count: int,
) -> np.ndarray:
    """Validate binary churn probability outputs."""

    values = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if values.shape != (expected_count,):
        raise ValueError(
            "Unexpected probability output shape."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Probabilities contain non-finite values."
        )

    if ((values < 0) | (values > 1)).any():
        raise ValueError(
            "Probabilities must be between zero and one."
        )

    return values


def predict_churn_probabilities(
    classifier: Any,
    features: pd.DataFrame,
) -> np.ndarray:
    """Return validated positive-class probabilities."""

    if list(classifier.classes_) != [0, 1]:
        raise ValueError(
            "Classifier classes must be [0, 1]."
        )

    probabilities = np.asarray(
        classifier.predict_proba(features),
        dtype=np.float64,
    )

    if probabilities.shape != (len(features), 2):
        raise ValueError(
            "Expected binary probability matrix."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Probability matrix contains invalid values."
        )

    if (
        (probabilities < 0)
        | (probabilities > 1)
    ).any():
        raise ValueError(
            "Invalid probability matrix values."
        )

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-10,
        rtol=0,
    ):
        raise ValueError(
            "Probability rows must sum to one."
        )

    return validate_probabilities(
        probabilities[:, 1],
        len(features),
    )


def validate_pdp_data(
    data: ShapPreparedData,
    settings: PDPSettings,
) -> float:
    """Validate model inputs and original probabilities."""

    validate_pdp_settings(settings)

    features = data.transformed_features

    if not isinstance(features, pd.DataFrame):
        raise TypeError(
            "Transformed features must be a DataFrame."
        )

    if features.empty:
        raise ValueError(
            "Validation features cannot be empty."
        )

    if features.columns.has_duplicates:
        raise ValueError(
            "Feature names must be unique."
        )

    if tuple(features.columns) != tuple(
        data.feature_names
    ):
        raise ValueError(
            "Feature names do not match model schema."
        )

    if len(features) != len(data.customer_ids):
        raise ValueError(
            "Customer and feature counts do not match."
        )

    if len(set(data.customer_ids)) != len(
        data.customer_ids
    ):
        raise ValueError(
            "Customer IDs must be unique."
        )

    if not np.isfinite(
        features.to_numpy(dtype=np.float64)
    ).all():
        raise ValueError(
            "Validation features contain invalid values."
        )

    for feature in settings.features:

        if feature not in features.columns:
            raise ValueError(
                f"Missing PDP feature: {feature}"
            )

        if features[feature].nunique() < 2:
            raise ValueError(
                f"PDP feature is constant: {feature}"
            )

    original = validate_probabilities(
        data.probabilities,
        len(features),
    )

    predicted = predict_churn_probabilities(
        data.classifier,
        features,
    )

    if not np.allclose(
        predicted,
        original,
        atol=1e-12,
        rtol=0,
    ):
        raise ValueError(
            "Original model probabilities do not match."
        )

    return float(original.mean())


def validate_pdp_result(
    result: PDPFeatureResult,
) -> None:
    """Validate a completed partial dependence result."""

    grid = np.asarray(result.grid_values)

    if grid.ndim != 1 or grid.size < 2:
        raise ValueError(
            "PDP grid must contain at least two values."
        )

    if not np.isfinite(grid).all():
        raise ValueError(
            "PDP grid contains non-finite values."
        )

    if not (np.diff(grid) > 0).all():
        raise ValueError(
            "PDP grid must be strictly increasing."
        )

    validate_probabilities(
        result.probabilities,
        len(grid),
    )

    validate_probabilities(
        result.manual_probabilities,
        len(grid),
    )

    if (
        not np.isfinite(result.baseline_probability)
        or not 0 <= result.baseline_probability <= 1
    ):
        raise ValueError(
            "Invalid baseline probability."
        )

    if (
        type(result.customer_count) is not int
        or result.customer_count < 1
    ):
        raise ValueError(
            "Invalid customer count."
        )

    if result.max_verification_error > 1e-12:
        raise ValueError(
            "Manual and sklearn PDP results disagree."
        )


def calculate_manual_pdp(
    classifier: Any,
    features: pd.DataFrame,
    feature: str,
    grid_values: np.ndarray,
) -> np.ndarray:
    """Independently calculate PDP using model predictions."""

    if feature not in features.columns:
        raise ValueError(
            f"Unknown feature: {feature}"
        )

    averages = []

    for grid_value in grid_values:

        modified = features.copy(deep=True)

        modified[feature] = float(grid_value)

        probabilities = predict_churn_probabilities(
            classifier,
            modified,
        )

        averages.append(
            float(probabilities.mean())
        )

    return np.asarray(
        averages,
        dtype=np.float64,
    )


def calculate_feature_pdp(
    data: ShapPreparedData,
    settings: PDPSettings,
    feature: str,
) -> PDPFeatureResult:
    """Calculate and independently verify one PDP curve."""

    baseline = validate_pdp_data(
        data,
        settings,
    )

    if feature not in settings.features:
        raise ValueError(
            f"Feature is not configured for PDP: {feature}"
        )

    original = data.transformed_features

    snapshot = original.copy(deep=True)

    working = original.copy(deep=True)

    result = partial_dependence(
        estimator=data.classifier,
        X=working,
        features=[feature],
        response_method="predict_proba",
        method=settings.method,
        grid_resolution=settings.grid_resolution,
        percentiles=settings.percentiles,
        kind="average",
    )

    grid = np.asarray(
        result["grid_values"][0],
        dtype=np.float64,
    )

    averages = np.asarray(
        result["average"],
        dtype=np.float64,
    )

    if averages.shape != (1, len(grid)):
        raise ValueError(
            "Unexpected binary PDP output shape."
        )

    if len(grid) > settings.grid_resolution:
        raise ValueError(
            "PDP grid exceeds configured resolution."
        )

    manual = calculate_manual_pdp(
        classifier=data.classifier,
        features=original,
        feature=feature,
        grid_values=grid,
    )

    output = PDPFeatureResult(
        feature=feature,
        grid_values=grid,
        probabilities=averages[0],
        manual_probabilities=manual,
        baseline_probability=baseline,
        customer_count=len(original),
    )

    validate_pdp_result(output)

    if not original.equals(snapshot):
        raise RuntimeError(
            "Original validation features were modified."
        )

    return output


def calculate_all_pdp(
    data: ShapPreparedData,
    settings: PDPSettings,
) -> tuple[PDPFeatureResult, ...]:
    """Calculate all configured partial dependence curves."""

    validate_pdp_settings(settings)

    return tuple(
        calculate_feature_pdp(
            data,
            settings,
            feature,
        )
        for feature in settings.features
    )


def validate_result_collection(
    results: tuple[PDPFeatureResult, ...],
) -> None:
    """Validate a collection of compatible PDP results."""

    if not results:
        raise ValueError(
            "PDP results cannot be empty."
        )

    names = [
        result.feature
        for result in results
    ]

    if len(set(names)) != len(names):
        raise ValueError(
            "Duplicate PDP result features."
        )

    baseline = results[0].baseline_probability

    customer_count = results[0].customer_count

    for result in results:

        validate_pdp_result(result)

        if not np.isclose(
            result.baseline_probability,
            baseline,
            atol=1e-12,
            rtol=0,
        ):
            raise ValueError(
                "Inconsistent PDP baselines."
            )

        if result.customer_count != customer_count:
            raise ValueError(
                "Inconsistent PDP customer counts."
            )


def build_pdp_table(
    results: tuple[PDPFeatureResult, ...],
) -> pd.DataFrame:
    """Convert PDP results into a structured table."""

    validate_result_collection(results)

    records = []

    for result in results:

        for index, grid_value in enumerate(
            result.grid_values
        ):

            probability = float(
                result.probabilities[index]
            )

            manual = float(
                result.manual_probabilities[index]
            )

            records.append(
                {
                    "feature": result.feature,
                    "grid_index": index,
                    "feature_value": float(grid_value),
                    "mean_churn_probability": probability,
                    "baseline_probability": (
                        result.baseline_probability
                    ),
                    "difference_from_baseline": (
                        probability
                        - result.baseline_probability
                    ),
                    "manual_probability": manual,
                    "verification_error": abs(
                        probability - manual
                    ),
                    "customer_count": (
                        result.customer_count
                    ),
                }
            )

    return pd.DataFrame(
        records,
        columns=PDP_COLUMNS,
    )


def summarize_pdp_results(
    results: tuple[PDPFeatureResult, ...],
) -> dict[str, Any]:
    """Summarize PDP curves using descriptive statistics."""

    validate_result_collection(results)

    summaries = []

    for result in results:

        probabilities = result.probabilities

        summaries.append(
            {
                "feature": result.feature,
                "grid_count": len(result.grid_values),
                "grid_minimum": float(
                    result.grid_values.min()
                ),
                "grid_maximum": float(
                    result.grid_values.max()
                ),
                "minimum_probability": float(
                    probabilities.min()
                ),
                "maximum_probability": float(
                    probabilities.max()
                ),
                "mean_probability": float(
                    probabilities.mean()
                ),
                "first_probability": float(
                    probabilities[0]
                ),
                "last_probability": float(
                    probabilities[-1]
                ),
                "endpoint_change": float(
                    probabilities[-1]
                    - probabilities[0]
                ),
                "probability_range": (
                    result.probability_range
                ),
                "max_verification_error": (
                    result.max_verification_error
                ),
            }
        )

    return {
        "feature_count": len(results),
        "customer_count": results[0].customer_count,
        "baseline_probability": (
            results[0].baseline_probability
        ),
        "total_grid_points": sum(
            len(result.grid_values)
            for result in results
        ),
        "max_verification_error": max(
            result.max_verification_error
            for result in results
        ),
        "features": summaries,
    }


def get_feature_display_name(
    feature: str,
) -> str:
    """Convert internal feature names into readable labels."""

    return (
        feature.removeprefix("numeric__")
        .replace("_", " ")
        .title()
    )


def plot_partial_dependence(
    results: tuple[PDPFeatureResult, ...],
    output_path: Path,
) -> None:
    """Generate a combined PDP visualization."""

    validate_result_collection(results)

    path = Path(output_path)

    if path.suffix.lower() != ".png":
        raise ValueError(
            "PDP plot must use PNG format."
        )

    if path.exists() or path.is_symlink():
        raise FileExistsError(
            f"PDP plot already exists: {path}"
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure, axes = plt.subplots(
        nrows=1,
        ncols=len(results),
        figsize=(6 * len(results), 5.5),
        squeeze=False,
        sharey=True,
    )

    try:

        for axis, result in zip(
            axes[0],
            results,
        ):

            axis.plot(
                result.grid_values,
                result.probabilities,
                color="#2563EB",
                linewidth=2.2,
                label="Partial dependence",
            )

            axis.axhline(
                result.baseline_probability,
                color="#64748B",
                linestyle="--",
                linewidth=1.5,
                label="Validation mean",
            )

            axis.set_title(
                get_feature_display_name(
                    result.feature
                ),
                fontsize=12,
                fontweight="bold",
            )

            axis.set_xlabel(
                get_feature_display_name(
                    result.feature
                )
            )

            axis.set_ylabel(
                "Average predicted churn probability"
            )

            axis.set_ylim(0, 1)

            axis.grid(
                alpha=0.2,
            )

            axis.legend(
                loc="best",
                fontsize=9,
            )

        figure.suptitle(
            "Customer Churn — Partial Dependence Analysis",
            fontsize=16,
            fontweight="bold",
        )

        figure.text(
            0.5,
            0.025,
            (
                "Validation customers | LightGBM | "
                "Model associations, not causal effects"
            ),
            ha="center",
            fontsize=10,
        )

        figure.tight_layout(
            rect=(0, 0.06, 1, 0.93)
        )

        created = False

        try:

            with path.open("xb") as file:

                created = True

                figure.savefig(
                    file,
                    format="png",
                    dpi=180,
                    bbox_inches="tight",
                )

            with path.open("rb") as file:

                signature = file.read(8)

            if signature != b"\x89PNG\r\n\x1a\n":
                raise RuntimeError(
                    "Invalid generated PNG file."
                )

        except BaseException:

            if created:
                path.unlink(missing_ok=True)

            raise

    finally:

        plt.close(figure)