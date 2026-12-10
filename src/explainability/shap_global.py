"""Global SHAP feature importance and visualization."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.explainability.shap_engine import (
    ShapExplanationResult,
)
from src.utils.config import load_config


logger = logging.getLogger(__name__)


def validate_global_result(
    result: ShapExplanationResult,
) -> None:
    """Validate customer and feature explanation alignment."""

    if not isinstance(result, ShapExplanationResult):
        raise TypeError(
            "Expected ShapExplanationResult"
        )

    customer_count = len(result.customer_ids)
    feature_count = len(result.feature_names)

    if customer_count == 0 or feature_count == 0:
        raise ValueError(
            "Explanation data cannot be empty"
        )

    if len(set(result.customer_ids)) != customer_count:
        raise ValueError(
            "Duplicate customer IDs"
        )

    if len(set(result.feature_names)) != feature_count:
        raise ValueError(
            "Duplicate feature names"
        )

    for name in result.feature_names:

        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                "Invalid feature name"
            )

    expected_shape = (
        customer_count,
        feature_count,
    )

    for array in (
        result.values,
        result.feature_values,
    ):

        if not isinstance(array, np.ndarray):
            raise ValueError(
                "Expected numerical explanation arrays"
            )

        if array.shape != expected_shape:
            raise ValueError(
                "Explanation matrix shape mismatch"
            )

        if array.dtype.kind not in "iuf":
            raise ValueError(
                "Explanation arrays must be numeric"
            )

        if not np.isfinite(array).all():
            raise ValueError(
                "Non-finite explanation values"
            )


def calculate_global_importance(
    result: ShapExplanationResult,
) -> pd.DataFrame:
    """Rank features using mean absolute SHAP contributions."""

    validate_global_result(result)

    values = result.values.astype(
        np.float64,
        copy=False,
    )

    absolute_values = np.abs(values)

    mean_absolute = absolute_values.mean(axis=0)
    total_importance = float(mean_absolute.sum())

    if not np.isfinite(total_importance):
        raise ValueError(
            "Non-finite global importance"
        )

    if total_importance > 0:

        importance_share = (
            mean_absolute / total_importance
        ) * 100.0

    else:

        importance_share = np.zeros_like(
            mean_absolute
        )

    importance = pd.DataFrame({
        "feature": result.feature_names,
        "mean_absolute_shap": mean_absolute,
        "mean_shap": values.mean(axis=0),
        "std_shap": values.std(axis=0),
        "min_shap": values.min(axis=0),
        "max_shap": values.max(axis=0),
        "positive_count": (values > 0).sum(axis=0),
        "negative_count": (values < 0).sum(axis=0),
        "zero_count": (values == 0).sum(axis=0),
        "nonzero_rate": (values != 0).mean(axis=0),
        "importance_share_pct": importance_share,
    })

    importance = importance.sort_values(
        by=["mean_absolute_shap", "feature"],
        ascending=[False, True],
        kind="stable",
    ).reset_index(drop=True)

    importance.insert(
        0,
        "rank",
        np.arange(
            1,
            len(importance) + 1,
            dtype=np.int64,
        ),
    )

    importance["cumulative_importance_pct"] = (
        importance["importance_share_pct"].cumsum()
    )

    if not np.isfinite(
        importance.select_dtypes(
            include="number"
        ).to_numpy()
    ).all():
        raise ValueError(
            "Non-finite importance statistics"
        )

    logger.info(
        "Global SHAP importance calculated: "
        "%d features, %d nonzero features",
        len(importance),
        int(
            (
                importance["mean_absolute_shap"] > 0
            ).sum()
        ),
    )
    integer_columns = [
        "rank",
        "positive_count",
        "negative_count",
        "zero_count",
    ]
    importance[integer_columns] = (
        importance[integer_columns].astype(
            np.int64
        )
    )

    return importance


def get_max_display(
    feature_count: int,
    max_display: int | None = None,
) -> int:
    """Resolve the configured number of displayed features."""

    if (
        isinstance(feature_count, bool)
        or not isinstance(feature_count, int)
        or feature_count <= 0
    ):
        raise ValueError(
            "Feature count must be a positive integer"
        )

    if max_display is None:

        max_display = load_config()[
            "explainability"
        ]["shap"]["max_display"]

    if (
        isinstance(max_display, bool)
        or not isinstance(max_display, int)
        or max_display <= 0
    ):
        raise ValueError(
            "max_display must be a positive integer"
        )

    return min(max_display, feature_count)


def validate_plot_path(path: Path) -> Path:
    """Validate a new PNG visualization destination."""

    path = Path(path)

    if path.suffix.lower() != ".png":
        raise ValueError(
            "Plot destination must use PNG format"
        )

    if path.exists() or path.is_symlink():
        raise FileExistsError(
            f"Plot destination already exists: {path}"
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    return path


def verify_png(path: Path) -> None:
    """Verify that a generated PNG file is nonempty."""

    if not path.is_file():
        raise RuntimeError(
            f"Plot was not generated: {path}"
        )

    with path.open("rb") as file:
        signature = file.read(8)

    if signature != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError(
            f"Invalid PNG file: {path}"
        )

    if path.stat().st_size <= 8:
        raise RuntimeError(
            f"Empty PNG file: {path}"
        )


def get_display_names(
    feature_names: tuple[str, ...],
) -> list[str]:
    """Remove preprocessing prefixes for readable plots."""

    names = []

    for name in feature_names:

        if name.startswith("numeric__"):
            name = name.removeprefix("numeric__")

        elif name.startswith("country__country_"):
            name = (
                "Country: "
                + name.removeprefix(
                    "country__country_"
                )
            )

        names.append(name)

    if len(set(names)) != len(names):
        raise ValueError(
            "Duplicate display feature names"
        )

    return names


def plot_shap_summary(
    result: ShapExplanationResult,
    path: Path,
    max_display: int | None = None,
) -> Path:
    """Generate the global SHAP beeswarm summary plot."""

    validate_global_result(result)

    display_count = get_max_display(
        len(result.feature_names),
        max_display,
    )

    names = get_display_names(
        result.feature_names
    )

    path = validate_plot_path(path)

    figure = None

    try:

        figure = plt.figure(
            figsize=(12, 9)
        )

        shap.summary_plot(
            shap_values=result.values,
            features=result.feature_values,
            feature_names=names,
            max_display=display_count,
            plot_type="dot",
            show=False,
            plot_size=None,
        )

        figure = plt.gcf()

        plt.title(
            "Global SHAP Summary — Customer Churn",
            fontsize=15,
            pad=18,
        )

        plt.xlabel(
            "SHAP contribution to churn log-odds"
        )

        figure.savefig(
            path,
            dpi=180,
            bbox_inches="tight",
            facecolor="white",
        )

        verify_png(path)

    except BaseException:

        path.unlink(missing_ok=True)
        raise

    finally:

        if figure is not None:
            plt.close(figure)

    logger.info(
        "SHAP summary plot saved: %s",
        path,
    )

    return path


def plot_shap_importance(
    result: ShapExplanationResult,
    path: Path,
    max_display: int | None = None,
) -> Path:
    """Generate a ranked mean absolute SHAP importance plot."""

    importance = calculate_global_importance(
        result
    )

    display_count = get_max_display(
        len(result.feature_names),
        max_display,
    )

    top = importance.head(
        display_count
    ).iloc[::-1]

    names = get_display_names(
        tuple(top["feature"])
    )

    path = validate_plot_path(path)

    figure = None

    try:

        figure, axis = plt.subplots(
            figsize=(12, 9)
        )

        bars = axis.barh(
            names,
            top["mean_absolute_shap"],
            color="#2563EB",
            alpha=0.9,
        )

        axis.bar_label(
            bars,
            fmt="%.4f",
            padding=4,
            fontsize=8,
        )

        axis.set_title(
            "Global SHAP Feature Importance",
            fontsize=15,
            pad=18,
        )

        axis.set_xlabel(
            "Mean absolute SHAP value (log-odds)"
        )

        axis.set_ylabel("Feature")

        axis.grid(
            axis="x",
            alpha=0.2,
        )

        axis.set_axisbelow(True)

        axis.margins(x=0.15)

        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

        figure.tight_layout()

        figure.savefig(
            path,
            dpi=180,
            bbox_inches="tight",
            facecolor="white",
        )

        verify_png(path)

    except BaseException:

        path.unlink(missing_ok=True)
        raise

    finally:

        if figure is not None:
            plt.close(figure)

    logger.info(
        "SHAP importance plot saved: %s",
        path,
    )

    return path