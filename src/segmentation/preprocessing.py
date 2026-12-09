"""Reusable numerical preprocessing for customer segmentation."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.segmentation.dataset import get_segmentation_columns
from src.utils.config import load_config


class SegmentationLogTransformer(
    TransformerMixin,
    BaseEstimator,
):
    """Apply Log1p to configured non-negative features."""

    def __init__(
        self,
        feature_columns: list[str],
        log_columns: list[str],
    ) -> None:
        self.feature_columns = feature_columns
        self.log_columns = log_columns

    def _validate_configuration(self) -> None:
        """Validate feature and transformation settings."""

        if not isinstance(self.feature_columns, list):
            raise ValueError(
                "Feature columns must be a list"
            )

        if not self.feature_columns:
            raise ValueError(
                "Feature columns cannot be empty"
            )

        if not all(
            isinstance(column, str)
            for column in self.feature_columns
        ):
            raise ValueError(
                "Feature names must be strings"
            )

        if len(self.feature_columns) != len(
            set(self.feature_columns)
        ):
            raise ValueError(
                "Duplicate feature columns"
            )

        if not isinstance(self.log_columns, list):
            raise ValueError(
                "Log columns must be a list"
            )

        if not all(
            isinstance(column, str)
            for column in self.log_columns
        ):
            raise ValueError(
                "Log column names must be strings"
            )

        if len(self.log_columns) != len(
            set(self.log_columns)
        ):
            raise ValueError(
                "Duplicate log columns"
            )

        invalid = (
            set(self.log_columns)
            - set(self.feature_columns)
        )

        if invalid:
            raise ValueError(
                f"Invalid log columns: {sorted(invalid)}"
            )

    @staticmethod
    def _validate_input(
        X: pd.DataFrame,
        feature_columns: list[str],
        log_columns: list[str],
    ) -> pd.DataFrame:
        """Validate and copy numerical clustering inputs."""

        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "Expected a pandas DataFrame"
            )

        if X.empty:
            raise ValueError(
                "Segmentation input is empty"
            )

        if X.columns.duplicated().any():
            raise ValueError(
                "Duplicate input columns"
            )

        if list(X.columns) != feature_columns:
            raise ValueError(
                "Segmentation input columns do not match"
            )

        result = X.apply(
            pd.to_numeric,
            errors="raise",
        ).astype(float)

        if not np.isfinite(
            result.to_numpy()
        ).all():
            raise ValueError(
                "Segmentation input contains non-finite values"
            )

        for column in log_columns:
            if result[column].lt(0).any():
                raise ValueError(
                    f"Negative values in log column: {column}"
                )

        return result.copy()

    def fit(
        self,
        X: pd.DataFrame,
        y: Any = None,
    ) -> "SegmentationLogTransformer":
        """Validate input and store the fitted feature schema."""

        self._validate_configuration()

        self._validate_input(
            X,
            self.feature_columns,
            self.log_columns,
        )

        self.feature_columns_ = list(
            self.feature_columns
        )

        self.log_columns_ = list(
            self.log_columns
        )

        self.feature_names_in_ = np.asarray(
            self.feature_columns_,
            dtype=object,
        )

        self.n_features_in_ = len(
            self.feature_columns_
        )

        return self

    def transform(
        self,
        X: pd.DataFrame,
    ) -> pd.DataFrame:
        """Apply configured logarithmic transformations."""

        check_is_fitted(
            self,
            [
                "feature_columns_",
                "log_columns_",
            ],
        )

        result = self._validate_input(
            X,
            self.feature_columns_,
            self.log_columns_,
        )

        for column in self.log_columns_:
            result[column] = np.log1p(
                result[column]
            )

        return result

    def get_feature_names_out(
        self,
        input_features: Any = None,
    ) -> np.ndarray:
        """Return the fitted numerical feature names."""

        check_is_fitted(
            self,
            "feature_names_in_",
        )

        if input_features is not None:
            if list(input_features) != list(
                self.feature_names_in_
            ):
                raise ValueError(
                    "Input feature names do not match"
                )

        return self.feature_names_in_.copy()


def build_segmentation_preprocessor() -> Pipeline:
    """Build configurable logarithmic and scaling pipeline."""

    config = load_config()

    feature_columns = get_segmentation_columns()

    log_columns = config["segmentation"][
        "log_transform"
    ]

    transformer = SegmentationLogTransformer(
        feature_columns=feature_columns,
        log_columns=log_columns,
    )

    scaler = StandardScaler()

    return Pipeline(
        steps=[
            ("log_transform", transformer),
            ("scaler", scaler),
        ]
    )