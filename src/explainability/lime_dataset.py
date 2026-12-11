"""Prepare compact, reversible feature representations for LIME."""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.interim_loader import load_interim_dataset
from src.explainability.shap_dataset import (
    ShapPreparedData,
    load_selected_model,
    prepare_shap_data,
)
from src.explainability.shap_pipeline import (
    get_shap_protected_paths,
)
from src.models.dataset import load_model_dataset
from src.models.ensemble_pipeline import verify_split_manifest
from src.models.evaluation_pipeline import (
    calculate_file_hashes,
    verify_file_integrity,
)
from src.models.preprocessing import (
    attach_customer_country,
    get_model_inputs,
)
from src.models.splitter import split_dataset
from src.utils.config import get_project_path, load_config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LimeFeatureSchema:
    """Describe the reversible compact feature representation."""

    feature_names: tuple[str, ...]
    numeric_features: tuple[str, ...]
    country_features: tuple[str, ...]

    @property
    def compact_feature_names(self) -> tuple[str, ...]:
        """Return ordered compact feature names."""

        return self.numeric_features + ("country",)

    @property
    def country_index(self) -> int:
        """Return the categorical country feature position."""

        return len(self.numeric_features)

    @property
    def country_names(self) -> tuple[str, ...]:
        """Return country labels indexed by categorical code."""

        return ("Unknown country",) + tuple(
            name.removeprefix("country__country_")
            for name in self.country_features
        )


@dataclass
class LimePreparedData:
    """Hold fitted model data and compact LIME reference matrices."""

    shap_data: ShapPreparedData
    schema: LimeFeatureSchema
    training_customer_ids: tuple[int, ...]
    training_reference: np.ndarray
    validation_features: np.ndarray

    def predict_proba(
        self,
        samples: np.ndarray,
    ) -> np.ndarray:
        """Decode compact samples and return class probabilities."""

        restored = decode_compact_features(
            samples,
            self.schema,
        )

        probabilities = np.asarray(
            self.shap_data.classifier.predict_proba(restored),
            dtype=np.float64,
        )

        expected_shape = (len(restored), 2)

        if probabilities.shape != expected_shape:
            raise ValueError("Unexpected probability output shape")

        if not np.isfinite(probabilities).all():
            raise ValueError("Non-finite model probabilities")

        if (
            (probabilities < 0).any()
            or (probabilities > 1).any()
        ):
            raise ValueError("Invalid probability range")

        if not np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-10,
            rtol=0.0,
        ):
            raise ValueError("Class probabilities do not sum to one")

        return probabilities


def build_lime_schema(
    feature_names: tuple[str, ...],
) -> LimeFeatureSchema:
    """Build a compact schema from fitted model feature names."""

    if not feature_names:
        raise ValueError("Feature names cannot be empty")

    if any(
        not isinstance(name, str) or not name.strip()
        for name in feature_names
    ):
        raise ValueError("Invalid feature name")

    if len(set(feature_names)) != len(feature_names):
        raise ValueError("Duplicate feature names")

    numeric_features = tuple(
        name
        for name in feature_names
        if name.startswith("numeric__")
    )

    country_features = tuple(
        name
        for name in feature_names
        if name.startswith("country__country_")
    )

    if not numeric_features:
        raise ValueError("Numeric features are required")

    if not country_features:
        raise ValueError("Country features are required")

    if (
        len(numeric_features) + len(country_features)
        != len(feature_names)
    ):
        raise ValueError("Unsupported feature group")

    if any(
        not name.removeprefix("country__country_").strip()
        for name in country_features
    ):
        raise ValueError("Empty country label")

    return LimeFeatureSchema(
        feature_names=tuple(feature_names),
        numeric_features=numeric_features,
        country_features=country_features,
    )


def encode_compact_features(
    frame: pd.DataFrame,
    schema: LimeFeatureSchema,
) -> np.ndarray:
    """Convert model features into numeric and categorical columns."""

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")

    if frame.empty:
        raise ValueError("Feature data cannot be empty")

    if tuple(frame.columns) != schema.feature_names:
        raise ValueError("Feature names or ordering mismatch")

    numeric_values = frame[
        list(schema.numeric_features)
    ].to_numpy(dtype=np.float64)

    country_values = frame[
        list(schema.country_features)
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(numeric_values).all():
        raise ValueError("Non-finite numeric features")

    if not np.isin(
        country_values,
        [0.0, 1.0],
    ).all():
        raise ValueError("Country indicators must be binary")

    row_sums = country_values.sum(axis=1)

    if not np.isin(row_sums, [0.0, 1.0]).all():
        raise ValueError("Multiple active country indicators")

    # Code zero represents an unseen or unknown country.
    # Known countries receive codes from one to N.
    country_codes = np.where(
        row_sums == 0,
        0,
        np.argmax(country_values, axis=1) + 1,
    )

    return np.column_stack(
        (numeric_values, country_codes)
    ).astype(np.float64)


def decode_compact_features(
    samples: np.ndarray,
    schema: LimeFeatureSchema,
) -> pd.DataFrame:
    """Reconstruct the exact fitted model feature representation."""

    values = np.asarray(
        samples,
        dtype=np.float64,
    )

    if values.ndim != 2:
        raise ValueError("Expected a two-dimensional feature matrix")

    if values.shape[0] == 0:
        raise ValueError("Feature matrix cannot be empty")

    if values.shape[1] != len(
        schema.compact_feature_names
    ):
        raise ValueError("Compact feature count mismatch")

    if not np.isfinite(values).all():
        raise ValueError("Non-finite compact features")

    numeric_values = values[:, :schema.country_index]
    country_values = values[:, schema.country_index]

    if not np.equal(
        country_values,
        np.floor(country_values),
    ).all():
        raise ValueError("Country codes must be integers")

    if (
        (country_values < 0).any()
        or (
            country_values > len(schema.country_features)
        ).any()
    ):
        raise ValueError("Country code outside valid range")

    country_codes = country_values.astype(np.int64)

    one_hot = np.zeros(
        (len(values), len(schema.country_features)),
        dtype=np.float64,
    )

    known_rows = np.flatnonzero(country_codes > 0)

    one_hot[
        known_rows,
        country_codes[known_rows] - 1,
    ] = 1.0

    restored = pd.DataFrame(
        np.column_stack((numeric_values, one_hot)),
        columns=(
            schema.numeric_features
            + schema.country_features
        ),
    )

    return restored.loc[:, list(schema.feature_names)]


def verify_feature_roundtrip(
    original: pd.DataFrame,
    compact: np.ndarray,
    schema: LimeFeatureSchema,
) -> None:
    """Verify that compact conversion preserves every feature value."""

    restored = decode_compact_features(
        compact,
        schema,
    )

    if tuple(restored.columns) != tuple(original.columns):
        raise ValueError("Restored feature ordering mismatch")

    if not np.array_equal(
        original.to_numpy(dtype=np.float64),
        restored.to_numpy(dtype=np.float64),
    ):
        raise ValueError("Feature round-trip mismatch")


def prepare_lime_data(
    shap_data: ShapPreparedData,
    transformed_train: pd.DataFrame,
    training_customer_ids: tuple[int, ...],
) -> LimePreparedData:
    """Prepare aligned training and validation explanation inputs."""

    if len(training_customer_ids) != len(transformed_train):
        raise ValueError("Training customer count mismatch")

    if len(set(training_customer_ids)) != len(
        training_customer_ids
    ):
        raise ValueError("Duplicate training customers")

    if len(set(shap_data.customer_ids)) != len(
        shap_data.customer_ids
    ):
        raise ValueError("Duplicate validation customers")

    if len(shap_data.customer_ids) != len(
        shap_data.transformed_features
    ):
        raise ValueError("Validation customer count mismatch")

    if not set(training_customer_ids).isdisjoint(
        shap_data.customer_ids
    ):
        raise ValueError("Training and validation customer overlap")

    if not np.array_equal(
        shap_data.classifier.classes_,
        [0, 1],
    ):
        raise ValueError("Unexpected classifier classes")

    schema = build_lime_schema(
        shap_data.feature_names
    )

    training_reference = encode_compact_features(
        transformed_train,
        schema,
    )

    validation_features = encode_compact_features(
        shap_data.transformed_features,
        schema,
    )

    verify_feature_roundtrip(
        transformed_train,
        training_reference,
        schema,
    )

    verify_feature_roundtrip(
        shap_data.transformed_features,
        validation_features,
        schema,
    )

    prepared = LimePreparedData(
        shap_data=shap_data,
        schema=schema,
        training_customer_ids=training_customer_ids,
        training_reference=training_reference,
        validation_features=validation_features,
    )

    probabilities = prepared.predict_proba(
        validation_features
    )

    if not np.allclose(
        probabilities[:, 1],
        shap_data.probabilities,
        atol=1e-12,
        rtol=0.0,
    ):
        raise ValueError("Compact prediction mismatch")

    return prepared


def load_lime_prepared_data() -> LimePreparedData:
    """Load the fitted model and prepare train-only LIME references."""

    config = load_config()

    settings = config["explainability"]["lime"]

    if settings["reference_partition"] != "train":
        raise ValueError("LIME reference must use training data")

    if settings["evaluation_partition"] != "validation":
        raise ValueError("LIME evaluation must use validation data")

    if settings["positive_class"] != 1:
        raise ValueError("Unsupported positive class")

    artifact_root = get_project_path(
        config["paths"]["model_artifacts"]
    )

    protected_paths = get_shap_protected_paths()

    protected_hashes = calculate_file_hashes(
        protected_paths
    )

    try:
        pipeline, selected = load_selected_model(
            artifact_root
        )

        dataset = load_model_dataset()

        transactions = load_interim_dataset(
            "customer_transactions"
        )

        dataset = attach_customer_country(
            dataset,
            transactions,
        )

        splits = split_dataset(dataset)

        verify_split_manifest(splits)

        train = splits["train"].copy()
        validation = splits["validation"].copy()

        shap_data = prepare_shap_data(
            pipeline,
            selected,
            validation,
        )

        X_train, _ = get_model_inputs(train)

        preprocessor = pipeline.named_steps[
            "preprocessing"
        ]

        transformed_train = preprocessor.transform(
            X_train
        )

        if not isinstance(
            transformed_train,
            pd.DataFrame,
        ):
            raise TypeError(
                "Expected transformed training DataFrame"
            )

        if not transformed_train.index.equals(
            X_train.index
        ):
            raise ValueError("Training feature index mismatch")

        if not X_train.index.equals(train.index):
            raise ValueError("Training customer index mismatch")

        customer_ids = tuple(
            int(value)
            for value in train["customer_id"]
        )

        prepared = prepare_lime_data(
            shap_data,
            transformed_train,
            customer_ids,
        )

        logger.info(
            "Prepared LIME reference: train=%s validation=%s",
            prepared.training_reference.shape,
            prepared.validation_features.shape,
        )

        return prepared

    finally:
        verify_file_integrity(protected_hashes)
