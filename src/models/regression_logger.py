"""Structured CSV experiment logging for CLV regression."""

import csv
from pathlib import Path
from typing import Any

from src.utils.config import get_project_path, load_config


REGRESSION_COLUMNS = [
    "experiment_id",
    "timestamp",
    "model_name",
    "random_seed",
    "training_customers",
    "validation_customers",
    "cv_folds",
    "cv_r2_mean",
    "cv_r2_std",
    "mae",
    "rmse",
    "r2",
    "cv_seconds",
    "training_seconds",
    "parameters",
    "artifact_path",
]


def log_regression_experiment(
    result: dict[str, Any],
) -> Path:
    """Append a regression experiment to the configured CSV log."""

    config = load_config()

    directory = get_project_path(
        config["paths"]["model_artifacts"]
    )

    filename = config["modeling"]["output"][
        "regression_experiment_log"
    ]

    path = directory / filename

    missing = [
        column
        for column in REGRESSION_COLUMNS
        if column not in result
    ]

    if missing:
        raise ValueError(
            f"Missing regression experiment fields: {missing}"
        )

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    has_header = (
        path.exists()
        and path.stat().st_size > 0
    )

    if has_header:

        with path.open(
            mode="r",
            encoding="utf-8",
            newline="",
        ) as file:

            reader = csv.reader(file)

            existing_header = next(reader, [])

        if existing_header != REGRESSION_COLUMNS:
            raise ValueError(
                "Regression experiment log schema mismatch"
            )

    with path.open(
        mode="a",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=REGRESSION_COLUMNS,
        )

        if not has_header:
            writer.writeheader()

        writer.writerow(
            {
                column: result[column]
                for column in REGRESSION_COLUMNS
            }
        )

    return path