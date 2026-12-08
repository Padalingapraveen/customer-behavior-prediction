"""Configurable ensemble regression for future customer value."""

from sklearn.ensemble import (
    ExtraTreesRegressor,
    RandomForestRegressor,
)
from sklearn.pipeline import Pipeline

from src.models.preprocessing import build_preprocessor
from src.utils.config import load_config


def build_clv_regressor() -> Pipeline:
    """Create a configurable CLV regression pipeline."""

    config = load_config()

    settings = config["modeling"]["clv_regression"]

    algorithm = settings["algorithm"]

    estimators = {
        "random_forest": RandomForestRegressor,
        "extra_trees": ExtraTreesRegressor,
    }

    if algorithm not in estimators:
        raise ValueError(
            f"Unsupported CLV regression algorithm: {algorithm}"
        )

    estimator = estimators[algorithm]

    model = estimator(
        n_estimators=settings["n_estimators"],
        max_depth=settings["max_depth"],
        min_samples_split=settings["min_samples_split"],
        min_samples_leaf=settings["min_samples_leaf"],
        max_features=settings["max_features"],
        bootstrap=settings["bootstrap"],
        n_jobs=settings["n_jobs"],
        random_state=config["project"]["random_seed"],
    )

    return Pipeline(
        steps=[
            (
                "preprocessing",
                build_preprocessor(
                    scale_numeric=False
                ),
            ),
            ("model", model),
        ]
    )