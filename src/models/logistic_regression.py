"""Logistic Regression baseline for churn prediction."""

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.models.preprocessing import build_preprocessor
from src.utils.config import load_config


def build_logistic_regression() -> Pipeline:
    """Create a complete Logistic Regression pipeline."""

    config = load_config()

    settings = config["modeling"]["logistic_regression"]

    model = LogisticRegression(
        C=settings["C"],
        penalty=settings["penalty"],
        solver=settings["solver"],
        max_iter=settings["max_iter"],
        class_weight=settings["class_weight"],
        random_state=config["project"]["random_seed"],
    )

    return Pipeline(
        steps=[
            (
                "preprocessing",
                build_preprocessor(scale_numeric=True),
            ),
            ("model", model),
        ]
    )