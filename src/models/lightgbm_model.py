"""LightGBM classifier for customer churn prediction."""

from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

from src.models.preprocessing import build_preprocessor
from src.utils.config import load_config


def build_lightgbm() -> Pipeline:
    """Create a configurable LightGBM classification pipeline."""

    config = load_config()

    settings = config["modeling"]["lightgbm"]

    preprocessor = build_preprocessor(
        scale_numeric=False
    )

    # Preserve feature names during training and prediction.
    preprocessor.set_output(transform="pandas")

    model = LGBMClassifier(
        n_estimators=settings["n_estimators"],
        learning_rate=settings["learning_rate"],
        max_depth=settings["max_depth"],
        num_leaves=settings["num_leaves"],
        min_child_samples=settings["min_child_samples"],
        subsample=settings["subsample"],
        subsample_freq=settings["subsample_freq"],
        colsample_bytree=settings["colsample_bytree"],
        reg_alpha=settings["reg_alpha"],
        reg_lambda=settings["reg_lambda"],
        class_weight=settings["class_weight"],
        objective=settings["objective"],
        verbosity=settings["verbosity"],
        n_jobs=settings["n_jobs"],
        random_state=config["project"]["random_seed"],
    )

    return Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            ("model", model),
        ]
    )