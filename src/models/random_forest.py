"""Random Forest classifier for customer churn prediction."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.models.preprocessing import build_preprocessor
from src.utils.config import load_config


def build_random_forest() -> Pipeline:
    """Create a configurable Random Forest pipeline."""

    config = load_config()

    settings = config["modeling"]["random_forest"]

    model = RandomForestClassifier(
        n_estimators=settings["n_estimators"],
        max_depth=settings["max_depth"],
        min_samples_split=settings["min_samples_split"],
        min_samples_leaf=settings["min_samples_leaf"],
        max_features=settings["max_features"],
        class_weight=settings["class_weight"],
        n_jobs=settings["n_jobs"],
        random_state=config["project"]["random_seed"],
    )

    return Pipeline(
        steps=[
            (
                "preprocessing",
                build_preprocessor(scale_numeric=False),
            ),
            ("model", model),
        ]
    )