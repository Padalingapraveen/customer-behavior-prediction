"""K-Nearest Neighbors classifier for customer churn."""

from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.models.preprocessing import build_preprocessor
from src.utils.config import load_config


def build_knn() -> Pipeline:
    """Create a configurable KNN classification pipeline."""

    config = load_config()

    settings = config["modeling"]["knn"]

    model = KNeighborsClassifier(
        n_neighbors=settings["n_neighbors"],
        weights=settings["weights"],
        algorithm=settings["algorithm"],
        metric=settings["metric"],
        p=settings["p"],
        n_jobs=settings["n_jobs"],
    )

    return Pipeline(
        steps=[
            (
                "preprocessing",
                build_preprocessor(
                    scale_numeric=True
                ),
            ),
            ("model", model),
        ]
    )