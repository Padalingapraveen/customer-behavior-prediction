"""Decision Tree baseline for churn prediction."""

from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.models.preprocessing import build_preprocessor
from src.utils.config import load_config


def build_decision_tree() -> Pipeline:
    """Create a complete Decision Tree pipeline."""

    config = load_config()

    settings = config["modeling"]["decision_tree"]

    model = DecisionTreeClassifier(
        criterion=settings["criterion"],
        max_depth=settings["max_depth"],
        min_samples_split=settings["min_samples_split"],
        min_samples_leaf=settings["min_samples_leaf"],
        class_weight=settings["class_weight"],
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