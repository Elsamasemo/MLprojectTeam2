from sklearn.ensemble import RandomForestClassifier

from src.classification.config import SEED

KEY = "random_forest"
NAME = "Random Forest"
SCALE = False


def make_model(**params):
    base = {"random_state": SEED, "n_jobs": -1}
    base.update(params)
    return RandomForestClassifier(**base)


CONFIGS = {

    "baseline": {},

    "tuned_1": {"n_estimators": 200, "max_depth": 20, "min_samples_leaf": 3},

    "tuned_2": {"n_estimators": 300, "min_samples_leaf": 2, "class_weight": "balanced"},
}

SEARCH_SPACE = {
    "n_estimators": [200, 300, 500],
    "max_depth": [10, 15, 20, 30, None],
    "min_samples_leaf": [1, 2, 4, 8],
    "max_features": ["sqrt", "log2", 0.3, 0.5],
    "class_weight": [None, "balanced", "balanced_subsample"],
}
N_ITER = 15