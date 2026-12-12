from scipy.stats import loguniform, randint, uniform
from xgboost import XGBClassifier

from src.classification.config import SEED

KEY = "xgboost"
NAME = "XGBoost"
SCALE = False


def make_model(**params):
    base = {"random_state": SEED, "n_jobs": -1, "eval_metric": "logloss",
            "tree_method": "hist"}
    base.update(params)
    return XGBClassifier(**base)


CONFIGS = {
    "baseline": {},

    "tuned_1": {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 6},

    "tuned_2": {"n_estimators": 600, "learning_rate": 0.05, "max_depth": 8,
                "subsample": 0.8, "colsample_bytree": 0.8, "scale_pos_weight": 1.9},
}

SEARCH_SPACE = {
    "n_estimators": randint(200, 900),
    "learning_rate": loguniform(0.01, 0.3),
    "max_depth": randint(3, 11),
    "subsample": uniform(0.6, 0.4),
    "colsample_bytree": uniform(0.5, 0.5),
    "min_child_weight": randint(1, 10),
    "scale_pos_weight": [1.0, 1.5, 1.9],
}
N_ITER = 25