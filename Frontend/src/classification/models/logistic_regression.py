# My model: Logistic Regression
# Each column gets a weight. We add them up, and the sigmoid turns the total into a probability

from scipy.stats import loguniform
from sklearn.linear_model import LogisticRegression

from src.classification.config import SEED

KEY = "logistic_regression"
NAME = "Logistic Regression"
SCALE = True


def make_model(**params):
    base = {"max_iter": 2000, "random_state": SEED}
    base.update(params)
    return LogisticRegression(**base)


# C controls the model's freedom: a smaller C means a simpler model
# balanced: missing a cancellation costs more. F1 went from 0.363 to 0.578
CONFIGS = {
    "baseline": {},
    "tuned_1": {"C": 0.1},
    "tuned_2": {"C": 1.0, "class_weight": "balanced"},
}

# What the random search can try (C from 0.001 to 100)
SEARCH_SPACE = {
    "C": loguniform(1e-3, 1e2),
    "penalty": ["l1", "l2"],
    "class_weight": [None, "balanced"],
    "solver": ["liblinear"],
}
N_ITER = 20
