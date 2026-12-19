# Trains and scores every model the same way (5 folds, F1 picks the best)

import json
import time

import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate

from src.classification.config import N_SPLITS, SEED, OUT_DIR
from src.classification.data import prepare_data, to_xy
from src.classification.preprocess import make_pipeline

# precision = when we predict a cancellation, how often we are right
# recall    = how many of the real cancellations we caught
# f1        = high only when both are good
SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}
# We choose by F1. Accuracy is misleading: always saying "not canceled" gives 70%
SELECTION_METRIC = "f1"


# Split train into 5 parts with the same cancel rate in each
def get_cv():
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)


# Train on 4 parts, check on 1, repeat 5 times, then take the average
def run_cv(pipe, X, y):
    start = time.perf_counter()
    res = cross_validate(pipe, X, y, cv=get_cv(), scoring=SCORING,
                         return_train_score=True, n_jobs=1)
    out = {}
    for m in SCORING:
        out[f"cv_{m}"] = res[f"test_{m}"].mean()
    out["cv_f1_std"] = res["test_f1"].std(ddof=1)
    out["train_f1"] = res["train_f1"].mean()          # big gap vs cv_f1 = overfitting
    out["fit_time_s"] = res["fit_time"].mean()
    out["total_time_s"] = time.perf_counter() - start
    return out


# Try random settings and return the best one. n_iter = number of tries
def run_search(pipe, search_space, X, y, n_iter):
    space = {f"model__{k}": v for k, v in search_space.items()}
    search = RandomizedSearchCV(pipe, space, n_iter=n_iter, scoring=SELECTION_METRIC,
                                cv=get_cv(), random_state=SEED, n_jobs=-1, refit=False)
    search.fit(X, y)
    best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    trials = pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score"]]
    trials = trials.sort_values("mean_test_score", ascending=False)
    return best, trials


def _clean_params(params):
    return json.dumps({k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()})


# Run the 4 versions of a model: baseline, tuned_1, tuned_2 and tuned_3
def run_model(spec, X=None, y=None):

    if X is None:
        train, _test, _params = prepare_data()
        X, y = to_xy(train)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    def record(config_name, params):
        pipe = make_pipeline(spec.make_model(**params), scale=spec.SCALE)
        scores = run_cv(pipe, X, y)
        rows.append({"model": spec.NAME, "config": config_name,
                     "params": _clean_params(params), **scores})
        print(f"  {spec.NAME:20s} {config_name:9s} F1={scores['cv_f1']:.4f} "
              f"ROC-AUC={scores['cv_roc_auc']:.4f} train-F1={scores['train_f1']:.4f} "
              f"({scores['fit_time_s']:.1f}s/fold)  {params}")

    print(f"\n=== {spec.NAME}: baseline + 3 tuned configurations ===")
    for config_name, params in spec.CONFIGS.items():      # baseline, tuned_1, tuned_2
        record(config_name, params)

    print(f"  RandomizedSearchCV: {spec.N_ITER} combinations x {N_SPLITS} folds ...")
    pipe = make_pipeline(spec.make_model(), scale=spec.SCALE)
    best, trials = run_search(pipe, spec.SEARCH_SPACE, X, y, spec.N_ITER)
    trials.to_csv(OUT_DIR / f"search_trials_{spec.KEY}.csv", index=False)
    record("tuned_3", best)

    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / f"results_{spec.KEY}.csv", index=False)
    print(f"  saved results_{spec.KEY}.csv and search_trials_{spec.KEY}.csv")
    return table
