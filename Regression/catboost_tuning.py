"""
Tune each growth policy in its own terminal:
       python catboost_tuning.py --mode tune --policy SymmetricTree --n-jobs 3
       python catboost_tuning.py --mode tune --policy Depthwise     --n-jobs 3
       python catboost_tuning.py --mode tune --policy Lossguide     --n-jobs 3

Requirements:
    pip install catboost optuna pandas numpy scikit-learn

"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

# Project configuration

DATA_DIR = Path(r"C:\Users\malak\Downloads\cleaned")
VARIANT = "combo_country10_segment_customer"
TARGET = "ADR"
GROUP_COLUMN = "GroupID"
ID_COLUMNS = {"RowID", GROUP_COLUMN, TARGET, "SampleWeight"}
SEED = 42
N_SPLITS = 5
EARLY_STOP_FRACTION = 0.15
EARLY_STOPPING_ROUNDS = 100
MAX_ITERATIONS = 12000
N_TRIALS = 50
POLICIES = ("SymmetricTree", "Depthwise", "Lossguide")

# Search ranges that depend on the growth policy.
DEPTH_RANGE = {
    "SymmetricTree": (4, 12),
    "Depthwise": (4, 14),
    "Lossguide": (4, 16),
}
MAX_LEAVES_RANGE = (8, 64)

# Data loading and feature preparation

def load_variant(data_dir: Path) -> tuple[pd.DataFrame, pd.Series, pd.Series, list[str]]:
    path = data_dir / f"{VARIANT}_train.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find: {path}\n"
            "Check DATA_DIR or pass --data-dir with the directory containing "
            f"{VARIANT}_train.csv."
        )
    df = pd.read_csv(path, low_memory=False)
    required = {TARGET, GROUP_COLUMN}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {sorted(missing)}")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    valid = df[TARGET].notna() & df[GROUP_COLUMN].notna()
    df = df.loc[valid].reset_index(drop=True)
    y = df[TARGET].astype(float)
    groups = df[GROUP_COLUMN]
    feature_columns = [c for c in df.columns if c not in ID_COLUMNS]
    if not feature_columns:
        raise ValueError(f"No model features found in {path.name}")
    X = df[feature_columns].copy()
    cat_columns = X.select_dtypes(
        include=["object", "string", "category", "bool"]
    ).columns.tolist()
    print(f"\nLoaded variant: {VARIANT}")
    print(f"Training rows: {len(X):,}")
    print(f"Features: {X.shape[1]} (categorical: {len(cat_columns)})")
    print(f"Groups: {groups.nunique():,}")
    return X, y, groups, cat_columns

def prepare_categorical(X: pd.DataFrame, cat_columns: list[str]) -> pd.DataFrame:
    X = X.copy()
    for column in cat_columns:
        X[column] = X[column].fillna("__MISSING__").astype(str)
    return X

def duplicate_sample_weights(X_fit: pd.DataFrame) -> np.ndarray:
    """1 / sqrt(duplicate count) inside the actual fitting subset only."""
    row_hashes = pd.util.hash_pandas_object(X_fit, index=False)
    counts = row_hashes.map(row_hashes.value_counts()).to_numpy(dtype=float)
    return 1.0 / np.sqrt(counts)

def apply_zero_rule(predictions: np.ndarray, X: pd.DataFrame) -> np.ndarray:
    predictions = np.maximum(predictions, 0.0)
    zero_rule = np.zeros(len(X), dtype=bool)
    if "TotalNights" in X.columns:
        nights = pd.to_numeric(X["TotalNights"], errors="coerce").fillna(-1)
        zero_rule |= nights.to_numpy() == 0
    elif {"StaysInWeekendNights", "StaysInWeekNights"}.issubset(X.columns):
        nights = (
            pd.to_numeric(X["StaysInWeekendNights"], errors="coerce").fillna(0)
            + pd.to_numeric(X["StaysInWeekNights"], errors="coerce").fillna(0)
        )
        zero_rule |= nights.to_numpy() == 0
    if "ReservedRoomType" in X.columns:
        zero_rule |= X["ReservedRoomType"].astype(str).to_numpy() == "P"
    final = predictions.copy()
    final[zero_rule] = 0.0
    return final

def split_outer_training_fold(
    outer_train_indices: np.ndarray,
    groups: pd.Series,
    fold_number: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Group-disjoint fitting / early-stopping split inside the outer train fold."""
    outer_groups = groups.iloc[outer_train_indices]
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=EARLY_STOP_FRACTION,
        random_state=SEED + fold_number,
    )
    fit_local, early_local = next(
        splitter.split(np.zeros(len(outer_train_indices)), groups=outer_groups)
    )
    return outer_train_indices[fit_local], outer_train_indices[early_local]

# CatBoost model and cross-validation

def build_model(params: dict[str, Any], loss: str, n_jobs: int) -> CatBoostRegressor:
    model_params = dict(params)
    model_params.update({
        "loss_function": "MAE",
        "eval_metric": "MAE",
        "iterations": MAX_ITERATIONS,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "use_best_model": True,
        "random_seed": SEED,
        "thread_count": n_jobs,
        "verbose": False,
        "allow_writing_files": False,
    })
    return CatBoostRegressor(**model_params)


def run_one_fold(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    cat_columns: list[str],
    outer_train_indices: np.ndarray,
    outer_valid_indices: np.ndarray,
    fold_number: int,
    params: dict[str, Any],
    loss: str,
    n_jobs: int,
    use_zero_rule: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    fit_indices, early_indices = split_outer_training_fold(
        outer_train_indices, groups, fold_number
    )
    X_fit_raw = X.iloc[fit_indices]
    X_valid_raw = X.iloc[outer_valid_indices]
    sample_weights = duplicate_sample_weights(X_fit_raw)
    X_fit = prepare_categorical(X_fit_raw, cat_columns)
    X_early = prepare_categorical(X.iloc[early_indices], cat_columns)
    X_valid = prepare_categorical(X_valid_raw, cat_columns)
    y_fit = y.iloc[fit_indices]
    y_early = y.iloc[early_indices]
    y_valid = y.iloc[outer_valid_indices]

    model = build_model(params, loss, n_jobs)
    model.fit(
        X_fit,
        y_fit,
        cat_features=cat_columns,
        sample_weight=sample_weights,
        eval_set=(X_early, y_early),
    )
    raw_predictions = model.predict(X_valid)
    if use_zero_rule:
        final_predictions = apply_zero_rule(raw_predictions, X_valid)
    else:
        final_predictions = raw_predictions
    metrics = {
        "mae": float(mean_absolute_error(y_valid, final_predictions)),
        "raw_mae": float(mean_absolute_error(y_valid, raw_predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_valid, final_predictions))),
        "r2": float(r2_score(y_valid, final_predictions)),
        "best_iteration": float(model.get_best_iteration() + 1),
    }
    return y_valid.to_numpy(), raw_predictions, final_predictions, metrics


def cross_validate(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    cat_columns: list[str],
    params: dict[str, Any],
    loss: str,
    n_jobs: int,
    use_zero_rule: bool,
    trial: optuna.Trial | None = None,
) -> dict[str, Any]:
    splitter = GroupKFold(n_splits=N_SPLITS)
    all_actual, all_raw, all_final = [], [], []
    fold_metrics = []
    for fold_number, (train_idx, valid_idx) in enumerate(
        splitter.split(X, y, groups), start=1
    ):
        actual, raw, final, metrics = run_one_fold(
            X=X, y=y, groups=groups, cat_columns=cat_columns,
            outer_train_indices=train_idx, outer_valid_indices=valid_idx,
            fold_number=fold_number, params=params, loss=loss,
            n_jobs=n_jobs, use_zero_rule=use_zero_rule,
        )
        all_actual.extend(actual.tolist())
        all_raw.extend(raw.tolist())
        all_final.extend(final.tolist())
        fold_metrics.append(metrics)
        running_mean_mae = float(np.mean([m["mae"] for m in fold_metrics]))
        if trial is not None:
            trial.report(running_mean_mae, step=fold_number)
            if trial.should_prune():
                raise optuna.TrialPruned()
        print(
            f"  Fold {fold_number}/{N_SPLITS} | "
            f"MAE={metrics['mae']:.5f} | raw MAE={metrics['raw_mae']:.5f} | "
            f"RMSE={metrics['rmse']:.5f} | R2={metrics['r2']:.5f} | "
            f"iters={int(metrics['best_iteration'])}"
        )
    fold_maes = [m["mae"] for m in fold_metrics]
    return {
        "oof_mae": float(mean_absolute_error(all_actual, all_final)),
        "oof_raw_mae": float(mean_absolute_error(all_actual, all_raw)),
        "oof_rmse": float(np.sqrt(mean_squared_error(all_actual, all_final))),
        "oof_r2": float(r2_score(all_actual, all_final)),
        "mean_fold_mae": float(np.mean(fold_maes)),
        "mean_fold_raw_mae": float(np.mean([m["raw_mae"] for m in fold_metrics])),
        "std_fold_mae": float(np.std(fold_maes, ddof=1)),
        "mean_best_iteration": float(np.mean([m["best_iteration"] for m in fold_metrics])),
        "fold_maes": fold_maes,
    }


# Optuna search

def suggest_parameters(
    trial: optuna.Trial, growth_policy: str, loss: str
) -> dict[str, Any]:
    depth_low, depth_high = DEPTH_RANGE[growth_policy]
    params: dict[str, Any] = {
        "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
        "depth": trial.suggest_int("depth", depth_low, depth_high),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 100.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 0.1, 10.0, log=True),
        "border_count": trial.suggest_categorical("border_count", [64, 128, 254]),
        "rsm": trial.suggest_float("rsm", 0.6, 1.0),
        "one_hot_max_size": trial.suggest_categorical("one_hot_max_size", [2, 10, 25]),
        "max_ctr_complexity": trial.suggest_categorical("max_ctr_complexity", [1, 2, 4]),
        "grow_policy": growth_policy,
    }
    bootstrap = trial.suggest_categorical("bootstrap_type",["Bayesian", "Bernoulli", "MVS", "No"])
    params["bootstrap_type"] = bootstrap
    if bootstrap == "Bayesian":
        params["bagging_temperature"] = trial.suggest_float(
            "bagging_temperature",
            0.0,
            10.0
        )
    elif bootstrap in ("Bernoulli", "MVS"):
        params["subsample"] = trial.suggest_float(
            "subsample",
            0.6,
            1.0
        )
    # For MVS, mvs_reg remains at CatBoost's default.
    # For No, no additional bootstrap parameter is required.
    if growth_policy in ("Depthwise", "Lossguide"):
        params["min_data_in_leaf"] = trial.suggest_int("min_data_in_leaf", 1, 50, log=True)
    if growth_policy == "Lossguide":
        params["max_leaves"] = trial.suggest_int(
            "max_leaves", MAX_LEAVES_RANGE[0], MAX_LEAVES_RANGE[1], log=True
        )
    if loss == "Huber":
        params["huber_delta"] = trial.suggest_float("huber_delta", 2.0, 100.0, log=True)
    return params


def export_trials(study: optuna.Study, output_path: Path) -> None:
    trials_df = study.trials_dataframe(
        attrs=("number", "value", "params", "user_attrs", "state", "duration")
    )
    trials_df.to_csv(output_path, index=False)

def tune_policy(
    growth_policy: str,
    data_dir: Path,
    results_dir: Path,
    n_jobs: int,
    n_trials: int,
    use_zero_rule: bool,
) -> None:
    loss = "MAE"
    X, y, groups, cat_columns = load_variant(data_dir)
    policy_dir = results_dir / VARIANT / growth_policy
    policy_dir.mkdir(parents=True, exist_ok=True)
    database_path = (policy_dir / "optuna_study.db").resolve()
    storage = f"sqlite:///{database_path.as_posix()}"
    study_name = f"{VARIANT}_catboost_{loss}_{growth_policy}"
    sampler = optuna.samplers.TPESampler(seed=SEED)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=2)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )

    def objective_function(trial: optuna.Trial) -> float:
        params = suggest_parameters(trial, growth_policy, loss)
        print(f"\n[{growth_policy}] Trial {trial.number}: {params}")
        metrics = cross_validate(
            X=X, y=y, groups=groups, cat_columns=cat_columns,
            params=params, loss=loss, n_jobs=n_jobs,
            use_zero_rule=use_zero_rule, trial=trial,
        )
        trial.set_user_attr("oof_mae", metrics["oof_mae"])
        trial.set_user_attr("oof_raw_mae", metrics["oof_raw_mae"])
        trial.set_user_attr("mean_fold_raw_mae", metrics["mean_fold_raw_mae"])
        trial.set_user_attr("oof_rmse", metrics["oof_rmse"])
        trial.set_user_attr("oof_r2", metrics["oof_r2"])
        trial.set_user_attr("std_fold_mae", metrics["std_fold_mae"])
        trial.set_user_attr("mean_best_iteration", metrics["mean_best_iteration"])
        return metrics["mean_fold_mae"]

    def save_progress(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        export_trials(study, policy_dir / "trials.csv")

    existing_trials = len(study.trials)
    remaining_trials = max(0, n_trials - existing_trials)
    print(f"\n{'=' * 78}")
    print(f"Variant: {VARIANT}")
    print(f"Growth policy: {growth_policy}")
    print(f"Loss: {loss}")
    print(f"Existing trials in study: {existing_trials}")
    print(f"New trials to run: {remaining_trials}")
    print(f"Study database: {database_path}")
    print(f"{'=' * 78}")
    if remaining_trials:
        study.optimize(
            objective_function,
            n_trials=remaining_trials,
            n_jobs=1,
            callbacks=[save_progress],
            gc_after_trial=True,
            show_progress_bar=True,
        )
    export_trials(study, policy_dir / "trials.csv")
    completed = [
        t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
    ]
    if not completed:
        raise RuntimeError(
            f"No completed trials for {growth_policy}. Check the trial log for errors."
        )
    best_trial = study.best_trial
    result = {
        "variant": VARIANT,
        "growth_policy": growth_policy,
        "loss": loss,
        "best_value_mean_fold_mae": float(best_trial.value),
        "best_mean_fold_raw_mae": float(best_trial.user_attrs.get("mean_fold_raw_mae", float("nan"))),
        "best_oof_rmse": float(best_trial.user_attrs.get("oof_rmse", float("nan"))),
        "best_oof_r2": float(best_trial.user_attrs.get("oof_r2", float("nan"))),
        "best_params": best_trial.params,
        "best_trial_number": int(best_trial.number),
        "mean_best_iteration": float(best_trial.user_attrs.get("mean_best_iteration", float("nan"))),
        "completed_trials": len(completed),
        "total_trials_in_study": len(study.trials),
        "seed": SEED,
        "n_splits": N_SPLITS,
        "duplicate_weighting": "1 / sqrt(duplicate_count), calculated within each fitting subset",
        "validation_scoring": "unweighted",
        "zero_adr_override": use_zero_rule,
        "final_test_evaluated": False,
    }
    with open(policy_dir / "best_params.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)
    print(f"\nBest {growth_policy} result:")
    print(f"Mean fold MAE: {best_trial.value:.6f}")
    print(f"Parameters: {best_trial.params}")
    print(f"Saved to: {policy_dir}")


def summarize(results_dir: Path) -> None:
    variant_dir = results_dir / VARIANT
    rows = []
    for policy in POLICIES:
        path = variant_dir / policy / "best_params.json"
        if not path.exists():
            print(f"Missing results for {policy}: {path}")
            continue
        with open(path, "r", encoding="utf-8") as f:
            r = json.load(f)
        rows.append({
            "policy": policy,
            "loss": r["loss"],
            "mean_fold_mae": r["best_value_mean_fold_mae"],
            "raw_mae": r["best_mean_fold_raw_mae"],
            "oof_rmse": r["best_oof_rmse"],
            "oof_r2": r["best_oof_r2"],
            "mean_best_iteration": r["mean_best_iteration"],
            "completed_trials": r["completed_trials"],
        })
    if not rows:
        raise RuntimeError("No policy results found. Run --mode tune first.")
    table = pd.DataFrame(rows).sort_values("mean_fold_mae").reset_index(drop=True)
    print("\nGrowth policy comparison (lower MAE is better):")
    print(table.to_string(index=False))
    best = table.iloc[0]["policy"]
    print(f"\nBest policy: {best}")
    variant_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(variant_dir / "policy_comparison.csv", index=False)
    with open(variant_dir / "tuning_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "variant": VARIANT,
                "best_growth_policy": best,
                "policy_results": table.to_dict(orient="records"),
                "final_test_evaluated": False,
            },
            f,
            indent=4,
        )

# Command-line interface

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"Tune CatBoost for {VARIANT}, one growth policy per process."
    )
    parser.add_argument(
        "--mode",
        choices=["tune", "summarize"],
        required=True,
    )
    parser.add_argument("--policy", choices=POLICIES, help="Required when --mode tune.")

    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Defaults to <data-dir>/catboost_tuning_results.",
    )
    parser.add_argument("--n-jobs", type=int, default=4, help="CatBoost threads per process.")
    parser.add_argument(
        "--n-trials",
        type=int,
        default=N_TRIALS,
        help="Target total trials for this policy, including existing trials.",
    )
    parser.add_argument(
        "--no-zero-rule",
        action="store_true",
        help="Optimize raw MAE instead of MAE after clipping and the zero-ADR rule.",
    )
    args = parser.parse_args()
    if args.mode == "tune" and not args.policy:
        parser.error("--policy is required when --mode tune.")
    if args.n_jobs < 1:
        parser.error("--n-jobs must be at least 1.")
    if args.n_trials < 1:
        parser.error("--n-trials must be at least 1.")
    if args.results_dir is None:
        args.results_dir = args.data_dir / "catboost_tuning_results"
    return args


def main() -> None:
    optuna.logging.set_verbosity(optuna.logging.INFO)
    args = parse_args()
    use_zero_rule = not args.no_zero_rule
    print(f"Optuna version: {optuna.__version__}")
    print(f"Variant: {VARIANT}")
    print(f"Results directory: {args.results_dir}")
    print(f"Zero-ADR rule in objective: {use_zero_rule}")
    if args.mode == "tune":
        print(f"CatBoost threads per process: {args.n_jobs}")
        tune_policy(
            growth_policy=args.policy,
            data_dir=args.data_dir,
            results_dir=args.results_dir,
            n_jobs=args.n_jobs,
            n_trials=args.n_trials,
            use_zero_rule=use_zero_rule,
        )
    else:
        summarize(args.results_dir)


if __name__ == "__main__":
    main()