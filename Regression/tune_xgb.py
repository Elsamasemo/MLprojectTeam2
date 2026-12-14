"""

1) Compare the three XGBoost objectives across BOTH selected variants:
       python tune_xgb.py --mode compare-objectives
2) Tune each variant independently (one command per terminal):
       python tune_xgb.py --mode tune --variant combo_country10_company5_segment_month
       python tune_xgb.py --mode tune --variant combo_country10_segment_customer

Requirements:
    pip install xgboost optuna pandas numpy scikit-learn

"""

from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from typing import Any
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

# Project configuration

DATA_DIR = Path(r"C:\Users\malak\Downloads\cleaned")
RESULTS_DIR = DATA_DIR / "tuning_results"
VARIANTS = [
    "combo_country10_company5_segment_month",
    "combo_country10_segment_customer",
]
TARGET = "ADR"
GROUP_COLUMN = "GroupID"
ID_COLUMNS = {"RowID", GROUP_COLUMN, TARGET, "SampleWeight"}
SEED = 42
N_SPLITS = 5
EARLY_STOP_FRACTION = 0.15
EARLY_STOPPING_ROUNDS = 100
MAX_ESTIMATORS = 8000
# Forty trials per growth policy = 80 trials per variant.
N_TRIALS_PER_POLICY = 40
OBJECTIVES = [
    "reg:squarederror",
    "reg:absoluteerror",
    "reg:pseudohubererror",
]

# Fixed configuration used only to compare objectives fairly.
# Optuna will tune the remaining hyperparameters afterward.
OBJECTIVE_COMPARISON_PARAMS = {
    "n_estimators": MAX_ESTIMATORS,
    "learning_rate": 0.03,
    "max_depth": 6,
    "min_child_weight": 1.0,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
    "gamma": 0.0,
    "max_bin": 256,
    "grow_policy": "depthwise",
}

# Data loading and feature preparation
def load_variant(variant: str, data_dir: Path) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load one prepared variant training file; never load the test file."""
    path = data_dir / f"{variant}_train.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find: {path}\n"
            "Check DATA_DIR or pass --data-dir with the directory containing "
            "the prepared <variant>_train.csv files."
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
    print(f"\nLoaded variant: {variant}")
    print(f"Training rows: {len(X):,}")
    print(f"Features: {X.shape[1]}")
    print(f"Groups: {groups.nunique():,}")
    return X, y, groups

def make_native_categorical(
    X_fit: pd.DataFrame,
    X_other: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Learn category levels from the fitting subset only.
    Categories not observed in the fitting subset become missing in other data.
    """
    X_fit = X_fit.copy()
    X_other = X_other.copy()
    categorical_columns = X_fit.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()
    for column in categorical_columns:
        levels = pd.Index(X_fit[column].dropna().unique())
        X_fit[column] = pd.Categorical(
            X_fit[column],
            categories=levels,
        )
        X_other[column] = pd.Categorical(
            X_other[column],
            categories=levels,
        )
    return X_fit, X_other

def duplicate_sample_weights(X_fit: pd.DataFrame) -> np.ndarray:
    """
    Weight duplicates within the actual fitting subset only.

    Duplicate identity uses model input features only. ADR, RowID and GroupID
    are already excluded from X, so they cannot affect duplicate counts.
    """
    row_hashes = pd.util.hash_pandas_object(X_fit, index=False)
    counts = row_hashes.map(row_hashes.value_counts()).to_numpy(dtype=float)
    return 1.0 / np.sqrt(counts)

def split_outer_training_fold(
    outer_train_indices: np.ndarray,
    groups: pd.Series,
    fold_number: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a group-disjoint fitting/early-stopping split inside the outer train fold."""
    outer_groups = groups.iloc[outer_train_indices]
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=EARLY_STOP_FRACTION,
        random_state=SEED + fold_number,
    )
    fit_local, early_local = next(
        splitter.split(
            np.zeros(len(outer_train_indices)),
            groups=outer_groups,
        )
    )
    fit_indices = outer_train_indices[fit_local]
    early_indices = outer_train_indices[early_local]
    return fit_indices, early_indices

# XGBoost model and cross-validation
def build_model(
    params: dict[str, Any],
    objective: str,
    n_jobs: int,
) -> xgb.XGBRegressor:
    model_params = {
        **params,
        "objective": objective,
        "n_estimators": MAX_ESTIMATORS,
        "tree_method": "hist",
        "enable_categorical": True,
        "eval_metric": "mae",
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "random_state": SEED,
        "n_jobs": n_jobs,
        "verbosity": 0,
    }
    if objective == "reg:pseudohubererror":
        model_params["huber_slope"] = params.get("huber_slope", 20.0)
    return xgb.XGBRegressor(**model_params)

def run_one_fold(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    outer_train_indices: np.ndarray,
    outer_valid_indices: np.ndarray,
    fold_number: int,
    params: dict[str, Any],
    objective: str,
    n_jobs: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    fit_indices, early_indices = split_outer_training_fold(
        outer_train_indices,
        groups,
        fold_number,
    )
    X_fit = X.iloc[fit_indices].copy()
    X_early = X.iloc[early_indices].copy()
    X_valid = X.iloc[outer_valid_indices].copy()
    X_fit, X_early = make_native_categorical(X_fit, X_early)
    # Apply the exact category levels learned from the fitting subset to validation.
    _, X_valid = make_native_categorical(X.iloc[fit_indices].copy(), X_valid)
    y_fit = y.iloc[fit_indices]
    y_early = y.iloc[early_indices]
    y_valid = y.iloc[outer_valid_indices]
    # Calculate duplicate weights only from the actual fitting subset.
    sample_weights = duplicate_sample_weights(X_fit)
    model = build_model(params, objective, n_jobs)
    model.fit(
        X_fit,
        y_fit,
        sample_weight=sample_weights,
        eval_set=[(X_early, y_early)],
        verbose=False,
    )
    predictions = model.predict(X_valid)
    metrics = {
        "mae": float(mean_absolute_error(y_valid, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_valid, predictions))),
        "r2": float(r2_score(y_valid, predictions)),
        "best_iteration": float(getattr(model, "best_iteration", MAX_ESTIMATORS - 1)),
    }
    return y_valid.to_numpy(), predictions, metrics

def cross_validate(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    params: dict[str, Any],
    objective: str,
    n_jobs: int,
    trial: optuna.Trial | None = None,
) -> dict[str, Any]:
    splitter = GroupKFold(n_splits=N_SPLITS)
    all_actual = []
    all_predictions = []
    fold_metrics = []
    for fold_number, (train_idx, valid_idx) in enumerate(
        splitter.split(X, y, groups),
        start=1,
    ):
        actual, predictions, metrics = run_one_fold(
            X=X,
            y=y,
            groups=groups,
            outer_train_indices=train_idx,
            outer_valid_indices=valid_idx,
            fold_number=fold_number,
            params=params,
            objective=objective,
            n_jobs=n_jobs,
        )
        all_actual.extend(actual.tolist())
        all_predictions.extend(predictions.tolist())
        fold_metrics.append(metrics)
        running_mean_mae = float(np.mean([m["mae"] for m in fold_metrics]))
        if trial is not None:
            trial.report(running_mean_mae, step=fold_number)
            if trial.should_prune():
                raise optuna.TrialPruned()
        print(
            f"  Fold {fold_number}/{N_SPLITS} | "
            f"MAE={metrics['mae']:.5f} | "
            f"RMSE={metrics['rmse']:.5f} | "
            f"R2={metrics['r2']:.5f}"
        )
    fold_maes = [m["mae"] for m in fold_metrics]
    fold_rmses = [m["rmse"] for m in fold_metrics]
    fold_r2s = [m["r2"] for m in fold_metrics]
    best_iterations = [m["best_iteration"] for m in fold_metrics]
    return {
        "oof_mae": float(mean_absolute_error(all_actual, all_predictions)),
        "oof_rmse": float(np.sqrt(mean_squared_error(all_actual, all_predictions))),
        "oof_r2": float(r2_score(all_actual, all_predictions)),
        "mean_fold_mae": float(np.mean(fold_maes)),
        "std_fold_mae": float(np.std(fold_maes, ddof=1)),
        "mean_fold_rmse": float(np.mean(fold_rmses)),
        "mean_fold_r2": float(np.mean(fold_r2s)),
        "mean_best_iteration": float(np.mean(best_iterations)),
        "fold_maes": fold_maes,
    }

# Objective comparison

def compare_objectives(data_dir: Path, results_dir: Path, n_jobs: int) -> None:
    """
    Compare all objectives on both selected variants and select one shared
    objective using the average mean-fold MAE across the two variants.
    """
    output_dir = results_dir / "objective_selection"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for variant in VARIANTS:
        X, y, groups = load_variant(variant, data_dir)
        for objective in OBJECTIVES:
            print(f"\nObjective comparison | {variant} | {objective}")
            metrics = cross_validate(
                X=X,
                y=y,
                groups=groups,
                params=OBJECTIVE_COMPARISON_PARAMS.copy(),
                objective=objective,
                n_jobs=n_jobs,
            )
            rows.append({
                "variant": variant,
                "objective": objective,
                **{k: v for k, v in metrics.items() if k != "fold_maes"},
            })
    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "objective_comparison.csv", index=False)
    objective_summary = (
        results.groupby("objective", as_index=False)
        .agg(
            average_mean_fold_mae=("mean_fold_mae", "mean"),
            average_oof_mae=("oof_mae", "mean"),
            average_oof_rmse=("oof_rmse", "mean"),
            average_oof_r2=("oof_r2", "mean"),
        )
        .sort_values("average_mean_fold_mae")
        .reset_index(drop=True)
    )
    objective_summary.to_csv(output_dir / "objective_summary.csv", index=False)
    selected_objective = str(objective_summary.iloc[0]["objective"])
    selection = {
        "selected_objective": selected_objective,
        "selection_metric": "average_mean_fold_mae_across_both_variants",
        "seed": SEED,
        "n_splits": N_SPLITS,
        "variants": VARIANTS,
        "objective_summary": objective_summary.to_dict(orient="records"),
    }
    with open(output_dir / "selected_objective.json", "w", encoding="utf-8") as f:
        json.dump(selection, f, indent=4)
    print("\nObjective comparison summary:")
    print(objective_summary.to_string(index=False))
    print(f"\nSelected shared objective: {selected_objective}")
    print(f"Saved objective-selection results to: {output_dir}")

# Optuna search

def suggest_parameters(
    trial: optuna.Trial,
    growth_policy: str,
    objective: str,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.01, 0.15, log=True
        ),
        "min_child_weight": trial.suggest_float(
            "min_child_weight", 1.0, 30.0, log=True
        ),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", 0.6, 1.0
        ),
        "reg_lambda": trial.suggest_float(
            "reg_lambda", 0.1, 100.0, log=True
        ),
        "reg_alpha": trial.suggest_float(
            "reg_alpha", 0.0001, 20.0, log=True
        ),
        "gamma": trial.suggest_float("gamma", 0.0, 10.0),
        "max_bin": trial.suggest_categorical(
            "max_bin", [128, 256, 384, 512]
        ),
        "grow_policy": growth_policy,
    }
    if growth_policy == "depthwise":
        params["max_depth"] = trial.suggest_int("max_depth", 3, 20)
    elif growth_policy == "lossguide":
        # max_depth=0 removes the depth limit; max_leaves controls complexity.
        params["max_depth"] = 0
        params["max_leaves"] = trial.suggest_int(
            "max_leaves", 16, 256, log=True
        )
    else:
        raise ValueError(f"Unsupported growth policy: {growth_policy}")
    if objective == "reg:pseudohubererror":
        params["huber_slope"] = trial.suggest_float(
            "huber_slope", 2.0, 100.0, log=True
        )
    return params

def export_trials(study: optuna.Study, output_path: Path) -> None:
    trials_df = study.trials_dataframe(
        attrs=("number", "value", "params", "state", "duration")
    )
    trials_df.to_csv(output_path, index=False)

def tune_one_policy(
    variant: str,
    growth_policy: str,
    objective: str,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    variant_output_dir: Path,
    n_jobs: int,
    n_trials: int,
) -> dict[str, Any]:
    policy_dir = variant_output_dir / growth_policy
    policy_dir.mkdir(parents=True, exist_ok=True)
    database_path = (variant_output_dir / "optuna_studies.db").resolve()
    storage = f"sqlite:///{database_path.as_posix()}"
    objective_name = objective.replace(":", "_")
    study_name = f"{variant}_{objective_name}_{growth_policy}"
    sampler = optuna.samplers.TPESampler(seed=SEED)
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=8,
        n_warmup_steps=2,
    )
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )

    def objective_function(trial: optuna.Trial) -> float:
        params = suggest_parameters(trial, growth_policy, objective)
        print(
            f"\n[{variant} | {growth_policy}] "
            f"Trial {trial.number}: {params}"
        )
        metrics = cross_validate(
            X=X,
            y=y,
            groups=groups,
            params=params,
            objective=objective,
            n_jobs=n_jobs,
            trial=trial,
        )
        trial.set_user_attr("oof_mae", metrics["oof_mae"])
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
    print(f"Variant: {variant}")
    print(f"Growth policy: {growth_policy}")
    print(f"Objective: {objective}")
    print(f"Existing trials in study: {existing_trials}")
    print(f"New trials to run: {remaining_trials}")
    print(f"Study database: {database_path}")
    print(f"{'=' * 78}")
    if remaining_trials:
        study.optimize(
            objective_function,
            n_trials=remaining_trials,
            n_jobs=1,  # Keep Optuna trials sequential; XGBoost uses --n-jobs.
            callbacks=[save_progress],
            gc_after_trial=True,
            show_progress_bar=True,
        )
    export_trials(study, policy_dir / "trials.csv")
    completed = [
        t for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
    ]
    if not completed:
        raise RuntimeError(
            f"No completed trials for {variant} / {growth_policy}. "
            "Check the trial log for errors."
        )
    best_trial = study.best_trial
    result = {
        "variant": variant,
        "growth_policy": growth_policy,
        "objective": objective,
        "best_value_mean_fold_mae": float(best_trial.value),
        "best_params": best_trial.params,
        "best_trial_number": int(best_trial.number),
        "completed_trials": len(completed),
        "total_trials_in_study": len(study.trials),
        "seed": SEED,
        "n_splits": N_SPLITS,
        "duplicate_weighting": "1 / sqrt(duplicate_count), calculated within each fitting subset",
        "validation_scoring": "unweighted",
        "zero_adr_override": False,
        "final_test_evaluated": False,
    }
    with open(policy_dir / "best_params.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)
    print(f"\nBest {growth_policy} result for {variant}:")
    print(f"Mean fold MAE: {best_trial.value:.6f}")
    print(f"Parameters: {best_trial.params}")
    return result

def tune_variant(
    variant: str,
    data_dir: Path,
    results_dir: Path,
    n_jobs: int,
    n_trials: int,
) -> None:
    selection_path = results_dir / "objective_selection" / "selected_objective.json"
    if not selection_path.exists():
        raise FileNotFoundError(
            f"Objective selection file not found: {selection_path}\n"
            "Run --mode compare-objectives first."
        )
    with open(selection_path, "r", encoding="utf-8") as f:
        selection = json.load(f)
    objective = selection["selected_objective"]
    X, y, groups = load_variant(variant, data_dir)
    variant_output_dir = results_dir / variant
    variant_output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for growth_policy in ("depthwise", "lossguide"):
        result = tune_one_policy(
            variant=variant,
            growth_policy=growth_policy,
            objective=objective,
            X=X,
            y=y,
            groups=groups,
            variant_output_dir=variant_output_dir,
            n_jobs=n_jobs,
            n_trials=n_trials,
        )
        results.append(result)
    summary = {
        "variant": variant,
        "selected_objective": objective,
        "best_growth_policy": min(
            results,
            key=lambda item: item["best_value_mean_fold_mae"],
        )["growth_policy"],
        "policy_results": results,
        "final_test_evaluated": False,
    }
    with open(variant_output_dir / "tuning_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)
    print(f"\nFinished tuning: {variant}")
    print(f"Results saved in: {variant_output_dir}")

# Command-line interface

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tune XGBoost for the selected Hotel ADR feature variants."
    )
    parser.add_argument(
        "--mode",
        choices=["compare-objectives", "tune"],
        required=True,
    )
    parser.add_argument(
        "--variant",
        choices=VARIANTS,
        help="Required when --mode tune.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="Directory containing <variant>_train.csv files.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Optional results directory. Defaults to <data-dir>/tuning_results.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=4,
        help="XGBoost CPU threads per process. Use a sensible value when running variants simultaneously.",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=N_TRIALS_PER_POLICY,
        help="Target total number of trials per growth policy, including existing trials.",
    )
    args = parser.parse_args()
    if args.mode == "tune" and not args.variant:
        parser.error("--variant is required when --mode tune.")
    if args.n_jobs < 1:
        parser.error("--n-jobs must be at least 1.")
    if args.n_trials < 1:
        parser.error("--n-trials must be at least 1.")
    if args.results_dir is None:
        args.results_dir = args.data_dir / "tuning_results"
    return args

def main() -> None:
    optuna.logging.set_verbosity(optuna.logging.INFO)
    args = parse_args()
    print(f"XGBoost version: {xgb.__version__}")
    print(f"Optuna version: {optuna.__version__}")
    print(f"Data directory: {args.data_dir}")
    print(f"Results directory: {args.results_dir}")
    print(f"XGBoost threads per process: {args.n_jobs}")
    if args.mode == "compare-objectives":
        compare_objectives(
            data_dir=args.data_dir,
            results_dir=args.results_dir,
            n_jobs=args.n_jobs,
        )
    else:
        tune_variant(
            variant=args.variant,
            data_dir=args.data_dir,
            results_dir=args.results_dir,
            n_jobs=args.n_jobs,
            n_trials=args.n_trials,
        )

if __name__ == "__main__":
    main()
