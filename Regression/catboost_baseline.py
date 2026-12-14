
from pathlib import Path
from datetime import datetime
import json
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SEED = 42
N_SPLITS = 5
N_JOBS = 4
VARIANT = "combo_country10_segment_customer"
TARGET = "ADR"
GROUP_COL = "GroupID"
ID_COL = "RowID"
MAX_ITERATIONS = 12000
EARLY_STOPPING_ROUNDS = 100
EARLY_STOPPING_SIZE = 0.15
# Baseline hyperparameters
CATBOOST_PARAMS = {
    "iterations": MAX_ITERATIONS,
    "learning_rate": 0.03,
    "depth": 8,
    "l2_leaf_reg": 3,
    "loss_function": "MAE",
    "eval_metric": "MAE",
    "random_seed": SEED,
    "verbose": False,
    "allow_writing_files": False,
    "thread_count": N_JOBS,
}

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(r"C:\Users\malak\Downloads\cleaned")
TRAIN_PATH = DATA_DIR / f"{VARIANT}_train.csv"
OUTPUT_ROOT = Path(__file__).resolve().parent / "catboost_baseline_results"
RUN_NAME = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = OUTPUT_ROOT / f"{VARIANT}_{RUN_NAME}"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_training_data():

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Training file not found:\n{TRAIN_PATH}"
        )

    df = pd.read_csv(
        TRAIN_PATH,
        low_memory=False,
        keep_default_na=True
    )

    required_columns = [TARGET, GROUP_COL, ID_COL]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Exclude target, identifiers and group information.
    excluded = {
        TARGET,
        GROUP_COL,
        ID_COL,
        "SampleWeight"
    }

    feature_columns = [
        col for col in df.columns
        if col not in excluded
    ]

    X = df[feature_columns].copy()
    y = df[TARGET].astype(float).copy()
    groups = df[GROUP_COL].copy()

    print("=" * 75)
    print("CATBOOST BASELINE - HOTEL ADR REGRESSION")
    print("=" * 75)

    print(f"Variant: {VARIANT}")
    print(f"Training rows: {len(df):,}")
    print(f"Features: {len(feature_columns)}")
    print(f"Groups: {groups.nunique():,}")
    print(f"ADR mean: {y.mean():.4f}")
    print(f"ADR zeros: {(y == 0).sum():,}")

    return df, X, y, groups, feature_columns

def identify_categorical_features(X):

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # CatBoost accepts categorical column names.
    categorical_indices = [
        X.columns.get_loc(col)
        for col in categorical_columns
    ]

    print("\nCategorical features:")
    print(f"Count: {len(categorical_columns)}")

    for col in categorical_columns:
        print(f"  - {col}")

    return categorical_columns, categorical_indices

def prepare_features(X, categorical_columns):

    X = X.copy()

    for col in categorical_columns:

        X[col] = (
            X[col]
            .fillna("__MISSING__")
            .astype(str)
        )

    return X

def calculate_duplicate_weights(X):

    duplicate_ids = X.groupby(
        list(X.columns),
        sort=False,
        dropna=False,
        observed=True
    ).ngroup()

    counts = duplicate_ids.map(
        duplicate_ids.value_counts()
    )

    weights = 1.0 / np.sqrt(
        counts.to_numpy(dtype=float)
    )

    return weights

def apply_zero_rule(predictions, X):
    predictions = np.maximum(
        predictions,
        0
    )
    zero_rule = np.zeros(
        len(X),
        dtype=bool
    )
    if "TotalNights" in X.columns:
        zero_rule |= (
            pd.to_numeric(
                X["TotalNights"],
                errors="coerce"
            ).fillna(-1).to_numpy() == 0
        )
    elif {
        "StaysInWeekendNights",
        "StaysInWeekNights"
    }.issubset(X.columns):

        total_nights = (
            pd.to_numeric(
                X["StaysInWeekendNights"],
                errors="coerce"
            ).fillna(0)
            +
            pd.to_numeric(
                X["StaysInWeekNights"],
                errors="coerce"
            ).fillna(0)
        )

        zero_rule |= total_nights.to_numpy() == 0

    if "ReservedRoomType" in X.columns:

        zero_rule |= (
            X["ReservedRoomType"]
            .astype(str)
            .to_numpy() == "P"
        )

    final_predictions = predictions.copy()

    final_predictions[zero_rule] = 0

    return final_predictions, zero_rule

def calculate_metrics(y_true, predictions):

    return {
        "MAE": float(
            mean_absolute_error(y_true, predictions)
        ),
        "RMSE": float(
            np.sqrt(
                mean_squared_error(y_true, predictions)
            )
        ),
        "R2": float(
            r2_score(y_true, predictions)
        )
    }

def create_early_stopping_split(
    X,
    y,
    groups,
    fold_number
):

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=EARLY_STOPPING_SIZE,
        random_state=SEED + fold_number
    )

    fit_idx, early_idx = next(
        splitter.split(X, y, groups)
    )

    return fit_idx, early_idx

def run_cross_validation(
    df,
    X,
    y,
    groups,
    categorical_columns
):

    group_kfold = GroupKFold(
        n_splits=N_SPLITS
    )

    oof_raw = np.full(
        len(X),
        np.nan
    )

    oof_clipped = np.full(
        len(X),
        np.nan
    )

    oof_final = np.full(
        len(X),
        np.nan
    )

    oof_zero_rule = np.zeros(
        len(X),
        dtype=bool
    )

    fold_results = []

    best_iterations = []

    print("\n" + "=" * 75)
    print("STARTING GROUP K-FOLD CROSS-VALIDATION")
    print("=" * 75)

    for fold, (train_idx, val_idx) in enumerate(
        group_kfold.split(X, y, groups),
        start=1
    ):

        print(f"\n{'-' * 65}")
        print(f"FOLD {fold}/{N_SPLITS}")
        print(f"{'-' * 65}")

        X_train_full = X.iloc[train_idx].copy()
        y_train_full = y.iloc[train_idx].copy()

        groups_train_full = groups.iloc[train_idx]

        X_val = X.iloc[val_idx].copy()
        y_val = y.iloc[val_idx].copy()

        # Create group-disjoint fitting and early-stopping sets.
        fit_idx, early_idx = create_early_stopping_split(
            X_train_full,
            y_train_full,
            groups_train_full,
            fold
        )

        X_fit = X_train_full.iloc[fit_idx].copy()
        y_fit = y_train_full.iloc[fit_idx].copy()

        X_early = X_train_full.iloc[early_idx].copy()
        y_early = y_train_full.iloc[early_idx].copy()

        # Verify group separation.
        fit_groups = set(
            groups_train_full.iloc[fit_idx]
        )

        early_groups = set(
            groups_train_full.iloc[early_idx]
        )

        assert fit_groups.isdisjoint(early_groups)

        # Calculate duplicate weights ONLY on the fitting subset.
        sample_weights = calculate_duplicate_weights(
            X_fit
        )

        # Prepare categorical features.
        X_fit = prepare_features(
            X_fit,
            categorical_columns
        )

        X_early = prepare_features(
            X_early,
            categorical_columns
        )

        X_val = prepare_features(
            X_val,
            categorical_columns
        )

        print(f"Fitting rows: {len(X_fit):,}")
        print(f"Early-stopping rows: {len(X_early):,}")
        print(f"Validation rows: {len(X_val):,}")
        print(f"Duplicate weight mean: {sample_weights.mean():.5f}")

        model = CatBoostRegressor(
            **CATBOOST_PARAMS
        )

        model.fit(
            X_fit,
            y_fit,
            cat_features=categorical_columns,
            sample_weight=sample_weights,
            eval_set=(X_early, y_early),
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            use_best_model=True,
            verbose=False
        )

        # Predict the untouched outer validation fold.
        predictions = model.predict(X_val)

        clipped_predictions = np.maximum(
            predictions,
            0
        )

        final_predictions, zero_rule = apply_zero_rule(
            clipped_predictions,
            X_val
        )

        oof_raw[val_idx] = predictions
        oof_clipped[val_idx] = clipped_predictions
        oof_final[val_idx] = final_predictions
        oof_zero_rule[val_idx] = zero_rule

        best_iteration = model.get_best_iteration() + 1

        best_iterations.append(best_iteration)

        raw_metrics = calculate_metrics(
            y_val,
            predictions
        )

        clipped_metrics = calculate_metrics(
            y_val,
            clipped_predictions
        )

        final_metrics = calculate_metrics(
            y_val,
            final_predictions
        )

        fold_result = {
            "Fold": fold,
            "Best_Iteration": best_iteration,
            "Raw_MAE": raw_metrics["MAE"],
            "Raw_RMSE": raw_metrics["RMSE"],
            "Raw_R2": raw_metrics["R2"],
            "Clipped_MAE": clipped_metrics["MAE"],
            "Clipped_RMSE": clipped_metrics["RMSE"],
            "Clipped_R2": clipped_metrics["R2"],
            "Final_MAE": final_metrics["MAE"],
            "Final_RMSE": final_metrics["RMSE"],
            "Final_R2": final_metrics["R2"],
            "Zero_Rule_Rows": int(zero_rule.sum())
        }

        fold_results.append(fold_result)

        print(f"Best iteration: {best_iteration:,}")

        print(
            f"Raw MAE: {raw_metrics['MAE']:.5f}"
        )

        print(
            f"Clipped MAE: {clipped_metrics['MAE']:.5f}"
        )

        print(
            f"Final MAE: {final_metrics['MAE']:.5f}"
        )

        print(
            f"Zero-rule rows: {zero_rule.sum():,}"
        )

    return (
        oof_raw,
        oof_clipped,
        oof_final,
        oof_zero_rule,
        fold_results,
        best_iterations
    )

def save_results(
    df,
    X,
    y,
    oof_raw,
    oof_clipped,
    oof_final,
    oof_zero_rule,
    fold_results,
    best_iterations
):

    if np.isnan(oof_final).any():
        raise RuntimeError(
            "Some observations do not have OOF predictions."
        )

    # Overall OOF metrics.
    metrics = {
        "Raw_CatBoost": calculate_metrics(
            y,
            oof_raw
        ),
        "Clipped_CatBoost": calculate_metrics(
            y,
            oof_clipped
        ),
        "CatBoost_Zero_Rule": calculate_metrics(
            y,
            oof_final
        )
    }

    print("\n" + "=" * 75)
    print("OVERALL OUT-OF-FOLD RESULTS")
    print("=" * 75)

    for strategy, values in metrics.items():

        print(f"\n{strategy}")

        for metric, value in values.items():
            print(f"{metric}: {value:.6f}")

    print("\nBest iterations:")
    print(best_iterations)

    print(
        f"Mean best iteration: {np.mean(best_iterations):.2f}"
    )

    # Save fold metrics.
    pd.DataFrame(fold_results).to_csv(
        OUTPUT_DIR / "fold_metrics.csv",
        index=False
    )

    # Save OOF predictions.
    predictions_df = pd.DataFrame({

        "RowID": df[ID_COL].to_numpy(),

        "Actual_ADR": y.to_numpy(),

        "Raw_Prediction": oof_raw,

        "Clipped_Prediction": oof_clipped,

        "Final_Prediction": oof_final,

        "Zero_Rule_Triggered": oof_zero_rule

    })

    predictions_df["Residual"] = (
        predictions_df["Actual_ADR"]
        - predictions_df["Final_Prediction"]
    )

    predictions_df["Absolute_Error"] = (
        predictions_df["Residual"].abs()
    )

    predictions_df.to_csv(
        OUTPUT_DIR / "oof_predictions.csv",
        index=False
    )

    # Save overall metrics.
    metrics_rows = []

    for strategy, values in metrics.items():

        metrics_rows.append({
            "Strategy": strategy,
            **values
        })

    pd.DataFrame(metrics_rows).to_csv(
        OUTPUT_DIR / "oof_metrics.csv",
        index=False
    )

    # Save configuration.
    config = {
        "Variant": VARIANT,
        "Seed": SEED,
        "N_Splits": N_SPLITS,
        "Features": X.columns.tolist(),
        "Categorical_Features": X.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist(),
        "CatBoost_Parameters": CATBOOST_PARAMS,
        "Duplicate_Weighting": "1/sqrt(duplicate_count)",
        "Early_Stopping_Rounds": EARLY_STOPPING_ROUNDS,
        "Mean_Best_Iteration": float(
            np.mean(best_iterations)
        ),
        "Best_Iterations": best_iterations,
        "Metrics": metrics
    }

    with open(
        OUTPUT_DIR / "run_config.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            config,
            f,
            indent=4
        )

    print("\nResults saved to:")
    print(OUTPUT_DIR)

def main():

    (
        df,
        X,
        y,
        groups,
        feature_columns
    ) = load_training_data()

    categorical_columns, _ = (
        identify_categorical_features(X)
    )

    (
        oof_raw,
        oof_clipped,
        oof_final,
        oof_zero_rule,
        fold_results,
        best_iterations
    ) = run_cross_validation(
        df,
        X,
        y,
        groups,
        categorical_columns
    )

    save_results(
        df,
        X,
        y,
        oof_raw,
        oof_clipped,
        oof_final,
        oof_zero_rule,
        fold_results,
        best_iterations
    )

if __name__ == "__main__":
    main()