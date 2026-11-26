
from pathlib import Path

import numpy as np
import pandas as pd

from xgboost import XGBRegressor

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_DIR = Path(r"C:\Users\malak\Downloads\cleaned")

TARGET = "ADR"
GROUP_COL = "GroupID"

N_SPLITS = 5
RANDOM_STATE = 42

# Tune only the best feature combination

VARIANTS = [
    "combo_agent20_company_country"
]


# ============================================================
# 2. HYPERPARAMETER CONFIGURATIONS
# ============================================================

CONFIGURATIONS = {

    "Trial_16_Depth10": {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "max_depth": 10,
        "min_child_weight": 1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0
    },

    "Trial_17_Depth11": {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "max_depth": 11,
        "min_child_weight": 1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0
    },

    "Trial_18_Lambda3": {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "max_depth": 9,
        "min_child_weight": 1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 3.0
    },

    "Trial_19_Lambda5": {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "max_depth": 9,
        "min_child_weight": 1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 5.0
    },

    "Trial_20_MoreEstimators": {
        "n_estimators": 700,
        "learning_rate": 0.04,
        "max_depth": 9,
        "min_child_weight": 1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0
    },

    "Trial_21_LowerLearningRate": {
        "n_estimators": 900,
        "learning_rate": 0.03,
        "max_depth": 9,
        "min_child_weight": 1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0
    }
}


# ============================================================
# 3. CREATE MODEL
# ============================================================

def create_model(X, params):

    categorical_cols = X.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    numeric_cols = [
        col for col in X.columns
        if col not in categorical_cols
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_cols),
        ("categorical", categorical_pipeline, categorical_cols)
    ])

    xgb = XGBRegressor(
        objective="reg:squarederror",
        **params,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", xgb)
    ])


# ============================================================
# 4. PREPARE DATA
# ============================================================

def prepare_data(df):

    y = df[TARGET].copy()

    X = df.drop(
        columns=[
            TARGET,
            "RowID",
            GROUP_COL,
            "SampleWeight"
        ],
        errors="ignore"
    ).copy()

    groups = df[GROUP_COL].copy()

    return X, y, groups


# ============================================================
# 5. CREATE COMMON GROUP KFOLD SPLITS
# ============================================================

def create_common_splits():

    base_path = DATA_DIR / "base_train.csv"

    base_df = pd.read_csv(
        base_path,
        low_memory=False
    )

    X, y, groups = prepare_data(base_df)

    cv = GroupKFold(n_splits=N_SPLITS)

    splits = list(
        cv.split(X, y, groups)
    )

    print("\nCommon GroupKFold splits created.")

    for i, (train_idx, val_idx) in enumerate(splits, 1):

        train_groups = set(groups.iloc[train_idx])
        val_groups = set(groups.iloc[val_idx])

        if train_groups.intersection(val_groups):
            raise ValueError(
                f"Group overlap detected in fold {i}"
            )

        print(
            f"Fold {i}: "
            f"Train={len(train_idx)}, "
            f"Validation={len(val_idx)}"
        )

    return base_df, splits


# ============================================================
# 6. EVALUATE ONE EXPERIMENT
# ============================================================

def evaluate_experiment(
    variant_name,
    config_name,
    params,
    base_df,
    splits
):

    train_path = DATA_DIR / f"{variant_name}_train.csv"

    train_df = pd.read_csv(
        train_path,
        low_memory=False
    )

    # Check that this variant has the same row order as the base

    if not train_df["RowID"].equals(base_df["RowID"]):
        raise ValueError(
            f"{variant_name}: RowID order differs from base."
        )

    X, y, groups = prepare_data(train_df)

    fold_mae = []
    fold_rmse = []
    fold_r2 = []

    print("\n" + "-" * 70)
    print(f"Variant: {variant_name}")
    print(f"Configuration: {config_name}")
    print("-" * 70)

    for fold, (train_idx, val_idx) in enumerate(splits, 1):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        model = create_model(
            X_train,
            params
        )

        model.fit(
            X_train,
            y_train
        )

        predictions = model.predict(X_val)

        mae = mean_absolute_error(
            y_val,
            predictions
        )

        rmse = np.sqrt(
            mean_squared_error(y_val, predictions)
        )

        r2 = r2_score(
            y_val,
            predictions
        )

        fold_mae.append(mae)
        fold_rmse.append(rmse)
        fold_r2.append(r2)

        print(
            f"Fold {fold}: "
            f"MAE={mae:.4f}, "
            f"RMSE={rmse:.4f}, "
            f"R2={r2:.4f}"
        )

    return {
        "Variant": variant_name,
        "Configuration": config_name,
        "CV_MAE": np.mean(fold_mae),
        "CV_MAE_STD": np.std(fold_mae),
        "CV_RMSE": np.mean(fold_rmse),
        "CV_R2": np.mean(fold_r2)
    }


# ============================================================
# 7. RUN ALL SIX EXPERIMENTS
# ============================================================

def run_tuning_experiments():

    base_df, splits = create_common_splits()

    results = []

    for variant_name in VARIANTS:

        for config_name, params in CONFIGURATIONS.items():

            result = evaluate_experiment(
                variant_name,
                config_name,
                params,
                base_df,
                splits
            )

            results.append(result)

            print(
                f"\nMean CV MAE: {result['CV_MAE']:.4f}"
            )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="CV_MAE",
        ascending=True
    ).reset_index(drop=True)

    # Save this round separately

    output_path = DATA_DIR / "xgboost_best_combo_tuning_round4.csv"

    results_df.to_csv(
        output_path,
        index=False
    )

    print("\n" + "=" * 80)
    print("ROUND 4 HYPERPARAMETER TUNING RESULTS")
    print("=" * 80)

    print(results_df.to_string(index=False))

    best_result = results_df.iloc[0]

    print("\nBEST EXPERIMENT")
    print("Variant:", best_result["Variant"])
    print("Configuration:", best_result["Configuration"])
    print(f"CV MAE: {best_result['CV_MAE']:.4f}")

    print("\nResults saved to:", output_path)

    return results_df


# ============================================================
# 8. RUN
# ============================================================

if __name__ == "__main__":

    results = run_tuning_experiments()
