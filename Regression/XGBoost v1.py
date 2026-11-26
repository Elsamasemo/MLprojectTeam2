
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

DATA_DIR = Path(r"C:\Users\malak\Downloads\cleaned")

TARGET = "ADR"
GROUP_COL = "GroupID"

N_SPLITS = 5
RANDOM_STATE = 42


# Experiments requiring a separate implementation
EXCLUDED_VARIANTS = {
    "zero_rules",
    "zero_two_stage",
    "agent_target_encoding",
    "agent_native_categorical",
    "duplicates_weighted",
    "sanity_add_IsCanceled",
    "sanity_add_ReservationStatus"
}


# ============================================================
# 2. XGBOOST MODEL
# ============================================================

def create_model(X):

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
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", xgb)
    ])


# ============================================================
# 3. PREPARE DATA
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
# 4. LOAD COMMON CV SPLITS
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

        overlap = train_groups.intersection(val_groups)

        if overlap:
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
# 5. EVALUATE ONE VARIANT
# ============================================================

def evaluate_variant(train_path, base_df, splits):

    train_df = pd.read_csv(
        train_path,
        low_memory=False
    )

    variant_name = train_path.name.replace(
        "_train.csv", ""
    )

    # --------------------------------------------------------
    # Ensure this variant has the same original rows/order
    # --------------------------------------------------------

    if not train_df["RowID"].equals(base_df["RowID"]):

        raise ValueError(
            f"{variant_name}: RowID order differs from base. "
            "Cannot use common CV splits."
        )

    X, y, groups = prepare_data(train_df)

    fold_mae = []
    fold_rmse = []
    fold_r2 = []

    # --------------------------------------------------------
    # Same train/validation indices for every variant
    # --------------------------------------------------------

    for fold, (train_idx, val_idx) in enumerate(splits, 1):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        # ----------------------------------------------------
        # Target transformation
        # ----------------------------------------------------

        if variant_name == "target_log":

            y_fit = np.log1p(y_train)

        else:

            y_fit = y_train

        # ----------------------------------------------------
        # Train model
        # ----------------------------------------------------

        model = create_model(X_train)

        model.fit(X_train, y_fit)

        predictions = model.predict(X_val)

        # Convert log predictions back to ADR
        if variant_name == "target_log":

            predictions = np.expm1(predictions)

            # ADR cannot be negative
            predictions = np.maximum(predictions, 0)

        # ----------------------------------------------------
        # Calculate validation metrics
        # ----------------------------------------------------

        mae = mean_absolute_error(
            y_val, predictions
        )

        rmse = mean_squared_error(
            y_val, predictions
        ) ** 0.5

        r2 = r2_score(
            y_val, predictions
        )

        fold_mae.append(mae)
        fold_rmse.append(rmse)
        fold_r2.append(r2)

        print(
            f"  Fold {fold}: "
            f"MAE={mae:.4f}, "
            f"RMSE={rmse:.4f}, "
            f"R2={r2:.4f}"
        )

    return {
        "Variant": variant_name,
        "Train Rows": len(train_df),
        "CV_MAE": np.mean(fold_mae),
        "CV_MAE_STD": np.std(fold_mae),
        "CV_RMSE": np.mean(fold_rmse),
        "CV_R2": np.mean(fold_r2)
    }


# ============================================================
# 6. COMPARE VARIANTS
# ============================================================

def run_all_variants():

    base_df, splits = create_common_splits()

    # Evaluate only the 7 newly added combinations
    NEW_VARIANTS = [
        "combo_agent20_nights",
        "combo_agent20_company",
        "combo_agent20_country",
        "combo_agent20_nights_company",
        "combo_agent20_nights_country",
        "combo_agent20_company_country",
        "combo_all_four"
    ]

    train_files = [
        DATA_DIR / f"{name}_train.csv"
        for name in NEW_VARIANTS
    ]

    results = []

    for train_path in train_files:

        variant_name = train_path.name.replace(
            "_train.csv", ""
        )

        if variant_name in EXCLUDED_VARIANTS:

            print(
                f"\nSkipping special experiment: "
                f"{variant_name}"
            )

            continue

        print(
            f"\nEvaluating: {variant_name}"
        )

        result = evaluate_variant(
            train_path,
            base_df,
            splits
        )

        results.append(result)

        print(
            f"Mean CV MAE : {result['CV_MAE']:.4f}"
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="CV_MAE",
        ascending=True
    ).reset_index(drop=True)

    results_df.to_csv(
        DATA_DIR / "xgboost_new7_comparison.csv",
        index=False
    )

    print("\n" + "=" * 80)
    print("XGBOOST CROSS-VALIDATION COMPARISON — NEW 7")
    print("=" * 80)

    print(results_df.to_string(index=False))

    best_variant = results_df.iloc[0]["Variant"]

    print(
        "\nBest variant among the 7 new combinations:",
        best_variant
    )

    return best_variant, results_df
# ============================================================
# 7. FINAL TEST
# ============================================================

def evaluate_best_on_test(best_variant):

    train_path = DATA_DIR / f"{best_variant}_train.csv"
    test_path = DATA_DIR / f"{best_variant}_test.csv"

    train_df = pd.read_csv(
        train_path,
        low_memory=False
    )

    test_df = pd.read_csv(
        test_path,
        low_memory=False
    )

    X_train, y_train, _ = prepare_data(train_df)

    X_test, y_test, _ = prepare_data(test_df)

    X_test = X_test.reindex(
        columns=X_train.columns
    )

    # Target transformation
    if best_variant == "target_log":

        y_fit = np.log1p(y_train)

    else:

        y_fit = y_train

    model = create_model(X_train)

    print("\nTraining final XGBoost model...")

    model.fit(X_train, y_fit)

    print("Predicting ADR on test set...")

    predictions = model.predict(X_test)

    if best_variant == "target_log":

        predictions = np.expm1(predictions)
        predictions = np.maximum(predictions, 0)

    # Final metrics
    test_mae = mean_absolute_error(
        y_test, predictions
    )

    test_rmse = mean_squared_error(
        y_test, predictions
    ) ** 0.5

    test_r2 = r2_score(
        y_test, predictions
    )

    print("\n" + "=" * 80)
    print("FINAL TEST RESULTS")
    print("=" * 80)

    print("Selected variant:", best_variant)
    print(f"Test MAE : {test_mae:.4f}")
    print(f"Test RMSE: {test_rmse:.4f}")
    print(f"Test R2  : {test_r2:.4f}")

    # Save predictions
    output = test_df.copy()

    output["Predicted_ADR"] = predictions

    output.to_csv(
        DATA_DIR / f"{best_variant}_test_predictions.csv",
        index=False
    )

    print("\nPredictions saved successfully.")

    return model

if __name__ == "__main__":

    best_variant, comparison = run_all_variants()

    final_model = evaluate_best_on_test(
        best_variant
    )