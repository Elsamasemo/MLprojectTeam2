
"""
Selected configuration:
- Variant: combo_country10_segment_customer
- Objective: reg:absoluteerror
- Growth policy: lossguide
- Native categorical encoding
- Duplicate weighting: 1 / sqrt(duplicate_count)
- Estimators: 7011
- Zero-ADR override enabled

Workflow:
1. Load the selected training variant.
2. Learn categorical levels from the complete training data.
3. Calculate duplicate weights using training features only.
4. Train the final XGBoost model.
5. Save the trained model and training metadata.
6. Load the untouched test variant.
7. Align test categories with training categories.
8. Generate and post-process predictions.
9. Evaluate final test performance.
10. Save test predictions and test metrics.
"""

from pathlib import Path
from datetime import datetime
import json

import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

DATA_DIR = Path(
    r"C:\Users\malak\Downloads\cleaned"
)

VARIANT = "combo_country10_segment_customer"

TRAIN_PATH = DATA_DIR / f"{VARIANT}_train.csv"
TEST_PATH = DATA_DIR / f"{VARIANT}_test.csv"

OUTPUT_BASE = (
    Path(__file__).resolve().parent
    / "final_model_results"
)

TARGET = "ADR"
GROUP_COLUMN = "GroupID"
ROW_ID_COLUMN = "RowID"

ID_COLUMNS = {
    ROW_ID_COLUMN,
    GROUP_COLUMN,
    TARGET,
    "SampleWeight",
}

SEED = 42
N_JOBS = 4

# Mean of the five best iterations + 1.
N_ESTIMATORS = 7011

OBJECTIVE = "reg:absoluteerror"

BEST_PARAMS = {
    "learning_rate": 0.03330720808415328,
    "min_child_weight": 2.0459703156157305,
    "subsample": 0.9387845384573272,
    "colsample_bytree": 0.7093029527141674,
    "reg_lambda": 0.9974861692510074,
    "reg_alpha": 2.934418979563454,
    "gamma": 0.4281389198772056,
    "max_bin": 256,
    "grow_policy": "lossguide",
    "max_depth": 0,
    "max_leaves": 109,
}

# 2. LOAD TRAINING DATA
def load_training_data():
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(TRAIN_PATH)

    df = pd.read_csv(
        TRAIN_PATH,
        low_memory=False
    )

    required_columns = {
        TARGET,
        GROUP_COLUMN,
        ROW_ID_COLUMN,
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Training dataset is missing columns: {sorted(missing)}"
        )

    if df[ROW_ID_COLUMN].duplicated().any():
        raise ValueError(
            "Duplicate RowIDs found in training data."
        )

    df[TARGET] = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    if df[TARGET].isna().any():
        raise ValueError(
            "Training target contains missing or invalid ADR values."
        )

    if df[GROUP_COLUMN].isna().any():
        raise ValueError(
            "Training GroupID contains missing values."
        )

    y = df[TARGET].astype(float)

    feature_columns = [
        column
        for column in df.columns
        if column not in ID_COLUMNS
    ]

    X = df[feature_columns].copy()

    if X.empty:
        raise ValueError("No model features found.")

    print("\nTRAINING DATA")
    print("=" * 70)

    print(f"Rows: {len(df):,}")
    print(f"Features: {X.shape[1]}")
    print(f"Groups: {df[GROUP_COLUMN].nunique():,}")
    print(f"ADR mean: {y.mean():.4f}")
    print(f"ADR zeros: {(y == 0).sum():,}")

    return df, X, y, feature_columns

# 3. DUPLICATE WEIGHTING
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

# 4. NATIVE CATEGORICAL HANDLING
def prepare_training_categories(X):

    X = X.copy()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    category_levels = {}

    for column in categorical_columns:

        levels = pd.Index(
            X[column].dropna().unique()
        )

        category_levels[column] = levels.tolist()

        X[column] = pd.Categorical(
            X[column],
            categories=levels
        )

    return X, category_levels


def prepare_test_categories(
    X_test,
    category_levels,
    feature_columns
):

    X_test = X_test[feature_columns].copy()

    for column, levels in category_levels.items():

        other_values = X_test[column]

        known_values = (
            other_values.isna()
            | other_values.isin(levels)
        )

        other_values = other_values.where(
            known_values,
            np.nan
        )

        X_test[column] = pd.Categorical(
            other_values,
            categories=levels
        )

    return X_test

# 5. ZERO-ADR RULE
def prepare_zero_rule_columns(df):

    result = df.copy()

    if "TotalNights" not in result.columns:

        weekend = "StaysInWeekendNights"
        weekday = "StaysInWeekNights"

        if (
            weekend not in result.columns
            or weekday not in result.columns
        ):
            raise ValueError(
                "Cannot calculate TotalNights. "
                "Required night columns are missing."
            )

        result["TotalNights"] = (
            pd.to_numeric(
                result[weekend],
                errors="coerce"
            )
            +
            pd.to_numeric(
                result[weekday],
                errors="coerce"
            )
        )

    if "ReservedRoomType" not in result.columns:

        raise ValueError(
            "ReservedRoomType is missing."
        )

    return result


def get_zero_mask(df):

    zero_condition = (
        pd.to_numeric(
            df["TotalNights"],
            errors="coerce"
        ).eq(0)
        |
        df["ReservedRoomType"]
        .astype("string")
        .eq("P")
    )

    return zero_condition.fillna(False)


def apply_prediction_rules(predictions, base_rows):
    """
    Apply both post-processing rules:
    1. Negative predictions become zero.
    2. Zero-ADR conditions force predictions to zero.
    """
    predictions = np.maximum(
        np.asarray(predictions, dtype=float),
        0
    )

    zero_mask = get_zero_mask(
        prepare_zero_rule_columns(base_rows)
    ).to_numpy()

    predictions[zero_mask] = 0.0

    return predictions, zero_mask

# 6. CREATE FINAL MODEL
def create_final_model():

    model_params = {
        **BEST_PARAMS,
        "objective": OBJECTIVE,
        "n_estimators": N_ESTIMATORS,
        "tree_method": "hist",
        "enable_categorical": True,
        "random_state": SEED,
        "n_jobs": N_JOBS,
        "verbosity": 0,
    }

    return xgb.XGBRegressor(
        **model_params
    )

# 7. SAVE TRAINING METADATA
def json_safe(value):

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    return value


def save_metadata(
    output_dir,
    feature_columns,
    category_levels,
    weights
):

    serializable_categories = {
        column: [
            json_safe(value)
            for value in levels
        ]
        for column, levels in category_levels.items()
    }

    metadata = {
        "variant": VARIANT,
        "target": TARGET,
        "objective": OBJECTIVE,
        "n_estimators": N_ESTIMATORS,
        "seed": SEED,
        "xgboost_version": xgb.__version__,

        "hyperparameters": BEST_PARAMS,

        "categorical_encoding": "Native categorical",

        "categorical_columns": list(
            category_levels.keys()
        ),

        "category_levels": serializable_categories,

        "feature_columns": feature_columns,

        "duplicate_weighting": (
            "1 / sqrt(duplicate_count)"
        ),

        "duplicate_count_scope": (
            "Complete training dataset"
        ),

        "sample_weight_min": float(weights.min()),
        "sample_weight_max": float(weights.max()),
        "sample_weight_mean": float(weights.mean()),

        "zero_rule": (
            "TotalNights == 0 OR ReservedRoomType == 'P'"
        ),

        "negative_prediction_handling": (
            "Predictions clipped at zero"
        ),
    }

    with open(
        output_dir / "model_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            default=json_safe
        )

# 8. FINAL MODEL TRAINING
def train_final_model(output_dir):

    print("\n" + "=" * 80)
    print("FINAL MODEL TRAINING")
    print("=" * 80)

    train_df, X_train, y_train, feature_columns = (
        load_training_data()
    )

    # Calculate weights before categorical conversion.
    # This matches the feature-based duplicate weighting
    # strategy used during tuning.

    print("\nCalculating duplicate weights...")

    weights = calculate_duplicate_weights(
        X_train
    )

    print(f"Weight minimum: {weights.min():.5f}")
    print(f"Weight maximum: {weights.max():.5f}")
    print(f"Weight mean: {weights.mean():.5f}")

    print("\nPreparing native categorical features...")

    X_train, category_levels = (
        prepare_training_categories(X_train)
    )

    print(
        f"Categorical columns: {len(category_levels)}"
    )

    print("\nCreating final XGBoost model...")

    model = create_final_model()

    print("\nTraining on the complete training dataset...")
    print(f"Training rows: {len(X_train):,}")
    print(f"Estimators: {N_ESTIMATORS}")

    model.fit(
        X_train,
        y_train,
        sample_weight=weights,
        verbose=False
    )

    print("\nTraining completed.")

    model_path = output_dir / "final_xgb_model.ubj"

    model.save_model(model_path)

    print(f"Saved model: {model_path}")

    save_metadata(
        output_dir,
        feature_columns,
        category_levels,
        weights
    )

    print("Saved model metadata.")

    return (
        model,
        feature_columns,
        category_levels
    )

# 9. LOAD TEST DATA
def load_test_data():
    if not TEST_PATH.exists():
        raise FileNotFoundError(TEST_PATH)

    print("\n" + "=" * 80)
    print("LOADING FINAL TEST DATA")
    print("=" * 80)

    test_df = pd.read_csv(
        TEST_PATH,
        low_memory=False
    )

    required_columns = {
        TARGET,
        ROW_ID_COLUMN,
    }

    missing = required_columns - set(test_df.columns)

    if missing:
        raise ValueError(
            f"Test dataset is missing columns: {sorted(missing)}"
        )

    if test_df[ROW_ID_COLUMN].duplicated().any():
        raise ValueError(
            "Duplicate RowIDs found in test data."
        )

    test_df[TARGET] = pd.to_numeric(
        test_df[TARGET],
        errors="coerce"
    )

    if test_df[TARGET].isna().any():
        raise ValueError(
            "Test target contains missing or invalid ADR values."
        )

    print(f"Test rows: {len(test_df):,}")

    return test_df

# 10. FINAL TEST EVALUATION
def calculate_metrics(y_true, predictions):

    return {
        "MAE": float(
            mean_absolute_error(
                y_true,
                predictions
            )
        ),

        "RMSE": float(
            np.sqrt(
                mean_squared_error(
                    y_true,
                    predictions
                )
            )
        ),

        "R2": float(
            r2_score(
                y_true,
                predictions
            )
        ),
    }


def evaluate_final_model(
    model,
    test_df,
    feature_columns,
    category_levels,
    output_dir
):

    print("\n" + "=" * 80)
    print("FINAL TEST EVALUATION")
    print("=" * 80)

    missing_features = (
        set(feature_columns)
        - set(test_df.columns)
    )

    extra_features = (
        set(test_df.columns)
        - set(feature_columns)
        - ID_COLUMNS
    )

    if missing_features:
        raise ValueError(
            f"Test features missing: {sorted(missing_features)}"
        )

    if extra_features:
        print(
            "Ignoring extra test columns:",
            sorted(extra_features)
        )

    # Prepare test features using training category levels.

    X_test = prepare_test_categories(
        test_df,
        category_levels,
        feature_columns
    )

    y_test = test_df[TARGET].astype(float)

    # Generate raw model predictions.

    print("\nGenerating predictions...")

    raw_predictions = model.predict(
        X_test
    )

    # Apply clipping and zero-ADR override.

    final_predictions, zero_mask = (
        apply_prediction_rules(
            raw_predictions,
            test_df
        )
    )

    clipped_predictions = np.maximum(
        raw_predictions,
        0
    )

    # Compare the three prediction strategies.

    metrics = {
        "Raw XGBoost": calculate_metrics(
            y_test,
            raw_predictions
        ),

        "Predictions clipped at zero": calculate_metrics(
            y_test,
            clipped_predictions
        ),

        "XGBoost + zero-ADR override": calculate_metrics(
            y_test,
            final_predictions
        ),
    }

    metrics_df = pd.DataFrame(metrics).T

    print("\nFINAL TEST METRICS")
    print("=" * 80)

    print(
        metrics_df.to_string(
            float_format=lambda value: f"{value:.5f}"
        )
    )

    # Save test predictions
    predictions_df = pd.DataFrame({
        "RowID": test_df[ROW_ID_COLUMN].to_numpy(),
        "Actual_ADR": y_test.to_numpy(),
        "Raw_Prediction": raw_predictions,
        "Clipped_Prediction": clipped_predictions,
        "Final_Prediction": final_predictions,
        "Zero_Rule_Triggered": zero_mask,
    })

    predictions_df.to_csv(
        output_dir / "test_predictions.csv",
        index=False
    )
    # Save test metrics
    metrics_df.to_csv(
        output_dir / "test_metrics.csv",
        index=True,
        index_label="Prediction_Strategy"
    )

    print("\nSaved evaluation files:")
    print("- test_predictions.csv")
    print("- test_metrics.csv")

    return metrics_df, predictions_df

def main():
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_dir = (
        OUTPUT_BASE
        / f"{VARIANT}_{timestamp}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    print("=" * 80)
    print("FINAL HOTEL ADR REGRESSION PIPELINE")
    print("=" * 80)

    print(f"Variant: {VARIANT}")
    print(f"Objective: {OBJECTIVE}")
    print(f"Growth policy: {BEST_PARAMS['grow_policy']}")
    print(f"Estimators: {N_ESTIMATORS}")
    print(f"Output directory: {output_dir}")

    # Stage 1: Train using the complete training data.

    model, feature_columns, category_levels = (
        train_final_model(output_dir)
    )

    # Stage 2: Only now load and evaluate the test data.

    test_df = load_test_data()

    metrics_df, predictions_df = evaluate_final_model(
        model,
        test_df,
        feature_columns,
        category_levels,
        output_dir
    )

    # Save final run configuration.

    final_config = {
        "variant": VARIANT,
        "objective": OBJECTIVE,
        "growth_policy": BEST_PARAMS["grow_policy"],
        "n_estimators": N_ESTIMATORS,
        "seed": SEED,
        "xgboost_version": xgb.__version__,
        "categorical_encoding": "Native categorical",
        "duplicate_weighting": "1 / sqrt(duplicate_count)",
        "zero_rule": (
            "TotalNights == 0 OR ReservedRoomType == 'P'"
        ),
        "final_test_evaluated": True,
        "output_directory": str(output_dir),
    }

    with open(
        output_dir / "final_run_config.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_config,
            file,
            indent=4
        )

    print("\n" + "=" * 80)
    print("FINAL PIPELINE COMPLETED")
    print("=" * 80)

    print(f"Output directory:\n{output_dir}")

    print("\nFinal test metrics:")
    print(
        metrics_df.loc[
            "XGBoost + zero-ADR override"
        ].to_string()
    )

if __name__ == "__main__":
    main()
