from pathlib import Path
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

DATA_DIR = Path(r"C:\Users\malak\Downloads\cleaned")

TARGET = "ADR"
GROUP_COL = "GroupID"

RANDOM_STATE = 42

VARIANT = "combo_agent20_company_country"


BEST_PARAMS = {
    "n_estimators": 1000,
    "learning_rate": 0.025,
    "max_depth": 13,
    "min_child_weight": 1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0
}

# ============================================================
# 2. CREATE MODEL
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

# =========================
# 3. LOAD TRAIN AND TEST DATA
# =========================

train_path = DATA_DIR / f"{VARIANT}_train.csv"
test_path = DATA_DIR / f"{VARIANT}_test.csv"

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)


# =========================
# 4. VALIDATE DATA
# =========================

required_columns = [TARGET, GROUP_COL, "RowID"]

for col in required_columns:
    if col not in train_df.columns:
        raise ValueError(f"{col} is missing from training data.")

    if col not in test_df.columns:
        raise ValueError(f"{col} is missing from test data.")


# Check that train and test have the same feature columns
excluded_columns = [TARGET, "RowID", GROUP_COL, "SampleWeight"]

train_features = train_df.drop(
    columns=excluded_columns, errors="ignore"
).columns.tolist()

test_features = test_df.drop(
    columns=excluded_columns, errors="ignore"
).columns.tolist()

if train_features != test_features:
    raise ValueError("Train and test feature columns do not match.")


# Check for group leakage
overlapping_groups = set(train_df[GROUP_COL]) & set(test_df[GROUP_COL])

if overlapping_groups:
    raise ValueError(
        f"Data leakage detected: {len(overlapping_groups)} groups overlap."
    )

print("All validation checks passed.")
print("No group overlap between train and test.")

# =========================
# 5. PREPARE DATA
# =========================

X_train = train_df.drop(
    columns=[TARGET, "RowID", GROUP_COL, "SampleWeight"],
    errors="ignore"
)

y_train = train_df[TARGET]

X_test = test_df.drop(
    columns=[TARGET, "RowID", GROUP_COL, "SampleWeight"],
    errors="ignore"
)

y_test = test_df[TARGET]


# =========================
# 6. TRAIN FINAL MODEL
# =========================

model = create_model(X_train, BEST_PARAMS)

print("\nTraining final model...")
model.fit(X_train, y_train)

print("Training completed.")


# =========================
# 7. EVALUATE ON TEST SET
# =========================

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n===== FINAL TEST RESULTS =====")
print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2:   {r2:.4f}")


# =========================
# 8. SAVE PREDICTIONS
# =========================

predictions_df = pd.DataFrame({
    "RowID": test_df["RowID"],
    "Actual_ADR": y_test,
    "Predicted_ADR": y_pred,
    "Absolute_Error": np.abs(y_test - y_pred)
})

predictions_df.to_csv(
    DATA_DIR / f"{VARIANT}_test_predictions.csv",
    index=False
)


# Save summary metrics
metrics_df = pd.DataFrame([{
    "Variant": VARIANT,
    "MAE": mae,
    "RMSE": rmse,
    "R2": r2
}])

metrics_df.to_csv(
    DATA_DIR / f"{VARIANT}_final_test_metrics.csv",
    index=False
)

print("\nPredictions and metrics saved successfully.")