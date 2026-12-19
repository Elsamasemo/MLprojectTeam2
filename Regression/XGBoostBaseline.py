import json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. CONFIGURATION

DATA_DIR = Path(r"C:\Users\malak\Downloads\cleaned")
N_SPLITS = 5
RANDOM_STATE = 42
# ENCODINGS = [
#     "native",
#     "onehot",
# ]
ENCODINGS = ["native"]

# Target encoding smoothing:
# Controls how much category means are shrunk toward
# the overall training-fold target mean.
#TARGET_SMOOTHING = 20 #moderate the target encoding for smal freq cat
MODEL_PARAMS = {
    "objective": "reg:squarederror", #loss func
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": RANDOM_STATE,
    "n_jobs": -1, #	Use available CPU threads
    "tree_method": "hist"
}

# 2. PREPARE DATA

def prepare_data(df):
    y = df["ADR"].copy()
    X = df.drop(
        columns=[
            "ADR",
            "RowID",
            "GroupID",
            "SampleWeight"
        ],
        errors="ignore"
    ).copy()
    groups = df["GroupID"].copy()
    return X, y, groups

def get_column_types(X):
    categorical_cols = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric_cols = [col for col in X.columns if col not in categorical_cols]
    return numeric_cols, categorical_cols

# 3. DUPLICATE WEIGHTS

def calculate_duplicate_weights(X):
    # Duplicate detection uses model input features only.
    # ADR, RowID and GroupID are excluded.
    ids = X.groupby(
        list(X.columns),
        sort=False,
        dropna=False,
        observed=True).ngroup() #include only combinations that i have, don't generate
    counts = ids.map(ids.value_counts()) #maps each row to count of its group.
    weights = 1 / np.sqrt(counts)
    return weights.to_numpy(dtype=float)

# 4. ZERO ADR RULE

def get_zero_mask(base_rows):
    return (base_rows["TotalNights"].eq(0)|base_rows["ReservedRoomType"].eq("P"))

def apply_zero_rule(predictions, base_rows):#base rows:cleaned test data that be predicted
    predictions = np.maximum(np.asarray(predictions, dtype=float),0)
    zero_mask = get_zero_mask(base_rows).to_numpy()#converts that Series into a NumPy Boolean array,
    #because predictions now numpy array
    predictions[zero_mask] = 0
    return predictions

# 5. CREATE XGBOOST MODEL

def create_xgb(enable_categorical=False):#just return the configurations not train yet
    return XGBRegressor(
        **MODEL_PARAMS,
        enable_categorical=enable_categorical)#true for native, false for other

# 6. ENCODING
# 6.1 Native Categorical Encoding
def encode_native(X_train, X_val):
    X_train = X_train.copy()
    X_val = X_val.copy()
    _, categorical_cols = get_column_types(X_train) #numerical ignored
    for col in categorical_cols:
        train_values = X_train[col].astype("category") #not normal string
        categories = train_values.cat.categories #built-in func return the cats
        X_train[col] = train_values #just convert datatypes
        X_val[col] = pd.Categorical(X_val[col],categories=categories) #cat param ensures same cat in train and val, if diff put null
    return X_train, X_val

# 6.2 One-Hot Encoding
def encode_onehot(X_train, X_val):
    numeric_cols, categorical_cols = get_column_types(X_train)
    transformers = [] #instruction will be applied
    if numeric_cols:
        transformers.append(("numeric","passthrough",numeric_cols))
                              #name        op           apply on
    if categorical_cols:                                 # don't raise error     store large no. of zeros more efficient
        transformers.append(("categorical",OneHotEncoder( handle_unknown="ignore",sparse_output=True),categorical_cols))
    preprocessor = ColumnTransformer(transformers=transformers,remainder="drop" ) #prepare
    X_train_encoded = preprocessor.fit_transform(X_train)
    X_val_encoded = preprocessor.transform(X_val)
    return X_train_encoded, X_val_encoded

# 6.3 Group-Aware Target Encoding
# def calculate_target_mapping(X, y, col):
#     temp = pd.DataFrame({
#         "category": X[col].astype("string").fillna("__MISSING__"),
#         "target": np.asarray(y, dtype=float)
#     })
#     stats = temp.groupby(
#         "category",
#         observed=True
#     )["target"].agg(["mean", "count"])
#     global_mean = float(np.mean(y))
#     # Smoothed category mean.
#     mapping = (
#         stats["mean"] * stats["count"]
#         +
#         TARGET_SMOOTHING * global_mean
#     ) / (
#         stats["count"] + TARGET_SMOOTHING
#     )
#     return mapping, global_mean
#
# def apply_target_mapping(X, col, mapping, global_mean):
#     values = (
#         X[col]
#         .astype("string")
#         .fillna("__MISSING__")
#     )
#     return (
#         values
#         .map(mapping)
#         .fillna(global_mean)
#         .astype(float)
#     )
#
# def encode_target(X_train, X_val, y_train, groups_train):
#     numeric_cols, categorical_cols = get_column_types(X_train)
#     X_train_encoded = X_train[numeric_cols].copy()
#     X_val_encoded = X_val[numeric_cols].copy()
#     if not categorical_cols:
#         return X_train_encoded, X_val_encoded
#
#     # Internal GroupKFold cross-fitting for training rows
#     unique_groups = groups_train.nunique()
#     inner_splits = min(5, unique_groups)
#     if inner_splits < 2:
#         raise ValueError(
#             "Not enough groups for target encoding cross-fitting."
#         )
#     inner_cv = GroupKFold(
#         n_splits=inner_splits
#     )
#     train_encoded = pd.DataFrame(
#         index=X_train.index,
#         columns=categorical_cols,
#         dtype=float
#     )
#     for inner_train_idx, inner_val_idx in inner_cv.split(
#         X_train,
#         y_train,
#         groups_train
#     ):
#         X_inner_train = X_train.iloc[inner_train_idx]
#         X_inner_val = X_train.iloc[inner_val_idx]
#         y_inner_train = y_train.iloc[inner_train_idx]
#         for col in categorical_cols:
#             mapping, global_mean = calculate_target_mapping(
#                 X_inner_train,
#                 y_inner_train,
#                 col
#             )
#             train_encoded.iloc[
#                 inner_val_idx,
#                 train_encoded.columns.get_loc(col)
#             ] = apply_target_mapping(
#                 X_inner_val,
#                 col,
#                 mapping,
#                 global_mean
#             ).to_numpy()
#
#     # Validation encoding:
#     # Learn mappings using the entire outer training fold.
#     val_encoded = pd.DataFrame(
#         index=X_val.index,
#         columns=categorical_cols,
#         dtype=float
#     )
#     for col in categorical_cols:
#         mapping, global_mean = calculate_target_mapping(
#             X_train,
#             y_train,
#             col
#         )
#         val_encoded[col] = apply_target_mapping(
#             X_val,
#             col,
#             mapping,
#             global_mean
#         )
#     X_train_encoded = pd.concat(
#         [X_train_encoded, train_encoded],
#         axis=1
#     )
#     X_val_encoded = pd.concat(
#         [X_val_encoded, val_encoded],
#         axis=1
#     )
#     return X_train_encoded, X_val_encoded

# 7. ALIGN AND VALIDATE VARIANT DATA

def load_variant(name, base_df):#validate each variant has same rows to be fair
    path = DATA_DIR / f"{name}_train.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing variant file: {path}")
    variant_df = pd.read_csv(path,low_memory=False)
    if variant_df["RowID"].duplicated().any():
        raise ValueError(f"{name}: duplicate RowIDs found.")
    if base_df["RowID"].duplicated().any():
        raise ValueError("Base dataset contains duplicate RowIDs.")
    if (len(variant_df) != len(base_df)
        or set(variant_df["RowID"]) != set(base_df["RowID"])):
        raise ValueError(f"{name}: rows differ from base dataset.")
    # Align variant rows with base rows.
    variant_df = (variant_df.set_index("RowID").loc[base_df["RowID"]].reset_index())
    # Check target alignment.
    if not np.allclose(variant_df["ADR"],base_df["ADR"]):
        raise ValueError(f"{name}: ADR mismatch.")
    # Check group alignment.
    if not np.array_equal(variant_df["GroupID"],base_df["GroupID"]):
        raise ValueError(f"{name}: GroupID mismatch.")
    return variant_df

# 8. EVALUATE ONE VARIANT + ONE ENCODING

def evaluate_variant(
    variant_name,
    encoding,
    base_df,
    splits,
    is_log=False
):
    print("\n" + "=" * 75)
    print(f"Variant : {variant_name}")
    print(f"Encoding: {encoding}")
    print("=" * 75)
    variant_df = load_variant(
        variant_name,
        base_df
    )
    X, y, groups = prepare_data(variant_df)
    oof_predictions = np.full(
        len(variant_df),
        np.nan
    )
    fold_results = []
    for fold, (train_idx, val_idx) in enumerate(splits, 1):
        print(f"\nFold {fold}")
        X_train = X.iloc[train_idx].copy()
        X_val = X.iloc[val_idx].copy()
        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]
        groups_train = groups.iloc[train_idx]
        # Duplicate weights: training fold only
        weights = calculate_duplicate_weights(
            X_train
        )
        # Target transformation
        if is_log:
            y_fit = np.log1p(y_train)
        else:
            y_fit = y_train
        # Encoding
        if encoding == "native":
            X_train_encoded, X_val_encoded = encode_native(
                X_train,
                X_val
            )
            model = create_xgb(
                enable_categorical=True
            )
        elif encoding == "onehot":
            X_train_encoded, X_val_encoded = encode_onehot(
                X_train,
                X_val
            )
            model = create_xgb()
        # elif encoding == "target":
        #     X_train_encoded, X_val_encoded = encode_target(
        #         X_train,
        #         X_val,
        #         y_fit,
        #         groups_train
        #     )
        #     model = create_xgb()
        else:
            raise ValueError(
                f"Unknown encoding: {encoding}"
            )
        # Model training
        model.fit(
            X_train_encoded,
            y_fit,
            sample_weight=weights
        )
        # Prediction
        predictions = model.predict(
            X_val_encoded
        )
        # Reverse target transformation.
        if is_log:
            predictions = np.expm1(predictions)

        # Zero-ADR rule

        base_val_rows = base_df.iloc[val_idx]
        predictions = apply_zero_rule(
            predictions,
            base_val_rows
        )
        # Save OOF predictions.
        oof_predictions[val_idx] = predictions
        # Fold metrics
        mae = mean_absolute_error(
            y_val,
            predictions
        )
        rmse = np.sqrt(
            mean_squared_error(
                y_val,
                predictions
            )
        )
        r2 = r2_score(
            y_val,
            predictions
        )
        fold_results.append({
            "Variant": variant_name,
            "Encoding": encoding,
            "Fold": fold,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "Train Rows": len(train_idx),
            "Validation Rows": len(val_idx)
        })
        print(
            f"MAE={mae:.4f} | "
            f"RMSE={rmse:.4f} | "
            f"R2={r2:.4f}"
        )
    # OVERALL OUT-OF-FOLD METRICS
    if np.isnan(oof_predictions).any():
        raise ValueError(
            f"{variant_name} ({encoding}): "
            "Some rows have no OOF predictions."
        )
    overall_mae = mean_absolute_error(
        y,
        oof_predictions
    )
    overall_rmse = np.sqrt(
        mean_squared_error(
            y,
            oof_predictions
        )
    )
    overall_r2 = r2_score(
        y,
        oof_predictions
    )
    fold_df = pd.DataFrame(fold_results)
    summary = {
        "Variant": variant_name,
        "Encoding": encoding,
        "Train Rows": len(variant_df),
        "OOF_MAE": overall_mae,
        "OOF_RMSE": overall_rmse,
        "OOF_R2": overall_r2,
        "Mean_Fold_MAE": fold_df["MAE"].mean(),
        "Std_Fold_MAE": fold_df["MAE"].std(ddof=0),
        "Mean_Fold_RMSE": fold_df["RMSE"].mean(),
        "Mean_Fold_R2": fold_df["R2"].mean()
    }
    print("\nOverall OOF Results:")
    print(
        f"MAE : {overall_mae:.4f}\n"
        f"RMSE: {overall_rmse:.4f}\n"
        f"R2  : {overall_r2:.4f}"
    )
    return summary, fold_results

# 9. CREATE COMMON CV SPLITS

def create_common_splits():
    base_df = pd.read_csv(
        DATA_DIR / "base_train.csv",
        low_memory=False
    )
    X, y, groups = prepare_data(base_df)
    cv = GroupKFold(
        n_splits=N_SPLITS
    )
    splits = list(
        cv.split(X, y, groups)
    )
    print("\nCommon GroupKFold splits created.")
    for fold, (train_idx, val_idx) in enumerate(splits, 1):
        train_groups = set(
            groups.iloc[train_idx]
        )
        val_groups = set(
            groups.iloc[val_idx]
        )
        if train_groups.intersection(val_groups):
            raise ValueError(
                f"Group leakage detected in fold {fold}."
            )
        print(
            f"Fold {fold}: "
            f"Train={len(train_idx)}, "
            f"Validation={len(val_idx)}"
        )
    return base_df, splits

# 10. RUN ALL VARIANTS WITH ALL ENCODINGS

def run_all_experiments():
    base_df, splits = create_common_splits()
    options_path = DATA_DIR / "variant_options.json"
    if not options_path.exists():
        raise FileNotFoundError(
            "variant_options.json not found. "
            "Run variants.py first."
        )
    with open(options_path, "r") as f:
        variant_options = json.load(f)
    # variant_names = list(variant_options.keys())
    # if not variant_names:
    #     raise ValueError(
    #         "No variants found in variant_options.json."
    #     )
    # Run combinations only; skip all individual variants.
    variant_names = [
        name
        for name in variant_options.keys()
        if name.startswith("combo_")
    ]

    if not variant_names:
        raise ValueError(
            "No combination variants found in variant_options.json. "
            "Check COMBOS in variants.py and run variants.py first."
        )

    print("\nEligible combinations:")
    for name in variant_names:
        print(" -", name)
    print("\nEligible variants:", len(variant_names))
    print("Encoding strategies:", len(ENCODINGS))
    total_experiments = (
        len(variant_names) * len(ENCODINGS)
    )
    print(
        "Total experiments:",
        total_experiments
    )
    results = []
    all_fold_results = []
    experiment_number = 0
    for variant_name in variant_names:
        # Read variant-specific options.
        options = variant_options[variant_name].get(
            "options",
            {}
        )
        is_log = options.get(
            "log_target",
            False
        )
        for encoding in ENCODINGS:
            experiment_number += 1
            print("\n" + "#" * 80)
            print(
                f"EXPERIMENT {experiment_number}/{total_experiments}"
            )
            print("#" * 80)
            summary, fold_results = evaluate_variant(
                variant_name,
                encoding,
                base_df,
                splits,
                is_log=is_log
            )
            results.append(summary)
            all_fold_results.extend(fold_results)

    # Tracking tables
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by="OOF_MAE",
        ascending=True
    ).reset_index(drop=True)
    folds_df = pd.DataFrame(
        all_fold_results
    )
    # Preserve previous experiment results
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )
    output_dir = (
        DATA_DIR
        / "variant_encoding_runs"
        / timestamp
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )
    results_df.to_csv(
        output_dir / "experiment_summary.csv",
        index=False
    )
    folds_df.to_csv(
        output_dir / "experiment_fold_results.csv",
        index=False
    )

    # Best encoding for each variant
    best_encoding_per_variant = (
        results_df
        .sort_values("OOF_MAE")
        .groupby("Variant", as_index=False)
        .first()
        .sort_values("OOF_MAE")
    )
    best_encoding_per_variant.to_csv(
        output_dir / "best_encoding_per_variant.csv",
        index=False
    )
    # Best variants for each encoding
    best_variant_per_encoding = (
        results_df
        .sort_values("OOF_MAE")
        .groupby("Encoding", as_index=False)
        .first()
        .sort_values("OOF_MAE")
    )
    best_variant_per_encoding.to_csv(
        output_dir / "best_variant_per_encoding.csv",
        index=False
    )

    # Save experiment configuration
    run_config = {
        "n_splits": N_SPLITS,
        "random_state": RANDOM_STATE,
        "encodings": ENCODINGS,
       # "target_smoothing": TARGET_SMOOTHING,
        "model_params": MODEL_PARAMS,
        "duplicate_weighting": "1 / sqrt(duplicate_count)",
        "duplicate_count_scope": "Training fold only",
        "zero_rule": (
            "TotalNights == 0 OR ReservedRoomType == 'P'"
        ),
      #  "target_encoding_cross_validation": "GroupKFold",
        "final_test_evaluated": False,
        "number_of_variants": len(variant_names),
        "number_of_experiments": total_experiments
    }
    with open(
        output_dir / "run_config.json",
        "w"
    ) as f:
        json.dump(
            run_config,
            f,
            indent=4
        )

    # Final report
    print("\n" + "=" * 90)
    print("FEATURE VARIANT + ENCODING COMPARISON")
    print("=" * 90)
    print(
        results_df.to_string(index=False)
    )
    print("\nBest encoding for each variant:")
    print(
        best_encoding_per_variant.to_string(index=False)
    )
    print("\nBest variant for each encoding:")
    print(
        best_variant_per_encoding.to_string(index=False)
    )
    print("\nResults saved in:")
    print(output_dir)
    return (
        results_df,
        folds_df,
        output_dir
    )

if __name__ == "__main__":
    results, fold_results, output_dir = (
        run_all_experiments()
    )