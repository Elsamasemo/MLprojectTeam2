
import functools
import json
import sys
import time
from pathlib import Path

import catboost
import numpy as np
import pandas as pd
import xgboost
from catboost import CatBoostRegressor
from xgboost import XGBRegressor

import model_store as store

SEED = 42

ZERO_RULE_VARIANTS = {"zero_rules", "zero_two_stage"}

EXCLUDED_COMBOS = {
    "combo_agent30_country20",
    "combo_agent30_segcust",
    "combo_agent30_country20_segcust",
    "combo_agent30_country20_segcust_season",
    "combo_agent30_country20_segcust_noassigned",
    "combo_best_all",
    "combo_top3",
    "combo_top5",
    "combo_top10",
}

# The baseline runners ignore these options, so the data and model equal "base".
IDENTICAL_TO_BASE = {"agent_target_encoding", "agent_native_categorical"}

# Leakage checks, not usable as GUI inputs.
LEAKAGE_CHECKS = {"sanity_add_IsCanceled", "sanity_add_ReservationStatus"}

SKIPPED_VARIANTS = (
    ZERO_RULE_VARIANTS | EXCLUDED_COMBOS | IDENTICAL_TO_BASE | LEAKAGE_CHECKS
)

# CatBoost takes about 20 minutes per variant: base plus the top 9 by XGBoost OOF_MAE.
CATBOOST_VARIANTS = [
    "base",
    "combo_freq_company5_segment_month",
    "combo_country10_company5_segment_month",
    "combo_country10_company5_assigned_segment_month",
    "combo_country10_segment_customer",
    "combo_country10_season_segment_month",
    "combo_country10_company5_segment_customer",
    "combo_country10_company5",
    "combo_freq_segment_month",
    "combo_country10_assigned_segment_month",
]

ID_COLUMNS = {"ADR", "RowID", "GroupID", "SampleWeight"}

XGB_PARAMS = {
    "objective": "reg:squarederror",
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": SEED,
    "n_jobs": -1,
    "tree_method": "hist",
    "enable_categorical": True,
}

CATBOOST_PARAMS = {
    "learning_rate": 0.03,
    "depth": 8,
    "l2_leaf_reg": 3,
    "loss_function": "MAE",
    "eval_metric": "MAE",
    "random_seed": SEED,
    "verbose": False,
    "allow_writing_files": False,
    "thread_count": -1,
}
CATBOOST_CONFIG_GLOB = (
    "catboost_baseline_results/combo_country10_segment_customer_*/run_config.json"
)
MISSING_TOKEN = "__MISSING__"

XGB_CATEGORICAL_TYPES = ["object", "string", "category"]
CATBOOST_CATEGORICAL_TYPES = ["object", "string", "category", "bool"]


def load_training_data(variant):
    path = store.DATA_DIR / f"{variant}_train.csv"
    df = pd.read_csv(path, low_memory=False)

    missing = {"ADR", "RowID", "GroupID"} - set(df.columns)
    if missing:
        raise ValueError(f"missing columns {sorted(missing)}")
    if df.isna().any().any():
        raise ValueError("training data contains missing values")

    features = [col for col in df.columns if col not in ID_COLUMNS]
    return df[features].copy(), df["ADR"].astype(float), df["GroupID"]


def duplicate_weights(X):
    ids = X.groupby(
        list(X.columns), sort=False, dropna=False, observed=True
    ).ngroup()
    counts = ids.map(ids.value_counts())
    return 1.0 / np.sqrt(counts.to_numpy(dtype=float))


def common_metadata(model_type, variant, info, X, categorical, log_target):
    return {
        "model_type": model_type,
        "stage": "baseline",
        "variant": variant,
        "test_group": info.get("test_group"),
        "note": info.get("note", ""),
        "target": "ADR",
        "target_transform": "log1p" if log_target else "none",
        "feature_columns": X.columns.tolist(),
        "categorical_columns": categorical,
        "training_rows": len(X),
        "duplicate_weighting": "1 / sqrt(duplicate_count)",
        "zero_rule": store.ZERO_RULE,
        "negative_prediction_handling": "Predictions clipped at zero",
    }


def save_xgboost(variant, X, y, groups, info, folder):
    log_target = bool(info.get("options", {}).get("log_target", False))
    weights = duplicate_weights(X)

    categorical = X.select_dtypes(include=XGB_CATEGORICAL_TYPES).columns.tolist()
    X_fit = X.copy()
    levels = {}
    for col in categorical:
        X_fit[col] = X_fit[col].astype("category")
        levels[col] = X_fit[col].cat.categories.tolist()

    model = XGBRegressor(**XGB_PARAMS)
    model.fit(
        X_fit,
        np.log1p(y) if log_target else y,
        sample_weight=weights,
        verbose=False,
    )
    model.save_model(str(folder / "model.ubj"))

    metadata = common_metadata("xgboost", variant, info, X, categorical, log_target)
    metadata.update({
        "model_file": "model.ubj",
        "objective": XGB_PARAMS["objective"],
        "n_trees": XGB_PARAMS["n_estimators"],
        "hyperparameters": XGB_PARAMS,
        "category_levels": levels,
        "xgboost_version": xgboost.__version__,
    })
    return metadata


def prepare_catboost_features(X, categorical):
    X = X.copy()
    for col in categorical:
        X[col] = X[col].fillna(MISSING_TOKEN).astype(str)
    return X


@functools.lru_cache(maxsize=None)
def catboost_iterations():
    folder = Path(__file__).resolve().parent
    paths = sorted(folder.glob(CATBOOST_CONFIG_GLOB))
    if not paths:
        raise FileNotFoundError(
            f"No CatBoost run_config.json found matching {CATBOOST_CONFIG_GLOB}"
        )
    with open(paths[-1], encoding="utf-8") as file:
        return int(round(json.load(file)["Mean_Best_Iteration"]))


def save_catboost(variant, X, y, groups, info, folder):
    iterations = catboost_iterations()
    categorical = X.select_dtypes(include=CATBOOST_CATEGORICAL_TYPES).columns.tolist()
    X_prepared = prepare_catboost_features(X, categorical)

    params = {**CATBOOST_PARAMS, "iterations": iterations}
    model = CatBoostRegressor(**params)
    model.fit(
        X_prepared,
        y,
        cat_features=categorical,
        sample_weight=duplicate_weights(X_prepared),
        verbose=500,
    )
    model.save_model(str(folder / "model.cbm"))

    metadata = common_metadata("catboost", variant, info, X, categorical, False)
    metadata.update({
        "model_file": "model.cbm",
        "objective": CATBOOST_PARAMS["loss_function"],
        "n_trees": iterations,
        "iteration_source": (
            "Mean_Best_Iteration of the combo_country10_segment_customer "
            "CatBoost CV run, used for every variant"
        ),
        "hyperparameters": params,
        "missing_category_token": MISSING_TOKEN,
        "catboost_version": catboost.__version__,
    })
    return metadata


MODELS = {
    "xgboost_baseline": save_xgboost,
    "catboost_baseline": save_catboost,
}


def supports(model_key, variant, info):
    if model_key != "catboost_baseline":
        return True
    log_target = info.get("options", {}).get("log_target", False)
    return variant in CATBOOST_VARIANTS and not log_target


def selected_models():
    names = sys.argv[1:]
    if not names:
        return MODELS
    chosen = {
        key: save for key, save in MODELS.items() if key.split("_")[0] in names
    }
    if not chosen:
        raise SystemExit("Unknown model name. Use: xgboost, catboost")
    return chosen


def main():
    models = selected_models()
    options = store.load_variant_options()
    variants = [name for name in options if name not in SKIPPED_VARIANTS]

    print(f"Variants to process: {len(variants)}")
    print(f"Models: {', '.join(models)}")
    if "catboost_baseline" in models:
        unknown = [name for name in CATBOOST_VARIANTS if name not in options]
        if unknown:
            raise SystemExit(f"CATBOOST_VARIANTS has unknown variants: {unknown}")
        print(f"CatBoost variants: {len(CATBOOST_VARIANTS)}")
        print(f"CatBoost iterations: {catboost_iterations()}")
    print(f"Output: {store.STORE_DIR}\n")

    failures = []

    for number, variant in enumerate(variants, start=1):
        info = options[variant]
        print(f"[{number}/{len(variants)}] {variant}")

        try:
            X, y, groups = load_training_data(variant)
        except Exception as error:
            failures.append(f"{variant}: {error}")
            print(f"  failed to load data: {error}")
            continue

        for model_key, save_model in models.items():
            if not supports(model_key, variant, info):
                continue
            if store.is_saved(model_key, variant):
                print(f"  {model_key}: already saved")
                continue

            folder = store.model_dir(model_key, variant)
            folder.mkdir(parents=True, exist_ok=True)
            started = time.perf_counter()

            try:
                metadata = save_model(variant, X, y, groups, info, folder)
                store.write_metadata(folder, metadata)
                print(f"  {model_key}: saved ({time.perf_counter() - started:.0f}s)")
            except Exception as error:
                failures.append(f"{model_key}/{variant}: {error}")
                print(f"  {model_key}: FAILED - {error}")

    manifest = store.write_manifest()
    print(f"\nModels in store: {len(manifest)}")
    print(f"Manifest: {store.STORE_DIR / 'manifest.csv'}")

    if failures:
        print(f"\nFailures ({len(failures)}):")
        for line in failures:
            print(f"  - {line}")


if __name__ == "__main__":
    main()