"""
Add the tuned XGBoost model to the model store (no retraining).

Run from the Regression directory:
    python export_tuned_model.py
"""

import json
import shutil
from pathlib import Path

import pandas as pd
import xgboost as xgb

import model_store as store

SOURCE_DIR = Path(
    r"C:\Users\malak\Downloads\Ml proj\MLprojectTeam2\Regression"
    r"\final_model_results\combo_country10_segment_customer_20261210_211425"
)
SOURCE_MODEL = "final_xgb_model.ubj"
SOURCE_METADATA = "model_metadata.json"
SOURCE_TEST_METRICS = "test_metrics.csv"

MODEL_KEY = "xgboost_tuned"


def load_test_metrics():
    path = SOURCE_DIR / SOURCE_TEST_METRICS
    if not path.exists():
        return None
    return pd.read_csv(path).set_index("Prediction_Strategy").to_dict("index")


def check_features(model_path, feature_columns):
    booster = xgb.Booster()
    booster.load_model(str(model_path))
    names = booster.feature_names
    if names is not None and names != feature_columns:
        raise ValueError("Model features do not match the metadata feature list.")


def main():
    with open(SOURCE_DIR / SOURCE_METADATA, encoding="utf-8") as file:
        source = json.load(file)

    variant = source["variant"]
    info = store.load_variant_options().get(variant, {})

    folder = store.model_dir(MODEL_KEY, variant)
    folder.mkdir(parents=True, exist_ok=True)

    shutil.copy2(SOURCE_DIR / SOURCE_MODEL, folder / "model.ubj")
    check_features(folder / "model.ubj", source["feature_columns"])

    metadata = {
        **source,
        "model_type": "xgboost",
        "stage": "tuned",
        "model_file": "model.ubj",
        "test_group": info.get("test_group"),
        "note": info.get("note", ""),
        "target_transform": "none",
        "n_trees": source["n_estimators"],
        "zero_rule": store.ZERO_RULE,
        "test_metrics": load_test_metrics(),
    }
    store.write_metadata(folder, metadata)
    store.write_manifest()

    print(f"Saved tuned model for variant: {variant}")
    print(f"Folder: {folder}")


if __name__ == "__main__":
    main()