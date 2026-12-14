"""
Score every saved model on the test split and save MAE, RMSE and R² next to it.

    python evaluate_models.py                      all saved models
    python evaluate_models.py xgboost_baseline     only these model keys

"""

import json
import sys

import numpy as np
import pandas as pd

import inference
import model_store as store


def metrics(y, pred):
    error = y - pred
    return {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "R2": float(1 - np.sum(error ** 2) / np.sum((y - y.mean()) ** 2)),
    }


def check_same(built, saved, meta):
    a, b = inference.align(built, meta), inference.align(saved, meta)
    if len(a) != len(b):
        raise ValueError(f"row count differs: {len(a)} vs {len(b)}")
    bad = []
    for col in a.columns:
        if col in meta["categorical_columns"]:
            # Compare the text itself: XGBoost turns unseen categories into NaN,
            # and NaN never equals NaN.
            same = (built[col].astype(str).to_numpy() == saved[col].astype(str).to_numpy()).all()
        else:
            same = np.allclose(a[col].to_numpy(float), b[col].to_numpy(float))
        if not same:
            bad.append(col)
    if bad:
        raise ValueError(f"inference features differ from the test CSV in: {bad}")


def main():
    wanted = sys.argv[1:]
    paths = sorted(store.STORE_DIR.glob("*/*/metadata.json"))
    if wanted:
        paths = [p for p in paths if p.parent.parent.name in wanted]
    if not paths:
        raise SystemExit("No saved models found.")

    ctx = inference.context()
    y = ctx["test"]["ADR"].to_numpy(float)
    built = {}  # variant -> (base, features), shared by all model types
    failures = []

    for path in paths:
        model_key, variant = path.parent.parent.name, path.parent.name
        try:
            if variant not in built:
                built[variant] = inference.make_features(ctx["test_raw"], variant)
            base, features = built[variant]

            _, meta = inference.load_model(model_key, variant)
            saved = pd.read_csv(store.DATA_DIR / f"{variant}_test.csv", low_memory=False)
            check_same(features, saved, meta)
            if not np.allclose(saved["ADR"].to_numpy(float), y):
                raise ValueError("test ADR differs: check H2_CSV / cleaning.DATA_PATH")

            served, raw = inference.predict_features(model_key, variant, features, base)
            result = {
                "test_rows": len(y),
                "with_zero_rule": metrics(y, served),
                "without_zero_rule": metrics(y, raw),
            }
            with open(path.parent / "test_metrics.json", "w", encoding="utf-8") as file:
                json.dump(result, file, indent=4)

            m = result["with_zero_rule"]
            print(f"{model_key}/{variant}: MAE {m['MAE']:.4f}  "
                  f"RMSE {m['RMSE']:.4f}  R2 {m['R2']:.4f}")
        except Exception as error:
            failures.append(f"{model_key}/{variant}: {error}")
            print(f"{model_key}/{variant}: FAILED - {error}")

    # Summary of everything scored so far, including earlier runs.
    rows = []
    for path in sorted(store.STORE_DIR.glob("*/*/test_metrics.json")):
        with open(path, encoding="utf-8") as file:
            result = json.load(file)
        rows.append({
            "model_key": path.parent.parent.name,
            "variant": path.parent.name,
            **result["with_zero_rule"],
        })
    if rows:
        pd.DataFrame(rows).to_csv(store.STORE_DIR / "test_metrics.csv", index=False)

    if failures:
        print(f"\nFailures ({len(failures)}):")
        for line in failures:
            print(f"  - {line}")


if __name__ == "__main__":
    main()