"""
Turn raw booking rows into the features of any saved model, and predict ADR.

It reuses cleaning.py and variants.py, so the GUI gets exactly the same feature
engineering as training. Everything that is "learned" (modes, top-k lists,
frequencies, interaction levels) is fitted on the training split only.

    import inference
    inference.predict_one("xgboost_baseline", "base", form_dict)

The raw H2.csv is read from the H2_CSV environment variable if set,
otherwise from cleaning.DATA_PATH.
"""

import functools
import json
import os

import numpy as np
import pandas as pd
import xgboost

import cleaning
import model_store as store
import variants as V  # rename if your variants file has another name

MISSING_TOKEN = "__MISSING__"

NUMERIC_RAW = [
    "IsCanceled", "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Babies", "IsRepeatedGuest", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "BookingChanges", "DaysInWaitingList",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
]
TEXT_RAW = [
    "ArrivalDateMonth", "Children", "Meal", "Country", "MarketSegment",
    "DistributionChannel", "ReservedRoomType", "AssignedRoomType",
    "DepositType", "Agent", "Company", "CustomerType",
]
# Columns the form does not need to ask for.
FORM_DEFAULTS = {
    "IsCanceled": 0,
    "Babies": 0,
    "BookingChanges": 0,
    "Agent": "NULL",
    "Company": "NULL",
    "ReservationStatus": "Check-Out",
}


@functools.lru_cache(maxsize=1)
def context():
    """Rebuild the training split once and keep it in memory."""
    path = os.environ.get("H2_CSV", cleaning.DATA_PATH)
    raw = cleaning.add_group_id(cleaning.load_raw(path))
    train_raw, test_raw = cleaning.group_train_test_split(raw)
    train, test, params, _ = cleaning.build_base(train_raw, test_raw)
    return {
        "train": train, "test": test, "params": params,
        "train_raw": train_raw, "test_raw": test_raw,
        "variants": V.all_variants(),
    }


@functools.lru_cache(maxsize=None)
def load_model(model_key, variant):
    folder = store.model_dir(model_key, variant)
    with open(folder / "metadata.json", encoding="utf-8") as file:
        meta = json.load(file)

    if meta["model_type"] == "xgboost":
        model = xgboost.XGBRegressor(enable_categorical=True)
    else:
        from catboost import CatBoostRegressor
        model = CatBoostRegressor()
    model.load_model(str(folder / meta["model_file"]))

    # Older metadata (e.g. a tuned export) may not list categories:
    # recover them from the variant's training CSV.
    cats = meta.get("categorical_columns")
    levels = meta.get("category_levels")
    if cats is None or (meta["model_type"] == "xgboost" and levels is None):
        ref = pd.read_csv(store.DATA_DIR / f"{variant}_train.csv", low_memory=False)
        ref = ref[meta["feature_columns"]]
        if cats is None:
            cats = ref.select_dtypes(
                include=["object", "string", "category"]).columns.tolist()
        levels = {c: ref[c].astype("category").cat.categories.tolist() for c in cats}

    meta["categorical_columns"] = cats
    meta["category_levels"] = levels
    return model, meta


def align(features, meta):
    """Put columns in the model's order with the model's dtypes."""
    missing = [c for c in meta["feature_columns"] if c not in features.columns]
    if missing:
        raise ValueError(f"Features missing for this model: {missing}")

    X = features[meta["feature_columns"]].reset_index(drop=True).copy()
    for col in X.columns:
        if col not in meta["categorical_columns"]:
            X[col] = pd.to_numeric(X[col])
            continue
        values = X[col].astype("string").fillna(MISSING_TOKEN).astype(str)
        if meta["model_type"] == "xgboost":
            # A category never seen in training becomes "missing".
            X[col] = pd.Categorical(values, categories=meta["category_levels"][col])
        else:
            X[col] = values
    return X


def make_features(raw_rows, variant):
    """raw_rows (with RowID) -> (base features, variant features)."""
    ctx = context()
    base = cleaning.transform_new(raw_rows, ctx["params"])
    _, features = ctx["variants"][variant].build(
        ctx["train"], base, {"train": ctx["train_raw"], "test": raw_rows}
    )
    return base, features


def predict_features(model_key, variant, features, base):
    model, meta = load_model(model_key, variant)
    pred = np.asarray(model.predict(align(features, meta)), dtype=float)
    if meta.get("target_transform") == "log1p":
        pred = np.expm1(pred)
    raw_pred = np.clip(pred, 0, None)

    # Zero rule, read from the BASE features (some variants drop these columns).
    zero = (
        base["TotalNights"].eq(0)
        | base["ReservedRoomType"].eq("P")
        | base["AssignedRoomType"].eq("P")
    ).to_numpy(bool)
    return np.where(zero, 0.0, raw_pred), raw_pred


def form_to_raw(form):
    """One GUI form dict -> one row shaped like H2.csv."""
    row = dict(FORM_DEFAULTS)
    row.update({k: v for k, v in form.items() if v is not None and v != ""})

    if str(row["Agent"]).strip() == "No Agent":
        row["Agent"] = "NULL"
    if str(row["Company"]).strip() == "No Company":
        row["Company"] = "NULL"

    required = [c for c in NUMERIC_RAW + TEXT_RAW if c not in row]
    if required:
        raise ValueError(f"Please fill in: {', '.join(required)}")

    for col in NUMERIC_RAW:
        row[col] = pd.to_numeric(row[col])
        if row[col] < 0:
            raise ValueError(f"{col} cannot be negative.")
    for col in TEXT_RAW:
        row[col] = str(row[col]).strip()

    frame = pd.DataFrame([row])
    frame.insert(0, "RowID", 0)
    return frame


def predict_one(model_key, variant, form):
    raw_row = form_to_raw(form)
    base, features = make_features(raw_row, variant)
    pred, _ = predict_features(model_key, variant, features, base)
    return float(pred[0])