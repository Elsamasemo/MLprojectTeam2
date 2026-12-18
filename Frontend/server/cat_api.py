"""CatBoost-only API (baseline now, tuned later). Same shape as xgb_api.py.

Put this next to main.py, then add in main.py, next to the xgb router:
    from cat_api import router as cat_router
    app.include_router(cat_router)

Models are read from saved_models/catboost_baseline/<variant>/ and, once exported,
saved_models/catboost_tuned/<variant>/. A stage with no saved models returns [].
"""
import json
import sys
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException

REGRESSION_DIR = Path(r"C:\Users\malak\Downloads\Ml proj\MLprojectTeam2\Regression")
if str(REGRESSION_DIR) not in sys.path:
    sys.path.append(str(REGRESSION_DIR))

import inference  # noqa: E402
import model_store as store  # noqa: E402
from variant_descriptions import describe  # noqa: E402

# Optional CSVs (for example CV scores): cat_baseline*.csv and cat_tuned*.csv
RESULTS_DIR = Path(__file__).parent / "regression_results"
STAGES = ("baseline", "tuned", "symmetrictree", "depthwise", "lossguide")
BASELINE_REFERENCE = "base"

router = APIRouter(prefix="/api/cat", tags=["catboost"])


def _read_json(path):
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def _variants(stage):
    if stage not in STAGES:
        raise HTTPException(404, "Unknown model")
    folder = store.STORE_DIR / f"catboost_{stage}"
    return sorted(p.parent.name for p in folder.glob("*/metadata.json"))


def _folder(stage, variant):
    if variant not in _variants(stage):
        raise HTTPException(404, f"No saved CatBoost {stage} model for {variant}")
    return store.model_dir(f"catboost_{stage}", variant)


def _metrics(folder):
    return _read_json(folder / "test_metrics.json").get("with_zero_rule")


@router.get("/models")
def models():
    return {s: [{"variant": v, "description": describe(v)} for v in _variants(s)] for s in STAGES}


@router.get("/model/{stage}/{variant}")
def model_info(stage: str, variant: str):
    folder = _folder(stage, variant)
    return {
        "metrics": _metrics(folder),
        "base_metrics": _metrics(store.model_dir("catboost_baseline", BASELINE_REFERENCE)),
    }


@router.get("/results/{stage}")
def results(stage: str):
    rows = []
    for variant in _variants(stage):
        folder = store.model_dir(f"catboost_{stage}", variant)
        meta = _read_json(folder / "metadata.json")
        rows.append({
            "variant": variant,
            "group": meta.get("test_group"),
            "features": len(meta["feature_columns"]),
            **(_metrics(folder) or {"MAE": None, "RMSE": None, "R2": None}),
        })

    tables = []
    for path in sorted(RESULTS_DIR.glob(f"cat_{stage}*.csv")):
        df = pd.read_csv(path).round(4)
        df = df.astype(object).where(pd.notna(df), None)
        tables.append({"file": path.name, "rows": df.to_dict(orient="records")})
    return {"rows": rows, "tables": tables}


# Every booking column, in H2.csv order (reservation status is left out: it leaks the outcome).
FORM_ORDER = [
    "IsCanceled", "LeadTime", "ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children",
    "Babies", "Meal", "Country", "MarketSegment", "DistributionChannel", "IsRepeatedGuest",
    "PreviousCancellations", "PreviousBookingsNotCanceled", "ReservedRoomType", "AssignedRoomType",
    "BookingChanges", "DepositType", "Agent", "Company", "DaysInWaitingList", "CustomerType",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
]


def _used(name, variant):
    if name == "IsCanceled":
        return False
    if name == "Babies":
        return variant == "guests_with_babies"
    if name == "BookingChanges":
        return variant.startswith("bookingchanges")
    return True


@router.get("/schema/{variant}")
def schema(variant: str):
    """Raw booking fields for the form."""
    raw = inference.context()["train_raw"]
    fields = []
    for name in FORM_ORDER:
        field = {"name": name, "used": _used(name, variant), "options": None}
        if name in inference.NUMERIC_RAW or name == "Children":
            values = pd.to_numeric(raw[name], errors="coerce")
            field["default"] = 0 if name == "IsCanceled" else int(values.median())
        else:
            values = raw[name].astype(str).str.strip()
            empty = {"Agent": "No Agent", "Company": "No Company"}.get(name)
            if empty:
                values = values.replace("NULL", empty)
            values = values[~values.isin(["NULL", "NA", "Undefined", ""])]
            options = values.value_counts().index.tolist()
            field["default"] = options[0]
            if name in ("ReservedRoomType", "AssignedRoomType"):
                options = sorted(set(options) | {"P"})
            if name == "ArrivalDateMonth":
                options = sorted(options, key=inference.cleaning.MONTHS.get)
            field["options"] = options
        fields.append(field)
    return fields


@router.post("/derived/{variant}")
def derived(variant: str, row: dict):
    """Model inputs that are calculated or changed by feature engineering."""
    if not any(variant in _variants(stage) for stage in STAGES):
        raise HTTPException(404, "Unknown variant")
    try:
        _, features = inference.make_features(inference.form_to_raw(row), variant)
    except Exception as e:
        raise HTTPException(400, f"Could not calculate: {e}")

    out = []
    for name, value in features.iloc[0].items():
        if name in ("RowID", "GroupID", "ADR", "SampleWeight"):
            continue
        value = value.item() if hasattr(value, "item") else value
        entered = row.get(name)
        if entered is not None:
            try:
                changed = float(entered) != float(value)
            except (TypeError, ValueError):
                changed = str(entered).strip() != str(value)
            if not changed:
                continue
        if isinstance(value, float):
            value = round(value, 4)
        out.append({"name": name, "value": value, "changed": entered is not None})
    return out


@router.post("/predict/{stage}/{variant}")
def predict(stage: str, variant: str, row: dict):
    _folder(stage, variant)
    try:
        return {"prediction": inference.predict_one(f"catboost_{stage}", variant, row)}
    except Exception as e:
        raise HTTPException(400, f"Could not predict: {e}")