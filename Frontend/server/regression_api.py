"""Regression-only API: Linear Regression + Neural Network.

Put this next to main.py, then in main.py add (same place as the classification router):
    from regression_api import router as regression_router
    app.include_router(regression_router)
"""
from pathlib import Path

import joblib
import pandas as pd
from fastapi import APIRouter, HTTPException

HERE = Path(__file__).parent
MODELS_DIR = HERE / "models"
RESULTS_DIR = HERE / "regression_results"      # put your result CSVs here
RESULTS_DIR.mkdir(exist_ok=True)

router = APIRouter(prefix="/api/regression", tags=["regression"])

# model key -> saved bundle ({"pipe", "features", "schema"}, see save_bundle below)
#BUNDLES = {"linear": MODELS_DIR / "linear.joblib", "nn": MODELS_DIR / "nn.joblib"}
MODELS = {
    "linear": ("Linear Regression", "Tuned"),
    "linear_basline": ("Linear Regression", "Basline"),
    "nn": ("Neural Network", "Baseline"),
    "nn_tuned": ("Neural Network", "Tuned"),
    "nn_bestVariant": ("Neural Network", "Best Variant"),
}
BUNDLES = {k: MODELS_DIR / f"{k}.joblib" for k in MODELS}

# Every CSV in regression_results/ whose name starts with the prefix is shown on that model's tab.
# lr_*.csv -> Linear Regression, nn_*.csv -> Neural Network. Drop in a new file, it appears.
PREFIX = {"linear": "lr_", "nn": "nn_"}

_cache = {}


def _bundle(model):
    if model not in BUNDLES:
        raise HTTPException(404, "unknown model")
    p = BUNDLES[model]
    if not p.exists():
        raise HTTPException(503, f"{p.name} not saved yet - run save_bundle() from your training script")
    if model not in _cache or _cache[model][0] != p.stat().st_mtime:
        _cache[model] = (p.stat().st_mtime, joblib.load(p))
    return _cache[model][1]

@router.get("/models")
def models():
    """The options of the 'Model selection' dropdown."""
    return [{"id": k, "name": f"{fam} - {cfg}", "family": k.split("_")[0], "available": BUNDLES[k].exists()}
            for k, (fam, cfg) in MODELS.items()]

@router.get("/status")
def status():
    return {k: p.exists() for k, p in BUNDLES.items()}


@router.get("/tables/{model}")
def tables(model: str):
    if model not in PREFIX:
        raise HTTPException(404, "unknown model")
    files = sorted(RESULTS_DIR.glob(f"{PREFIX[model]}*.csv"),
                   key=lambda p: ("final" not in p.stem, p.name))   # final evaluation first
    out = []
    for p in files:
       title = p.stem[len(PREFIX[model]):].replace("_", " ").strip().capitalize()

    df = pd.read_csv(p).round(4)

    # Replace NaN values with None so FastAPI can serialize them as JSON
    df = df.astype(object).where(pd.notna(df), None)

    out.append({
        "file": p.name,
        "title": title,
        "rows": df.to_dict(orient="records")
    })
    return out


@router.get("/info/{model}")
def info(model: str):
    b = _bundle(model)
    return {"variant": b.get("variant", ""), "n_features": len(b["features"])}


@router.get("/schema/{model}")
def schema(model: str):
    return _bundle(model)["schema"]


@router.post("/predict/{model}")
def predict(model: str, row: dict):
    b = _bundle(model)
    df = pd.DataFrame([{c: row.get(c) for c in b["features"]}])
    try:
        return {"prediction": max(0.0, float(b["pipe"].predict(df)[0]))}
    except Exception as e:
        raise HTTPException(400, f"Could not predict: {e}")
