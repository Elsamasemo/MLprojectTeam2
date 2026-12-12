import ast
import json
import re
import sys
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.classification.config import OUT_DIR
from src.classification.models import ALL_MODELS
from src.classification.predict import INPUT_FIELDS, predict_bookings

router = APIRouter(prefix="/api/classification", tags=["classification"])

CHOICES = {
    "ArrivalDateMonth": ["January", "February", "March", "April", "May", "June", "July",
                         "August", "September", "October", "November", "December"],
    "Meal": ["BB", "HB", "FB", "SC"],
    "MarketSegment": ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate",
                      "Complementary", "Aviation"],
    "DistributionChannel": ["TA/TO", "Direct", "Corporate", "GDS"],
    "ReservedRoomType": ["A", "B", "C", "D", "E", "F", "G"],
    "DepositType": ["No Deposit", "Non Refund", "Refundable"],
    "CustomerType": ["Transient", "Transient-Party", "Contract", "Group"],
    "IsRepeatedGuest": [0, 1],
}


def read_csv(name):
    p = OUT_DIR / name
    return pd.read_csv(p).round(4).to_dict(orient="records") if p.exists() else []


def clean_params(text):
    # The search-trials CSV stores params as text, e.g.
    #   "{'model__C': np.float64(1.146), 'model__penalty': 'l2'}"
    # 1) the regex turns "np.float64(1.146)" into "1.146"
    # 2) ast.literal_eval safely turns the text back into a Python dict
    # 3) remove the "model__" prefix (pipeline step name) and round floats for display
    text = re.sub(r"np\.float64\(([^)]*)\)", r"\1", text)
    params = ast.literal_eval(text)
    out = {}
    for k, v in params.items():
        out[k.replace("model__", "")] = round(v, 4) if isinstance(v, float) else v
    return out


@router.get("/summary")
def summary():
    sel = OUT_DIR / "selected_model.json"
    return {
        "selected": json.loads(sel.read_text()) if sel.exists() else None,
        "comparison": read_csv("model_comparison.csv"),
        "test": read_csv("test_results.csv"),
        "pca_lda": read_csv("pca_lda_comparison.csv"),
    }


@router.get("/models")
def models():
    return [{"key": k, "name": spec.NAME, "n_iter": spec.N_ITER} for k, spec in ALL_MODELS.items()]


@router.get("/trials/{model}")
def trials(model: str, top: int = 10):
    if model not in ALL_MODELS:
        raise HTTPException(404, "unknown model")
    p = OUT_DIR / f"search_trials_{model}.csv"
    if not p.exists():
        return {"model": model, "n_trials": 0, "trials": []}
    df = pd.read_csv(p).sort_values("mean_test_score", ascending=False).reset_index(drop=True)
    rows = []
    for i, r in df.head(top).iterrows():
        rows.append({
            "rank": i + 1,
            "cv_f1": round(r["mean_test_score"], 4),
            "std": round(r["std_test_score"], 4),
            "params": clean_params(r["params"]),
        })
    return {"model": model, "n_trials": len(df), "trials": rows}


@router.get("/eda")
def eda():
    return {
        "skew_outliers": read_csv("eda_skew_outliers.csv"),
        "log_check": read_csv("eda_log_transform_check.csv"),
    }


@router.get("/fields")
def fields():
    return [{"name": k, "default": v, "type": "int" if isinstance(v, int) else "str",
             "choices": CHOICES.get(k)} for k, v in INPUT_FIELDS.items()]


@router.post("/predict")
def predict(booking: dict):
    try:
        return predict_bookings(booking)[0]
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    except Exception as e:
        raise HTTPException(400, f"Could not predict: {e}")


@router.get("/figure/{name}")
def figure(name: str):
    p = (OUT_DIR / "figures" / name).resolve()
    # Security check: only serve files that are directly inside the figures folder,
    # so a request like "../../secret.txt" cannot read other files.
    if p.parent != (OUT_DIR / "figures").resolve() or not p.exists():
        raise HTTPException(404, "figure not found")
    return FileResponse(p)
