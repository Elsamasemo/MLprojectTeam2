
import json
import sys
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:          # so "src.classification" can be imported
    sys.path.insert(0, str(REPO_ROOT))

from src.classification.config import OUT_DIR             # noqa: E402
from src.classification.predict import INPUT_FIELDS, predict_bookings  # noqa: E402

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


def _csv(name):
    p = OUT_DIR / name
    return pd.read_csv(p).round(4).to_dict(orient="records") if p.exists() else []


@router.get("/summary")
def summary():

    sel = OUT_DIR / "selected_model.json"
    return {
        "selected": json.loads(sel.read_text()) if sel.exists() else None,
        "comparison": _csv("model_comparison.csv"),
        "test": _csv("test_results.csv"),
        "pca_lda": _csv("pca_lda_comparison.csv"),
    }


@router.get("/fields")
def fields():
    """Input form definition: default value + dropdown options."""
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
    if p.parent != (OUT_DIR / "figures").resolve() or not p.exists():
        raise HTTPException(404, "figure not found")
    return FileResponse(p)