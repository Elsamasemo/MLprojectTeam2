
import joblib
import pandas as pd

from src.classification.config import EXPECTED_COLUMNS, TARGET
from src.classification.data import clean
from src.classification.final import MODEL_FILE


INPUT_FIELDS = {
    "LeadTime": 30, "ArrivalDateMonth": "August", "ArrivalDateWeekNumber": 33,
    "ArrivalDateDayOfMonth": 15, "StaysInWeekendNights": 1, "StaysInWeekNights": 2,
    "Adults": 2, "Children": 0, "Babies": 0, "Meal": "BB",
    "MarketSegment": "Online TA", "DistributionChannel": "TA/TO",
    "IsRepeatedGuest": 0, "PreviousCancellations": 0, "PreviousBookingsNotCanceled": 0,
    "ReservedRoomType": "A", "DepositType": "No Deposit", "Agent": "9",
    "Company": "NULL", "CustomerType": "Transient",
}
INT_FIELDS = {k for k, v in INPUT_FIELDS.items() if isinstance(v, int)}


def load_bundle():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"{MODEL_FILE} not found - run: python -m src.classification final")
    return joblib.load(MODEL_FILE)


def predict_bookings(bookings):

    if isinstance(bookings, dict):
        bookings = [bookings]
    bundle = load_bundle()
    rows = []
    for b in bookings:
        row = {**INPUT_FIELDS, **b}
        # clean() expects all 31 source columns. Columns the user does not type
        # (Country, ADR, ReservationStatus, ...) get placeholder values here;
        # clean() drops them, so they never reach the model.
        for c in EXPECTED_COLUMNS:
            row.setdefault(c, 0 if c != "ReservationStatusDate" else "2017-01-01")
        row.pop(TARGET, None)
        rows.append(row)
    raw = pd.DataFrame(rows)
    for c in ("Children", "Agent", "Company", "Country"):
        raw[c] = raw[c].astype(str)
    X, _, _ = clean(raw, params=bundle["cleaning_params"], is_train=False)
    proba = bundle["pipeline"].predict_proba(X[bundle["features"]])[:, 1]
    out = []
    for p in proba:
        pred = int(p >= bundle["threshold"])
        out.append({"cancel_probability": round(float(p), 4), "prediction": pred,
                    "label": "Will cancel" if pred else "Will not cancel"})
    return out


def interactive():
    bundle = load_bundle()
    print(f"Model: {bundle['model_name']} ({bundle['config']})  |  "
          f"threshold {bundle['threshold']}\nEnter booking details:")
    booking = {}
    for field, default in INPUT_FIELDS.items():
        val = input(f"  {field} [{default}]: ").strip()
        if val == "":
            booking[field] = default
        else:
            booking[field] = int(val) if field in INT_FIELDS else val
    r = predict_bookings(booking)[0]
    print(f"\n-> {r['label']}  (probability of cancellation {r['cancel_probability']:.1%})")