# Proves the leakage: prints the cancel rate for each value of the suspicious columns

import io
from contextlib import redirect_stdout

import pandas as pd

from src.classification.config import OUT_DIR, TARGET
from src.classification.data import load_raw, remove_exact_duplicates


# IsCanceled is 0 or 1, so its mean is the cancel rate
def _rate(df, by):
    t = df.groupby(by)[TARGET].agg(rows="size", cancel_rate="mean")
    return t.sort_values("rows", ascending=False).round(3)


def run_audit():
    raw = load_raw()
    df, n_dup = remove_exact_duplicates(raw)
    buf = io.StringIO()
    with redirect_stdout(buf):
        print("=" * 70, "\nDATA CHECK\n" + "=" * 70)
        print(f"raw shape {raw.shape} | exact duplicates {n_dup:,} | after dedup {len(df):,}")
        print(f"overall cancel rate {df[TARGET].mean():.3f}")
        text = df.select_dtypes(exclude="number")
        print("\nplaceholder counts ('NULL' / 'NA' / 'Undefined'):")
        for c in text.columns:
            n = text[c].isin(["NULL", "NA", "Undefined"]).sum()
            if n:
                print(f"  {c:22s} {n:,}")
        print("\nnumeric ranges:")
        print(df.describe().T[["min", "50%", "max"]].to_string())

        print("\n" + "=" * 70, "\nLEAKAGE EVIDENCE (cancel rate per value)\n" + "=" * 70)
        # Check-Out = 0% and Canceled = 100%, so this column is the answer
        print("\n[direct] ReservationStatus -> is the label itself:")
        print(_rate(df, "ReservationStatus"))

        # Did the guest get a different room from the one they booked?
        # Rooms are given at check-in, so a changed room means they arrived (only 5.2% canceled)
        mismatch = (df["ReservedRoomType"] != df["AssignedRoomType"]).rename("room_changed")
        print("\n[indirect] AssignedRoomType differs from ReservedRoomType "
              "(room is assigned at check-in):")
        print(_rate(df.assign(room_changed=mismatch), "room_changed"))

        # Country is corrected at check-in, so canceled bookings often keep the default (PRT)
        print("\n[indirect] Country - top 6 (paper: nationality corrected at check-in):")
        print(_rate(df, "Country").head(6))

        print("\n[indirect] BookingChanges > 0 (counted until check-in or cancellation):")
        print(_rate(df.assign(has_changes=df["BookingChanges"] > 0), "has_changes"))

        # 0% canceled with parking: too perfect to trust
        print("\n[borderline] RequiredCarParkingSpaces > 0:")
        print(_rate(df.assign(parking=df["RequiredCarParkingSpaces"] > 0), "parking"))

        print("\n[borderline] TotalOfSpecialRequests > 0:")
        print(_rate(df.assign(requests=df["TotalOfSpecialRequests"] > 0), "requests"))

        print("\n[borderline] ADR == 0:")
        print(_rate(df.assign(adr_zero=df["ADR"] == 0), "adr_zero"))

        status_date = pd.to_datetime(df["ReservationStatusDate"])
        print("\n[direct] ReservationStatusDate: a cancellation is dated BEFORE arrival, "
              "a check-out AFTER, so the date alone reveals the label.")
        print(f"  rows with a status date: {status_date.notna().sum():,}")

    text_out = buf.getvalue()
    print(text_out)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "leakage_evidence.txt").write_text(text_out, encoding="utf-8")
    print(f"saved {OUT_DIR / 'leakage_evidence.txt'}")
