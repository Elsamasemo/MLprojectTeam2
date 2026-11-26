"""
1. Load the raw file and create RowID.
2. Create GroupID (identical model-visible features -> same group).
3. Split by GroupID into train 80% / test 20%.
   (Model selection uses GroupKFold cross-validation INSIDE the train part;
   the test part is used once at the very end.)
4. Clean the train part and LEARN parameters from it (modes, first arrival date).
5. Clean the test part with the SAME parameters.
"""

import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = Path(r"C:\Users\malak\Downloads\H2.csv")
OUT_DIR = DATA_PATH.parent / "cleaned"
RANDOM_STATE = 42
TEST_SIZE = 0.20
TEXT_AS_STR = ["Children", "Country", "Agent", "Company"]
PLACEHOLDERS = {
    "Children": {"NA"},
    "Country": {"NULL"},
    "Agent": {"NULL"},
    "Company": {"NULL"},
}
MODE_COLUMNS = ["MarketSegment", "DistributionChannel", "Country"]
COUNTRY_FIX = {"CN": "CHN"}      # same country coded twice
EXTREME_ADR = 5400               # single impossible target value (train only)
NO_AGENT = "No Agent"
CAP_SPECIAL_REQUESTS = 3
CAP_PREVIOUS_CANCELLATIONS = 2
FLAG_COLUMNS = {
    "DaysInWaitingList": "HasWaitingList",
    "RequiredCarParkingSpaces": "HasParking",
    "PreviousBookingsNotCanceled": "HasPrevBookingsNotCanceled",
}
DROP_COLUMNS = [
    "ReservationStatus",       # outcome of the booking
    "ReservationStatusDate",   # post-outcome date
    "IsCanceled",              # outcome of the booking
    "ArrivalDateDayOfMonth",   # flat (still used to build DateIndex first)
    "Babies",                  # no signal
    "BookingChanges",          # no signal
]

GROUP_KEY_EXCLUDE = [
    "RowID", "ADR",
    "ReservationStatus", "ReservationStatusDate", "IsCanceled",
    "BookingChanges", "Babies",
]
MONTHS = {
    "January": 1, "February": 2, "March": 3, "April": 4, "May": 5, "June": 6,
    "July": 7, "August": 8, "September": 9, "October": 10, "November": 11,
    "December": 12,
}
NON_FEATURE_COLS = ["RowID", "GroupID", "ADR"]

# 2. LOAD RAW DATA

def load_raw(path):
    raw = pd.read_csv(
        path,
        keep_default_na=False,
        na_values=[],
        low_memory=False,
        dtype={c: str for c in TEXT_AS_STR},
    )
    raw.insert(0, "RowID", range(len(raw)))
    return raw

# 3. GROUP ID

def add_group_id(raw):
    key = raw.drop(columns=[c for c in GROUP_KEY_EXCLUDE if c in raw.columns]).copy()
    for c in key.columns:
        if not pd.api.types.is_numeric_dtype(key[c]):
            key[c] = key[c].astype("string").str.strip()
    out = raw.copy()
    out["GroupID"] = pd.factorize(
        pd.MultiIndex.from_frame(key), sort=False
    )[0]
    return out

# 4. TRAIN / TEST SPLIT (group-aware)

def group_train_test_split(raw, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """80 / 20 split; a GroupID never appears in both parts."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size,
                                 random_state=random_state)
    train_idx, test_idx = next(splitter.split(raw, groups=raw["GroupID"]))
    return raw.iloc[train_idx].copy(), raw.iloc[test_idx].copy()

# 5. BASE CLEANING

def clean_base(raw, is_train, params=None):
    if "RowID" not in raw.columns:
        raise ValueError("RowID is required.")
    if not is_train and params is None:
        raise ValueError("Training parameters are required.")
    df = raw.copy()
    params = {} if params is None else params
    log = [f"Start: {len(df)} rows, {df.shape[1]} columns."]
    # 5.1 Trim spaces in text columns.
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype("string").str.strip()
    # 5.2 Placeholders -> missing.
    for col, bad in PLACEHOLDERS.items():
        mask = df[col].str.upper().isin(bad)
        df[col] = df[col].mask(mask)
        log.append(f"{col}: {int(mask.sum())} placeholders -> missing.")
    # 5.3 Children -> integer, missing -> 0.
    df["Children"] = (
        pd.to_numeric(df["Children"], errors="coerce").fillna(0).astype("int64")
    )
    # 5.4 Country coding fix (CN -> CHN).
    df["Country"] = df["Country"].replace(COUNTRY_FIX)
    # 5.5 Remove the extreme ADR row (training only).
    if is_train:
        drop = df["ADR"] == EXTREME_ADR
        params["removed_row_ids"] = df.loc[drop, "RowID"].astype(int).tolist()
        df = df.loc[~drop].copy()
        log.append(f"Removed {int(drop.sum())} training row(s) with ADR = {EXTREME_ADR}.")
    else:
        log.append("Test data: no rows removed.")
    # 5.6 Missing / Undefined -> training mode.
    if is_train:
        for c in MODE_COLUMNS:
            valid = df[c].dropna()
            valid = valid[valid.str.lower() != "undefined"]
            if valid.empty:
                raise ValueError(f"No valid values to learn the mode of {c}.")
            params[f"mode_{c}"] = str(valid.mode().iloc[0])
    for c in MODE_COLUMNS:
        bad = df[c].isna() | (df[c].str.lower() == "undefined")
        df.loc[bad, c] = params[f"mode_{c}"]
        log.append(f"{c}: {int(bad.sum())} values -> train mode.")
    # 5.7 Agent missing -> category; Company -> HasCompany flag.
    df["Agent"] = df["Agent"].fillna(NO_AGENT)
    df["HasCompany"] = df["Company"].notna().astype("int64")
    df = df.drop(columns=["Company"])
    # 5.8 DateIndex = days since the first TRAIN arrival date.
    month_num = df["ArrivalDateMonth"].map(MONTHS)
    if month_num.isna().any():
        raise ValueError("Unknown month names found.")
    arrival = pd.to_datetime(dict(
        year=df["ArrivalDateYear"],
        month=month_num.astype("int64"),
        day=df["ArrivalDateDayOfMonth"],
    ))
    if is_train:
        params["min_arrival_date"] = str(arrival.min().date())
    start = pd.Timestamp(params["min_arrival_date"])
    df["DateIndex"] = (arrival - start).dt.days.astype("int64")
    # 5.9 New features.
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["TotalGuests"] = df["Adults"] + df["Children"]          # babies excluded
    df["ZeroNights"] = (df["TotalNights"] == 0).astype("int64")
    df["ZeroGuests"] = (df["TotalGuests"] == 0).astype("int64")
    # 5.10 Flags replace zero-inflated counts.
    for col, flag in FLAG_COLUMNS.items():
        df[flag] = (df[col] != 0).astype("int64")
        df = df.drop(columns=[col])
    # 5.11 Caps (fixed constants, not learned).
    df["TotalOfSpecialRequests"] = df["TotalOfSpecialRequests"].clip(
        upper=CAP_SPECIAL_REQUESTS
    )
    df["PreviousCancellations"] = df["PreviousCancellations"].clip(
        upper=CAP_PREVIOUS_CANCELLATIONS
    )
    # 5.12 Drop leakage / no-signal columns (missing ones are ignored).
    gone = [c for c in DROP_COLUMNS if c in df.columns]
    df = df.drop(columns=gone)
    log.append(f"Dropped: {gone}")
    df = df.reset_index(drop=True)
    log.append(f"End: {len(df)} rows, {df.shape[1]} columns.")
    return df, params, log

def build_base(train_raw, test_raw):
    train, params, train_log = clean_base(train_raw, is_train=True)
    test, _, _ = clean_base(test_raw, is_train=False, params=params)
    return train, test, params, train_log

# 6. VALIDATION CHECKS
# ============================================================

def validate(df):
    problems = []
    if "RowID" in df.columns and not df["RowID"].is_unique:
        problems.append("RowID is not unique.")
    nan_cols = df.isna().sum()
    nan_cols = nan_cols[nan_cols > 0]
    if len(nan_cols):
        problems.append(f"Missing values: {nan_cols.to_dict()}")
    placeholders = {"NULL", "NA", "N/A", "NONE", "NAN", "", "UNDEFINED"}
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            count = df[c].dropna().astype("string").str.upper().isin(placeholders).sum()
            if count:
                problems.append(f"{c}: {int(count)} placeholder values.")
    return problems

# 7. MODEL INPUTS

def prepare_model_data(df, use_weights=False):
    y = df["ADR"].copy()
    X = df.drop(columns=NON_FEATURE_COLS + ["SampleWeight"], errors="ignore").copy()
    weights = None
    if use_weights:
        if "SampleWeight" not in df.columns:
            raise ValueError("SampleWeight column is missing.")
        weights = df["SampleWeight"].copy()
    return X, y, weights

if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = add_group_id(load_raw(DATA_PATH))
    train_raw, test_raw = group_train_test_split(raw)
    print("Raw rows  :", len(raw))
    print("Train/Test raw rows:", len(train_raw), len(test_raw))
    assert not (set(train_raw["GroupID"]) & set(test_raw["GroupID"])), \
        "A GroupID appears in both train and test!"
    print("Group overlap between train and test: none")
    train, test, params, log = build_base(train_raw, test_raw)
    print("\n".join(log))
    print("\nLearned parameters:",
          {k: v for k, v in params.items() if k != "removed_row_ids"})
    for name, d in [("train", train), ("test", test)]:
        print(f"\n{name}: {d.shape}  problems: {validate(d) or 'None'}")
    print("\nFinal columns:", list(train.columns))
    train.to_csv(OUT_DIR / "base_train.csv", index=False)
    test.to_csv(OUT_DIR / "base_test.csv", index=False)
    with open(OUT_DIR / "base_params.json", "w") as f:
        json.dump(params, f, indent=2)
    print("\nSaved base_train/test.csv and base_params.json to", OUT_DIR)