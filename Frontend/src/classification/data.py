# Loads the data, removes copies, splits into train and test, then cleans

import pandas as pd
from sklearn.model_selection import train_test_split

from src.classification.config import (
    DATA_PATH, EXPECTED_COLUMNS, TEXT_COLUMNS, PLACEHOLDERS, MODE_COLUMNS,
    NO_AGENT, DROP_COLUMNS, FEATURES, TARGET, SEED, TEST_SIZE,
)


def load_raw(path=DATA_PATH):
    raw = pd.read_csv(path, keep_default_na=False, na_values=[],
                      dtype={c: str for c in TEXT_COLUMNS})
    raw.columns = raw.columns.str.strip()
    missing = set(EXPECTED_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"H2.csv is missing columns: {sorted(missing)}")
    return raw


# Remove repeated bookings (79,330 -> 53,428)
def remove_exact_duplicates(raw):
    is_dup = raw.duplicated(keep="first")
    return raw.loc[~is_dup].reset_index(drop=True), int(is_dup.sum())


# 80% train, 20% test
def split_train_test(df):
    # stratify keeps the same cancel rate (30%) in both parts
    train, test = train_test_split(df, test_size=TEST_SIZE,
                                   stratify=df[TARGET], random_state=SEED)
    return train.reset_index(drop=True), test.reset_index(drop=True)


# Clean the table
# is_train=True  -> learn the fill values and save them in params
# is_train=False -> learn nothing, only use the params from train
def clean(df, params=None, is_train=True):

    if not is_train and params is None:
        raise ValueError("Cleaning test data needs the params learned on train.")
    df = df.copy()
    params = {} if params is None else dict(params)
    log = [f"start: {len(df):,} rows"]

    for c in df.select_dtypes(exclude="number").columns:
        df[c] = df[c].astype(str).str.strip()

    for col, bad in PLACEHOLDERS.items():
        mask = df[col].str.upper().isin(bad)
        df.loc[mask, col] = pd.NA
        log.append(f"{col}: {int(mask.sum())} placeholder(s) -> missing")

    df["Children"] = pd.to_numeric(df["Children"], errors="coerce").fillna(0).astype(int)

    df["Meal"] = df["Meal"].replace({"Undefined": "SC"})

    # A booking with 0 guests isn't real, so we drop it from train only.
    # Test stays as it is, because in real life we can't delete bookings.
    no_guests = (df["Adults"] + df["Children"] + df["Babies"]) == 0
    if is_train:
        df = df.loc[~no_guests].copy()
        log.append(f"dropped {int(no_guests.sum())} rows with zero guests")
    else:
        log.append(f"kept {int(no_guests.sum())} zero-guest rows (test is never filtered)")

    # Important: "Undefined" becomes the most common value (the mode).
    # The mode is learned from train only. Using test would be leakage.
    for c in MODE_COLUMNS:
        if is_train:
            ok = df[c][df[c].str.lower() != "undefined"]
            params[f"mode_{c}"] = ok.mode().iloc[0]
        bad = df[c].isna() | (df[c].str.lower() == "undefined")
        df.loc[bad, c] = params[f"mode_{c}"]
        log.append(f"{c}: {int(bad.sum())} Undefined -> '{params[f'mode_{c}']}'")

    # No agent means the guest booked without one, which is useful information
    df["Agent"] = df["Agent"].fillna(NO_AGENT)

    df["HasCompany"] = df["Company"].notna().astype(int)

    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["TotalGuests"] = df["Adults"] + df["Children"] + df["Babies"]
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    keep = FEATURES + ([TARGET] if TARGET in df.columns else [])
    df = df[keep].reset_index(drop=True)
    log.append(f"end: {len(df):,} rows, {len(FEATURES)} features")
    return df, params, log


# Separate the 21 features (X) from the answer (y)
def to_xy(df):
    return df[FEATURES].copy(), df[TARGET].astype(int)


def prepare_data(verbose=True):
    raw = load_raw()
    dedup, n_dup = remove_exact_duplicates(raw)
    train_raw, test_raw = split_train_test(dedup)
    train, params, log_tr = clean(train_raw, is_train=True)
    test, _, log_te = clean(test_raw, params=params, is_train=False)
    if verbose:
        print(f"Loaded {len(raw):,} rows; removed {n_dup:,} exact duplicates -> {len(dedup):,}")
        print("TRAIN:", " | ".join(log_tr))
        print("TEST :", " | ".join(log_te))
        print(f"Cancel rate  train {train[TARGET].mean():.3f}  test {test[TARGET].mean():.3f}")
    return train, test, params
