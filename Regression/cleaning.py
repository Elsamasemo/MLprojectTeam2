import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

DATA_PATH = Path(r"C:\Users\malak\Downloads\Ml proj\MLprojectTeam2\data\H2.csv") #changed path
OUT_DIR = DATA_PATH.parent / "cleaned"
RANDOM_STATE = 42
TEST_SIZE = 0.15
DROP_CONFLICTING_GROUPS = True
TEXT_AS_STR = ["Children", "Agent", "Company"]
PLACEHOLDERS = {
    "Children": {"NA"},
    "Country": {"NULL"},
    "Agent": {"NULL"},
    "Company": {"NULL"},
}
MODE_COLUMNS = ["MarketSegment", "DistributionChannel", "Country"]
COUNTRY_FIX = {"CN": "CHN"}
MAX_ADR = 500
CAP_SPECIAL_REQUESTS = 3
CAP_PREVIOUS_CANCELLATIONS = 2
FLAG_COLUMNS = {
    "DaysInWaitingList": "HasWaitingList",
    "RequiredCarParkingSpaces": "HasParking",
    "PreviousBookingsNotCanceled": "HasPrevBookingsNotCanceled",
}
DROP_COLUMNS = [
    "ReservationStatus",
    "ReservationStatusDate",
    "IsCanceled",
    "ArrivalDateDayOfMonth", #<<<
    "Babies",
    "BookingChanges",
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

def load_raw(path):#load raw unprocessed data
    raw = pd.read_csv(
        path,
        keep_default_na=False,
        na_values=[],#don't consider thing else as na
        low_memory=False, #don't read by chunks
        dtype={c: str for c in TEXT_AS_STR},) #prevent reading categorical as int
    raw.insert(0, "RowID", range(len(raw)))
    return raw

def add_group_id(raw):
    #key is the df contains feature i will group based on it
    key = raw.drop(columns=[c for c in GROUP_KEY_EXCLUDE if c in raw.columns]).copy()
    for c in key.columns:#pd ->library, api -> Public API, types -> Functions related to data types, is_numeric_dtype() (end of chain)
        if not pd.api.types.is_numeric_dtype(key[c]):
            key[c] = key[c].astype("string").str.strip()
    out = raw.copy()
    out["GroupID"] = pd.factorize(pd.MultiIndex.from_frame(key), sort=False)[0]#0 for extract the id to store it in the col
    #multiIndex Treats each row as a combination of values, factorize gives id
    return out

def group_train_test_split(raw, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)#splitting configurations only
    train_idx, test_idx = next(splitter.split(raw, groups=raw["GroupID"]))#the actual splitting, next() return the next available split
    #without next i have only iterator, next extract the pair
    #groups parameter tells Scikit-learn to split by groups
    return raw.iloc[train_idx].copy(), raw.iloc[test_idx].copy()
#iloc->integer location

def clean_base(raw, is_train, params=None):
    if "RowID" not in raw.columns:
        raise ValueError("RowID is required.")
    if not is_train and params is None:#if test then i must have params learned from train
        raise ValueError("Training parameters are required.")
    df = raw.copy()
    params = {} if params is None else params
    log = [f"Start: {len(df)} rows, {df.shape[1]} columns."]#data before modifying
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype("string").str.strip()
    for col, bad in PLACEHOLDERS.items():
        mask = df[col].str.upper().isin(bad)
        df[col] = df[col].mask(mask) #mask(condition, other=none) other default is pandas actual null
        log.append(f"{col}: {int(mask.sum())} placeholders -> missing.")
    df["Children"] = (pd.to_numeric(df["Children"], errors="coerce").fillna(0).astype("int64"))
    df["Country"] = df["Country"].replace(COUNTRY_FIX)
    if is_train:
        drop = df["ADR"] > MAX_ADR
        params["removed_row_ids"] = df.loc[drop, "RowID"].astype(int).tolist()
        adr_removed = int((df["ADR"] > MAX_ADR).sum())
        total_removed = int(drop.sum())
        df = df.loc[~drop].copy()
        log.append(
            f"Removed {total_removed} training rows: "
            f"{adr_removed} with ADR > {MAX_ADR}, "
            f"(overlap counted once)."
        )
    else:
        log.append("Test data: no rows removed.")

    if is_train:
        for c in MODE_COLUMNS: #learn modes without its nulls and then replace these nulls
            valid = df[c].dropna()
            valid = valid[valid.str.lower() != "undefined"]
            if valid.empty:
                raise ValueError(f"No valid values to learn the mode of {c}.")
            params[f"mode_{c}"] = str(valid.mode().iloc[0])#selects the first mode if there is a tie
    for c in MODE_COLUMNS:
        bad = df[c].isna() | (df[c].str.lower() == "undefined")
        df.loc[bad, c] = params[f"mode_{c}"]
        log.append(f"{c}: {int(bad.sum())} values -> train mode.")
    df["Agent"] = df["Agent"].fillna("No Agent")
    df["HasCompany"] = df["Company"].notna().astype("int64")
    df = df.drop(columns=["Company"])
    month_num = df["ArrivalDateMonth"].map(MONTHS) #Convert month names to numbers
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
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["TotalGuests"] = df["Adults"] + df["Children"]
    df["ZeroNights"] = (df["TotalNights"] == 0).astype("int64")
    df["ZeroGuests"] = (df["TotalGuests"] == 0).astype("int64")
    for col, flag in FLAG_COLUMNS.items():
        df[flag] = (df[col] != 0).astype("int64") #convert to 0-1
        df = df.drop(columns=[col])
    df["TotalOfSpecialRequests"] = df["TotalOfSpecialRequests"].clip(upper=CAP_SPECIAL_REQUESTS)
    df["PreviousCancellations"] = df["PreviousCancellations"].clip(upper=CAP_PREVIOUS_CANCELLATIONS)
    gone = [c for c in DROP_COLUMNS if c in df.columns]
    df = df.drop(columns=gone)
    log.append(f"Dropped: {gone}")
    if is_train and DROP_CONFLICTING_GROUPS:
        feats = [c for c in df.columns if c not in NON_FEATURE_COLS]
        n_adr = df.groupby(feats, dropna=False)["ADR"].transform("nunique")
        conflict = n_adr > 1
        params["removed_row_ids"] += df.loc[conflict, "RowID"].astype(int).tolist()
        df = df.loc[~conflict].copy()
        conflict_count = int(conflict.sum())
        conflict_percentage = conflict_count / len(df) * 100
        log.append(
            f"Conflicting ADR groups: removed {conflict_count:,} rows "
            f"({conflict_percentage:.2f}% of remaining training rows)."
        )

    df = df.reset_index(drop=True) #drop true->discard old index (not rowID)
    log.append(f"End: {len(df)} rows, {df.shape[1]} columns.")
    return df, params, log

def build_base(train_raw, test_raw):
    train, params, train_log = clean_base(train_raw, is_train=True)
    test, _, _ = clean_base(test_raw, is_train=False, params=params) #fill nan with learnable by train only
    return train, test, params, train_log

def transform_new(raw, params): #for test data with eng.Nezar used in file inference
    df = raw.copy()
    if "RowID" not in df.columns:
        df.insert(0, "RowID", range(len(df)))
    out, _, _ = clean_base(df, is_train=False, params=params)
    return out

# def validate(df):
#     problems = []
#     if "RowID" in df.columns and not df["RowID"].is_unique:
#         problems.append("RowID is not unique.")
#     nan_cols = df.isna().sum()
#     nan_cols = nan_cols[nan_cols > 0] #col have null values
#     if len(nan_cols):
#         problems.append(f"Missing values: {nan_cols.to_dict()}")
#     placeholders = {"NULL", "NA", "N/A", "NONE", "NAN", "", "UNDEFINED"}
#     for c in df.columns:
#         if not pd.api.types.is_numeric_dtype(df[c]):
#             count = df[c].dropna().astype("string").str.upper().isin(placeholders).sum()
#             if count:
#                 problems.append(f"{c}: {int(count)} placeholder values.")
#     return problems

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
    OUT_DIR.mkdir(parents=True, exist_ok=True)#create any missing parent directories, don't raise error if exists
    raw = add_group_id(load_raw(DATA_PATH))
    train_raw, test_raw = group_train_test_split(raw)
    print("Raw rows:", len(raw))
    print("Train/Test raw rows:", len(train_raw), len(test_raw))

    shared = set(train_raw["GroupID"]) & set(test_raw["GroupID"])
    assert not shared, "A GroupID appears in both train and test." #ensure no common gID(leakage)
    print("Group overlap between train and test: none")

    train, test, params, log = build_base(train_raw, test_raw)
    print("\n".join(log))
    print("\nLearned parameters:",
          {k: v for k, v in params.items() if k != "removed_row_ids"})
    # Compare final feature combinations between train and test

    features = [
        c for c in train.columns
        if c not in ["RowID", "GroupID", "ADR"]
    ]
    print("\nFinal columns:", list(train.columns))

    train.to_csv(OUT_DIR / "base_train.csv", index=False)
    test.to_csv(OUT_DIR / "base_test.csv", index=False)
    with open(OUT_DIR / "base_params.json", "w") as f: #w for writing or overwriting, f -> file
        json.dump(params, f, indent=2) #indent just for format
    print("\nSaved base_train.csv, base_test.csv and base_params.json to", OUT_DIR)