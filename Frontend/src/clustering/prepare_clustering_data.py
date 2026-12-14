
from pathlib import Path
import json

import pandas as pd


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = ROOT / "data" / "H2.csv"
OUTPUT_DIR = ROOT / "data" / "cleaned"

OUTPUT_PATH = OUTPUT_DIR / "clustering_data.csv"
METADATA_PATH = OUTPUT_DIR / "clustering_data_metadata.json"


# --------------------------------------------------
# 2. Load the original H2 dataset
# --------------------------------------------------

df = pd.read_csv(
    DATA_PATH,
    keep_default_na=False,
    low_memory=False
)

original_rows = len(df)

print("Original H2 shape:", df.shape)


# --------------------------------------------------
# 3. Clean column names and text values
# --------------------------------------------------

df.columns = df.columns.str.strip()

for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].astype("string").str.strip()

# Convert common placeholders to missing values.
placeholders = ["", "NULL", "NA", "N/A", "NONE", "NAN", "UNDEFINED"]

for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = df[col].replace(placeholders, pd.NA)


# --------------------------------------------------
# 4. Select clustering features
# --------------------------------------------------

numeric_features = [
    "LeadTime",
    "TotalNights",
    "Adults",
    "Children",
    "TotalOfSpecialRequests",
    "PreviousCancellations",
    "IsRepeatedGuest",
]

categorical_features = [
    "MarketSegment",
    "DepositType",
    "CustomerType",
    "Meal",
    "ReservedRoomType",
]

required_columns = [
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Company",
    "LeadTime",
    "Adults",
    "Children",
    "TotalOfSpecialRequests",
    "PreviousCancellations",
    "IsRepeatedGuest",
] + categorical_features

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required H2 columns: {missing_columns}"
    )


# --------------------------------------------------
# 5. Feature engineering
# --------------------------------------------------

# Combine weekend and weekday nights.
df["TotalNights"] = (
    pd.to_numeric(
        df["StaysInWeekendNights"],
        errors="coerce"
    )
    +
    pd.to_numeric(
        df["StaysInWeekNights"],
        errors="coerce"
    )
)

# Company information is converted into a binary indicator.
df["HasCompany"] = (
    df["Company"].notna().astype("int64")
)

# Include the company indicator as a numerical feature.
numeric_features.append("HasCompany")


# --------------------------------------------------
# 6. Prepare numerical features
# --------------------------------------------------

X_num = df[numeric_features].copy()

for col in numeric_features:
    X_num[col] = pd.to_numeric(
        X_num[col],
        errors="coerce"
    )

# Children missing values are interpreted as zero.
X_num["Children"] = X_num["Children"].fillna(0)

# Fill any remaining missing numerical values with the median.
for col in numeric_features:
    median_value = X_num[col].median()

    if pd.isna(median_value):
        raise ValueError(
            f"Column {col} contains no usable numerical values."
        )

    X_num[col] = X_num[col].fillna(median_value)


# --------------------------------------------------
# 7. Prepare categorical features
# --------------------------------------------------

X_cat = df[categorical_features].copy()

for col in categorical_features:
    X_cat[col] = (
        X_cat[col]
        .fillna("Unknown")
        .astype(str)
    )


# --------------------------------------------------
# 8. Combine the prepared features
# --------------------------------------------------

X = pd.concat(
    [X_num, X_cat],
    axis=1
)

# Keep an identifier for tracing observations.
# RowID is NOT a clustering feature.
X.insert(0, "RowID", range(len(X)))


# --------------------------------------------------
# 9. Validate the dataset
# --------------------------------------------------

if len(X) != original_rows:
    raise ValueError(
        "The number of rows changed during preparation."
    )

if X.isna().any().any():
    raise ValueError(
        "Missing values remain in the clustering dataset."
    )

if not X["RowID"].is_unique:
    raise ValueError("RowID must be unique.")

if "ADR" in X.columns or "IsCanceled" in X.columns:
    raise ValueError(
        "Target or ADR must not be included in clustering data."
    )


# --------------------------------------------------
# 10. Save the clustering dataset
# --------------------------------------------------

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

X.to_csv(
    OUTPUT_PATH,
    index=False
)

metadata = {
    "source": "data/H2.csv",
    "original_rows": original_rows,
    "prepared_rows": len(X),
    "rows_removed": original_rows - len(X),
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "identifier": "RowID",
    "excluded_from_clustering": [
        "ADR",
        "IsCanceled",
        "ReservationStatus",
        "ReservationStatusDate",
        "AssignedRoomType",
        "BookingChanges",
    ],
    "notes": [
        "All original H2 observations are retained.",
        "No target variable is used.",
        "ADR is excluded from clustering.",
        "RowID is an identifier, not a clustering feature.",
        "Missing numerical values are imputed using medians.",
        "Missing categorical values are represented as Unknown.",
    ],
}

with open(METADATA_PATH, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)


# --------------------------------------------------
# 11. Display final results
# --------------------------------------------------

print("\n========== CLUSTERING DATA PREPARATION ==========")
print("Original rows:", original_rows)
print("Prepared rows:", len(X))
print("Rows removed:", original_rows - len(X))
print("Numerical features:", len(numeric_features))
print("Categorical features:", len(categorical_features))
print("Total clustering features:", len(numeric_features) + len(categorical_features))
print("Final dataset shape:", X.shape)
print("\nSaved dataset:", OUTPUT_PATH)
print("Saved metadata:", METADATA_PATH)
print("\nMissing values:", int(X.isna().sum().sum()))
print("\nPreparation completed successfully.")
