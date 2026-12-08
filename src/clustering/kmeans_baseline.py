
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

RANDOM_STATE = 42
K_VALUES = range(2, 9)
EVAL_SIZE = 10_000

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "best_train_weighted.csv"


# --------------------------------------------------
# 2. Load data and separate features from weights
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

weights = df["SampleWeight"].to_numpy(dtype=float)

print("Physical rows:", len(df))
print("Represented bookings:", int(weights.sum()))


# --------------------------------------------------
# 3. Select the approved 11 features
# --------------------------------------------------

num_cols = [
    "LeadTime",
    "TotalNights",
    "Adults",
    "Children",
    "ADR",
    "TotalOfSpecialRequests",
]

cat_cols = [
    "MarketSegment",
    "DepositType",
    "CustomerType",
    "Meal",
    "ReservedRoomType",
]

X_num = df[num_cols]
X_cat = df[cat_cols]


# --------------------------------------------------
# 4. Weighted numerical scaling
# --------------------------------------------------

scaler = StandardScaler()

scaler.fit(X_num, sample_weight=weights)

X_num_scaled = scaler.transform(X_num)


# --------------------------------------------------
# 5. Categorical encoding
# --------------------------------------------------

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

X_cat_encoded = encoder.fit_transform(X_cat)


# Combine numerical and categorical features
X_ready = np.hstack([
    X_num_scaled,
    X_cat_encoded
])

print("Encoded feature matrix:", X_ready.shape)


# --------------------------------------------------
# 6. Prepare frequency-representative evaluation sample
# --------------------------------------------------

rng = np.random.default_rng(RANDOM_STATE)

probabilities = weights / weights.sum()

eval_indices = rng.choice(
    len(df),
    size=EVAL_SIZE,
    replace=True,
    p=probabilities
)

X_eval = X_ready[eval_indices]


# --------------------------------------------------
# 7. Compare different values of K
# --------------------------------------------------

results = []

for k in K_VALUES:

    print(f"\n========== K = {k} ==========")

    km = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=10
    )

    km.fit(X_ready, sample_weight=weights)

    labels = km.labels_

    eval_labels = labels[eval_indices]

    silhouette = silhouette_score(
        X_eval,
        eval_labels,
        metric="euclidean"
    )

    db_score = davies_bouldin_score(
        X_eval,
        eval_labels
    )

    weighted_sizes = (
        pd.DataFrame({
            "cluster": labels,
            "weight": weights
        })
        .groupby("cluster")["weight"]
        .sum()
    )

    print("Silhouette:", round(silhouette, 4))
    print("Davies-Bouldin:", round(db_score, 4))
    print("Weighted cluster sizes:")
    print(weighted_sizes.sort_index().astype(int))

    results.append({
        "K": k,
        "Silhouette": silhouette,
        "DaviesBouldin": db_score
    })


# --------------------------------------------------
# 8. Final comparison table
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n========== FINAL COMPARISON ==========")
print(results_df.round(4).to_string(index=False))
