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
# 2. Load data and frequency weights
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)
weights = df["SampleWeight"].to_numpy(dtype=float)

print("Dataset shape:", df.shape)
print("Physical rows:", len(df))
print("Represented bookings:", int(weights.sum()))


# --------------------------------------------------
# 3. Define baseline and revised expanded features
# --------------------------------------------------

baseline_num_cols = [
    "LeadTime",
    "TotalNights",
    "Adults",
    "Children",
    "ADR",
    "TotalOfSpecialRequests",
]

baseline_cat_cols = [
    "MarketSegment",
    "DepositType",
    "CustomerType",
    "Meal",
    "ReservedRoomType",
]

expanded_num_cols = baseline_num_cols + [
    "BookingChanges",
]

expanded_cat_cols = baseline_cat_cols + [
    "DistributionChannel",
    "IsRepeatedGuest",
    "HasCompany",
]


# --------------------------------------------------
# 4. Build feature representations
# --------------------------------------------------

def build_representation(num_cols, cat_cols):

    scaler = StandardScaler()
    scaler.fit(df[num_cols], sample_weight=weights)

    X_num = scaler.transform(df[num_cols])

    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    X_cat = encoder.fit_transform(df[cat_cols])

    return np.hstack([X_num, X_cat])


X_baseline = build_representation(
    baseline_num_cols,
    baseline_cat_cols
)

X_expanded = build_representation(
    expanded_num_cols,
    expanded_cat_cols
)

print("\nBaseline representation:", X_baseline.shape)
print("Revised expanded representation:", X_expanded.shape)


# --------------------------------------------------
# 5. Use one shared evaluation sample
# --------------------------------------------------

rng = np.random.default_rng(RANDOM_STATE)
probabilities = weights / weights.sum()

eval_indices = rng.choice(
    len(df),
    size=EVAL_SIZE,
    replace=True,
    p=probabilities
)


# --------------------------------------------------
# 6. Run K-Means experiments
# --------------------------------------------------

def run_experiment(name, X):

    print(f"\n{'=' * 65}")
    print(name)
    print(f"{'=' * 65}")

    X_eval = X[eval_indices]
    results = []

    for k in K_VALUES:

        print(f"\n---------- K = {k} ----------")

        km = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=10
        )

        km.fit(X, sample_weight=weights)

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
        print(weighted_sizes.sort_index().astype(int).to_string())

        results.append({
            "Representation": name,
            "K": k,
            "Silhouette": silhouette,
            "DaviesBouldin": db_score,
        })

    return pd.DataFrame(results)


baseline_results = run_experiment(
    "BASELINE: 11 FEATURES",
    X_baseline
)

expanded_results = run_experiment(
    "REVISED EXPANDED: 15 FEATURES",
    X_expanded
)


# --------------------------------------------------
# 7. Compare representations
# --------------------------------------------------

comparison = pd.concat(
    [baseline_results, expanded_results],
    ignore_index=True
)

print("\n========== FINAL COMPARISON ==========")

print(
    comparison
    .pivot(
        index="K",
        columns="Representation",
        values=["Silhouette", "DaviesBouldin"]
    )
    .round(4)
    .to_string()
)
