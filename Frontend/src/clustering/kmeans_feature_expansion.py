
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

from scipy.sparse import hstack


# 1. Configuration
RANDOM_STATE = 42
K_VALUES = range(2, 9)
EVAL_SIZE = 5_000

ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = ROOT / "data" / "cleaned" / "clustering_data.csv"

OUTPUT_DIR = ROOT / "report" / "clustering_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# 2. Load dataset
df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# 3. Define feature representations
all_num_cols = [
    "LeadTime",
    "TotalNights",
    "Adults",
    "Children",
    "TotalOfSpecialRequests",
    "PreviousCancellations",
    "IsRepeatedGuest",
    "HasCompany",
]

all_cat_cols = [
    "MarketSegment",
    "DepositType",
    "CustomerType",
    "Meal",
    "ReservedRoomType",
]

reduced_num_cols = [
    "LeadTime",
    "TotalNights",
    "Adults",
    "Children",
    "TotalOfSpecialRequests",
]

reduced_cat_cols = all_cat_cols.copy()


# 4. Build feature representation
def build_representation(num_cols, cat_cols, indices):

    X_num = df.iloc[indices][num_cols].copy()
    X_cat = df.iloc[indices][cat_cols].copy()

    X_num = X_num.apply(pd.to_numeric, errors="coerce")
    X_num = X_num.fillna(X_num.median())

    X_cat = X_cat.fillna("Unknown").astype(str)

    scaler = StandardScaler()
    X_num_scaled = scaler.fit_transform(X_num)

    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=True
    )

    X_cat_encoded = encoder.fit_transform(X_cat)

    return hstack([
        X_num_scaled,
        X_cat_encoded
    ]).tocsr()


# 5. Create one shared sample
rng = np.random.default_rng(RANDOM_STATE)

eval_size = min(EVAL_SIZE, len(df))

eval_indices = rng.choice(
    len(df),
    size=eval_size,
    replace=False
)

print("\nEvaluation sample size:", eval_size)


# 6. Build both representations on the same sample
X_full = build_representation(
    all_num_cols,
    all_cat_cols,
    eval_indices
)

X_reduced = build_representation(
    reduced_num_cols,
    reduced_cat_cols,
    eval_indices
)

print("Full representation:", X_full.shape)
print("Reduced representation:", X_reduced.shape)


# 7. Run experiments
def run_experiment(name, X):

    print(f"\n{'=' * 60}")
    print(name)
    print(f"{'=' * 60}")

    results = []

    for k in K_VALUES:

        km = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=10
        )

        labels = km.fit_predict(X)

        silhouette = silhouette_score(
            X,
            labels,
            metric="euclidean"
        )

        db_score = davies_bouldin_score(
            X.toarray(),
            labels
        )

        cluster_sizes = (
            pd.Series(labels)
            .value_counts()
            .sort_index()
        )

        print(f"\nK = {k}")
        print("Silhouette:", round(silhouette, 4))
        print("Davies-Bouldin:", round(db_score, 4))
        print("Smallest cluster:", cluster_sizes.min())
        print("Largest cluster:", cluster_sizes.max())

        results.append({
            "Representation": name,
            "K": k,
            "Silhouette": silhouette,
            "DaviesBouldin": db_score,
            "SmallestCluster": cluster_sizes.min(),
            "LargestCluster": cluster_sizes.max(),
        })

    return pd.DataFrame(results)


full_results = run_experiment(
    "FULL: 13 FEATURES",
    X_full
)

reduced_results = run_experiment(
    "REDUCED: 10 FEATURES",
    X_reduced
)


# 8. Compare results
comparison = pd.concat(
    [full_results, reduced_results],
    ignore_index=True
)

print("\n========== FINAL COMPARISON ==========")

print(comparison.round(4).to_string(index=False))

comparison_path = (
    OUTPUT_DIR / "feature_selection_comparison.csv"
)

comparison.to_csv(
    comparison_path,
    index=False
)

print("\nComparison saved to:", comparison_path)
