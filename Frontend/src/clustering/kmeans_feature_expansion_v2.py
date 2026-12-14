
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

from scipy.sparse import hstack


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

RANDOM_STATE = 42
K_VALUES = range(2, 9)
EVAL_SIZE = 5_000

ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = ROOT / "data" / "cleaned" / "base_train.csv"

OUTPUT_DIR = ROOT / "report" / "clustering_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)
print("Physical rows:", len(df))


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
    "PreviousCancellations",
]

expanded_cat_cols = baseline_cat_cols + [
    "DistributionChannel",
    "IsRepeatedGuest",
    "HasCompany",
]


# --------------------------------------------------
# 4. Verify required columns
# --------------------------------------------------

required_cols = (
    expanded_num_cols + expanded_cat_cols
)

missing_cols = [
    col for col in required_cols
    if col not in df.columns
]

if missing_cols:
    raise ValueError(
        f"Missing columns in dataset: {missing_cols}"
    )


# --------------------------------------------------
# 5. Build feature representations
# --------------------------------------------------

def build_representation(num_cols, cat_cols):

    X_num = df[num_cols].copy()
    X_cat = df[cat_cols].copy()

    # Handle missing values
    X_num = X_num.fillna(X_num.median())
    X_cat = X_cat.fillna("Unknown").astype(str)

    # Scale numerical features
    scaler = StandardScaler()
    X_num_scaled = scaler.fit_transform(X_num)

    # Encode categorical features
    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=True
    )

    X_cat_encoded = encoder.fit_transform(X_cat)

    # Combine numerical and categorical features
    X = hstack([
        X_num_scaled,
        X_cat_encoded
    ]).tocsr()

    return X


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
# 6. Create one shared evaluation sample
# --------------------------------------------------

rng = np.random.default_rng(RANDOM_STATE)

eval_size = min(EVAL_SIZE, len(df))

eval_indices = rng.choice(
    len(df),
    size=eval_size,
    replace=False
)


# --------------------------------------------------
# 7. Run K-Means experiments
# --------------------------------------------------

def run_experiment(name, X):

    print(f"\n{'=' * 65}")
    print(name)
    print(f"{'=' * 65}")

    X_eval = X[eval_indices].toarray()

    results = []

    for k in K_VALUES:

        print(f"\n---------- K = {k} ----------")

        km = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=10
        )

        # Fit on the full dataset
        km.fit(X)

        labels = km.labels_
        eval_labels = labels[eval_indices]

        # Evaluate on the shared sample
        silhouette = silhouette_score(
            X_eval,
            eval_labels,
            metric="euclidean"
        )

        db_score = davies_bouldin_score(
            X_eval,
            eval_labels
        )

        # Calculate cluster sizes
        cluster_sizes = (
            pd.Series(labels)
            .value_counts()
            .sort_index()
        )

        print("Silhouette:", round(silhouette, 4))
        print("Davies-Bouldin:", round(db_score, 4))
        print("Cluster sizes:")
        print(cluster_sizes.to_string())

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
# 8. Compare representations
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


# --------------------------------------------------
# 9. Save results
# --------------------------------------------------

comparison_path = (
    OUTPUT_DIR / "feature_expansion_v2_comparison.csv"
)

comparison.to_csv(
    comparison_path,
    index=False
)

print("\nComparison saved to:", comparison_path)

print("\n========== EXPERIMENT COMPLETE ==========")
print("Output file exists:", comparison_path.exists())
