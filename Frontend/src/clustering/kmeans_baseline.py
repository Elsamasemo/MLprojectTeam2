
from pathlib import Path
import time

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score


# ==================================================
# 1. Configuration
# ==================================================

ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = ROOT / "data" / "cleaned" / "clustering_data.csv"
RESULTS_DIR = ROOT / "report" / "clustering_results"

RANDOM_STATE = 42
K_VALUES = range(2, 9)
BASELINE_K = 2
SELECTED_K = 6
EVAL_SIZE = 5000


# ==================================================
# 2. Load dataset
# ==================================================

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# ==================================================
# 3. Select the 13 clustering features
# ==================================================

num_cols = [
    "LeadTime",
    "TotalNights",
    "Adults",
    "Children",
    "TotalOfSpecialRequests",
    "PreviousCancellations",
    "IsRepeatedGuest",
    "HasCompany",
]

cat_cols = [
    "MarketSegment",
    "DepositType",
    "CustomerType",
    "Meal",
    "ReservedRoomType",
]

X_num = df[num_cols].copy()
X_cat = df[cat_cols].copy()

X_num = X_num.apply(pd.to_numeric, errors="coerce")
X_num = X_num.fillna(X_num.median())

for col in cat_cols:
    X_cat[col] = X_cat[col].fillna("Unknown").astype(str)


# ==================================================
# 4. Scale numerical features
# ==================================================

scaler = StandardScaler()
X_num_scaled = scaler.fit_transform(X_num)


# ==================================================
# 5. Encode categorical features
# ==================================================

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=True
)

X_cat_encoded = encoder.fit_transform(X_cat)


# ==================================================
# 6. Combine features
# ==================================================

X_ready = hstack([
    csr_matrix(X_num_scaled),
    X_cat_encoded
]).tocsr()

print("Encoded feature matrix:", X_ready.shape)


# ==================================================
# 7. Create fixed evaluation sample
# ==================================================

rng = np.random.default_rng(RANDOM_STATE)

eval_size = min(EVAL_SIZE, len(df))

eval_indices = rng.choice(
    len(df),
    size=eval_size,
    replace=False
)

X_eval = X_ready[eval_indices]

print("Evaluation sample size:", eval_size)


# ==================================================
# 8. Baseline and optimization experiments
# ==================================================

results = []
cluster_size_results = []

for k in K_VALUES:

    experiment_type = (
        "Baseline" if k == BASELINE_K
        else "Optimization search"
    )

    print(f"\n========== {experiment_type}: K = {k} ==========")

    km = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=10
    )

    start_time = time.perf_counter()
    km.fit(X_ready)
    training_time = time.perf_counter() - start_time

    labels = km.labels_
    eval_labels = labels[eval_indices]

    silhouette = silhouette_score(
        X_eval,
        eval_labels,
        metric="euclidean"
    )

    db_score = davies_bouldin_score(
        X_eval.toarray(),
        eval_labels
    )

    cluster_sizes = (
        pd.Series(labels)
        .value_counts()
        .sort_index()
    )

    print("Silhouette:", round(silhouette, 4))
    print("Davies-Bouldin:", round(db_score, 4))
    print("Training time (seconds):", round(training_time, 4))
    print("Cluster sizes:")
    print(cluster_sizes)

    results.append({
        "Experiment": experiment_type,
        "K": k,
        "Silhouette": silhouette,
        "DaviesBouldin": db_score,
        "TrainingTimeSeconds": training_time,
        "Selected": k == SELECTED_K
    })

    for cluster_id, size in cluster_sizes.items():
        cluster_size_results.append({
            "K": k,
            "Cluster": cluster_id,
            "Size": size
        })


# ==================================================
# 9. Save results
# ==================================================

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULTS_DIR / "kmeans_results.csv",
    index=False
)

pd.DataFrame(cluster_size_results).to_csv(
    RESULTS_DIR / "kmeans_cluster_sizes_by_k.csv",
    index=False
)


# ==================================================
# 10. Final comparison
# ==================================================

print("\n========== FINAL COMPARISON ==========")
print(results_df.round(4).to_string(index=False))

print("\n========== BASELINE CONFIGURATION ==========")
baseline_result = results_df[results_df["K"] == BASELINE_K]
print(baseline_result.round(4).to_string(index=False))

print("\n========== SELECTED K-MEANS CONFIGURATION ==========")
selected_result = results_df[results_df["K"] == SELECTED_K]
print(selected_result.round(4).to_string(index=False))

print("\nResults saved successfully!")
