
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score


# 1. Configuration
ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "data" / "cleaned" / "base_train.csv"
RESULTS_DIR = ROOT / "report" / "clustering_results"

RANDOM_STATE = 42
K_VALUES = range(2, 9)
EVAL_SIZE = 5000


# 2. Load dataset
df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# 3. Select features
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

X_num = df[num_cols].copy()
X_cat = df[cat_cols].copy()


# 4. Handle missing values
X_num = X_num.fillna(X_num.median())

for col in cat_cols:
    X_cat[col] = X_cat[col].fillna("Unknown").astype(str)


# 5. Scale numerical features
scaler = StandardScaler()
X_num_scaled = scaler.fit_transform(X_num)


# 6. Encode categorical features
encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=True
)

X_cat_encoded = encoder.fit_transform(X_cat)


# 7. Combine features
from scipy.sparse import csr_matrix, hstack

X_ready = hstack([
    csr_matrix(X_num_scaled),
    X_cat_encoded
]).tocsr()

print("Encoded feature matrix:", X_ready.shape)


# 8. Create evaluation sample
rng = np.random.default_rng(RANDOM_STATE)

eval_size = min(EVAL_SIZE, len(df))

eval_indices = rng.choice(
    len(df),
    size=eval_size,
    replace=False
)

X_eval = X_ready[eval_indices]


# 9. Compare K values
results = []

for k in K_VALUES:

    print(f"\n========== K = {k} ==========")

    km = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=10
    )

    km.fit(X_ready)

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

    cluster_sizes = pd.Series(labels).value_counts().sort_index()

    print("Silhouette:", round(silhouette, 4))
    print("Davies-Bouldin:", round(db_score, 4))
    print("Cluster sizes:")
    print(cluster_sizes)

    results.append({
        "K": k,
        "Silhouette": silhouette,
        "DaviesBouldin": db_score
    })


# 10. Save results
results_df = pd.DataFrame(results)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    RESULTS_DIR / "kmeans_results.csv",
    index=False
)

print("\n========== FINAL COMPARISON ==========")
print(results_df.round(4).to_string(index=False))

print("\nResults saved successfully!")
