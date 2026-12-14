
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score


# 1. Configuration
RANDOM_STATE = 42
SAMPLE_SIZE = 5000

LINKAGES = ("ward", "complete", "average")
K_VALUES = range(5, 10)

ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "data" / "cleaned" / "base_train.csv"
RESULTS_DIR = ROOT / "report" / "clustering_results"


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


# 5. Scale and encode
scaler = StandardScaler()
X_num_scaled = scaler.fit_transform(X_num)

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

X_cat_encoded = encoder.fit_transform(X_cat)

X_ready = np.hstack([
    X_num_scaled,
    X_cat_encoded
])

print("Encoded feature matrix:", X_ready.shape)


# 6. Select random sample without replacement
rng = np.random.default_rng(RANDOM_STATE)

sample_size = min(SAMPLE_SIZE, len(df))

sample_indices = rng.choice(
    len(df),
    size=sample_size,
    replace=False
)

X_sample = X_ready[sample_indices]

print("Sample size:", len(X_sample))


# 7. Default baseline
print("\n========== BASELINE: DEFAULTS ==========")

baseline = AgglomerativeClustering()
baseline_labels = baseline.fit_predict(X_sample)

baseline_sizes = (
    pd.Series(baseline_labels)
    .value_counts()
    .sort_index()
)

baseline_silhouette = silhouette_score(
    X_sample, baseline_labels
)

baseline_db = davies_bouldin_score(
    X_sample, baseline_labels
)

print("Configuration: K=2, linkage=ward")
print("Silhouette:", round(baseline_silhouette, 4))
print("Davies-Bouldin:", round(baseline_db, 4))
print("Cluster sizes:")
print(baseline_sizes.to_string())


# 8. Search different linkage methods and K values
results = []

print("\n========== AGGLOMERATIVE SEARCH ==========")

for linkage_name in LINKAGES:

    for k in K_VALUES:

        print(f"\nRunning linkage={linkage_name}, K={k} ...")

        model = AgglomerativeClustering(
            n_clusters=k,
            linkage=linkage_name,
            metric="euclidean"
        )

        labels = model.fit_predict(X_sample)

        sizes = pd.Series(labels).value_counts()

        silhouette = silhouette_score(
            X_sample, labels, metric="euclidean"
        )

        db_score = davies_bouldin_score(
            X_sample, labels
        )

        row = {
            "Linkage": linkage_name,
            "K": k,
            "Silhouette": silhouette,
            "DaviesBouldin": db_score,
            "SmallestCluster": int(sizes.min()),
            "LargestCluster": int(sizes.max())
        }

        results.append(row)

        print("Silhouette:", round(silhouette, 4))
        print("Davies-Bouldin:", round(db_score, 4))
        print("Smallest cluster:", int(sizes.min()))
        print("Largest cluster:", int(sizes.max()))


# 9. Save results
results_df = pd.DataFrame(results)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    RESULTS_DIR / "agglomerative_results.csv",
    index=False
)

print("\n========== SEARCH RESULTS ==========")
print(results_df.round(4).to_string(index=False))


# 10. Display Ward K=7
selected = results_df[
    (results_df["Linkage"] == "ward") &
    (results_df["K"] == 7)
]

print("\n========== WARD K=7 ==========")
print(selected.round(4).to_string(index=False))

print("\nResults saved successfully!")
