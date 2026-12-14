
from pathlib import Path
import time

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score


# ==================================================
# 1. Configuration
# ==================================================

RANDOM_STATE = 42
SAMPLE_SIZE = 5000

LINKAGES = ("ward", "complete", "average")
K_VALUES = range(5, 10)

BASELINE_K = 2
SELECTED_LINKAGE = "ward"
SELECTED_K = 6

ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "data" / "cleaned" / "clustering_data.csv"
RESULTS_DIR = ROOT / "report" / "clustering_results"


# ==================================================
# 2. Load dataset
# ==================================================

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# ==================================================
# 3. Select the same 13 features used by K-Means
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
# 4. Scale and encode
# ==================================================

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


# ==================================================
# 5. Select reproducible random sample
# ==================================================

rng = np.random.default_rng(RANDOM_STATE)

sample_size = min(SAMPLE_SIZE, len(df))

sample_indices = rng.choice(
    len(df),
    size=sample_size,
    replace=False
)

X_sample = X_ready[sample_indices]

print("Sample size:", len(X_sample))


# ==================================================
# 6. Baseline experiment
# ==================================================

print("\n========== BASELINE: WARD K=2 ==========")

baseline = AgglomerativeClustering(
    n_clusters=BASELINE_K,
    linkage="ward",
    metric="euclidean"
)

start_time = time.perf_counter()
baseline_labels = baseline.fit_predict(X_sample)
baseline_time = time.perf_counter() - start_time

baseline_sizes = (
    pd.Series(baseline_labels)
    .value_counts()
    .sort_index()
)

baseline_silhouette = silhouette_score(
    X_sample,
    baseline_labels
)

baseline_db = davies_bouldin_score(
    X_sample,
    baseline_labels
)

print("Configuration: K=2, linkage=ward")
print("Silhouette:", round(baseline_silhouette, 4))
print("Davies-Bouldin:", round(baseline_db, 4))
print("Training time (seconds):", round(baseline_time, 4))
print("Cluster sizes:")
print(baseline_sizes.to_string())


# ==================================================
# 7. Optimization search
# ==================================================

results = []

results.append({
    "Experiment": "Baseline",
    "Linkage": "ward",
    "K": BASELINE_K,
    "Silhouette": baseline_silhouette,
    "DaviesBouldin": baseline_db,
    "SmallestCluster": int(baseline_sizes.min()),
    "LargestCluster": int(baseline_sizes.max()),
    "TrainingTimeSeconds": baseline_time,
    "Selected": False
})

print("\n========== AGGLOMERATIVE OPTIMIZATION SEARCH ==========")

for linkage_name in LINKAGES:

    for k in K_VALUES:

        print(f"\nRunning linkage={linkage_name}, K={k} ...")

        model = AgglomerativeClustering(
            n_clusters=k,
            linkage=linkage_name,
            metric="euclidean"
        )

        start_time = time.perf_counter()
        labels = model.fit_predict(X_sample)
        training_time = time.perf_counter() - start_time

        sizes = pd.Series(labels).value_counts()

        silhouette = silhouette_score(
            X_sample,
            labels,
            metric="euclidean"
        )

        db_score = davies_bouldin_score(
            X_sample,
            labels
        )

        is_selected = (
            linkage_name == SELECTED_LINKAGE
            and k == SELECTED_K
        )

        row = {
            "Experiment": "Optimization search",
            "Linkage": linkage_name,
            "K": k,
            "Silhouette": silhouette,
            "DaviesBouldin": db_score,
            "SmallestCluster": int(sizes.min()),
            "LargestCluster": int(sizes.max()),
            "TrainingTimeSeconds": training_time,
            "Selected": is_selected
        }

        results.append(row)

        print("Silhouette:", round(silhouette, 4))
        print("Davies-Bouldin:", round(db_score, 4))
        print("Training time (seconds):", round(training_time, 4))
        print("Smallest cluster:", int(sizes.min()))
        print("Largest cluster:", int(sizes.max()))


# ==================================================
# 8. Save results
# ==================================================

results_df = pd.DataFrame(results)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    RESULTS_DIR / "agglomerative_results.csv",
    index=False
)


# ==================================================
# 9. Display baseline and optimization comparison
# ==================================================

print("\n========== BASELINE AND OPTIMIZATION RESULTS ==========")
print(results_df.round(4).to_string(index=False))


# ==================================================
# 10. Display selected configuration
# ==================================================

selected = results_df[results_df["Selected"] == True]

print("\n========== SELECTED AGGLOMERATIVE CONFIGURATION ==========")
print(selected.round(4).to_string(index=False))

print("\nResults saved successfully!")
