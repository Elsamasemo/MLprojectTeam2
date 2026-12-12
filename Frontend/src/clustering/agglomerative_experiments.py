"""
Agglomerative clustering experiments for the CSE382 project.

Reproduces the documented 5,000-observation frequency-proportional sample.
The sample is drawn WITH replacement. SampleWeight is used to define sampling
probabilities, not passed as a fit weight to AgglomerativeClustering.

Run from the project root:
    .venv\Scripts\python.exe src\clustering\agglomerative_experiments.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score


# ---------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------

RANDOM_STATE = 42
SAMPLE_SIZE = 5_000

LINKAGES = ("ward", "complete", "average")
K_VALUES = range(5, 10)

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "best_train_weighted.csv"


# ---------------------------------------------------------------------
# 2. Load data and reproduce the approved representation
# ---------------------------------------------------------------------

df = pd.read_csv(DATA_PATH)
weights = df["SampleWeight"].to_numpy(dtype=float)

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

scaler = StandardScaler()
scaler.fit(df[num_cols], sample_weight=weights)
X_num_scaled = scaler.transform(df[num_cols])

encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
X_cat_encoded = encoder.fit_transform(df[cat_cols])

X_ready = np.hstack((X_num_scaled, X_cat_encoded))

print("Dataset shape:", df.shape)
print("Physical rows:", len(df))
print("Represented bookings:", int(weights.sum()))
print("Encoded feature matrix:", X_ready.shape)


# ---------------------------------------------------------------------
# 3. Reproduce the frequency-proportional sample
# ---------------------------------------------------------------------

rng = np.random.default_rng(RANDOM_STATE)
probabilities = weights / weights.sum()

sample_indices = rng.choice(
    len(df),
    size=SAMPLE_SIZE,
    replace=True,
    p=probabilities,
)
X_sample = X_ready[sample_indices]

print(f"\nSample size: {len(X_sample)} (with replacement)")
print("Random state:", RANDOM_STATE)


# ---------------------------------------------------------------------
# 4. Baseline: scikit-learn defaults
# ---------------------------------------------------------------------
# AgglomerativeClustering defaults to n_clusters=2 and linkage="ward".
# This is explicitly labelled as a library-default baseline.

print("\n========== BASELINE: SCIKIT-LEARN DEFAULTS ==========")

baseline = AgglomerativeClustering()
baseline_labels = baseline.fit_predict(X_sample)

baseline_sizes = pd.Series(baseline_labels).value_counts().sort_index()
baseline_silhouette = silhouette_score(X_sample, baseline_labels)
baseline_db = davies_bouldin_score(X_sample, baseline_labels)

print("Configuration: n_clusters=2, linkage='ward' (library defaults)")
print("Silhouette:", round(baseline_silhouette, 4))
print("Davies-Bouldin:", round(baseline_db, 4))
print("Cluster sizes:")
print(baseline_sizes.to_string())


# ---------------------------------------------------------------------
# 5. Systematic search: linkage x number of clusters
# ---------------------------------------------------------------------

results = []

print("\n========== AGGLOMERATIVE SEARCH ==========")

for linkage_name in LINKAGES:
    for k in K_VALUES:
        print(f"\nRunning linkage={linkage_name}, K={k} ...")

        model = AgglomerativeClustering(
            n_clusters=k,
            linkage=linkage_name,
            metric="euclidean",
        )
        labels = model.fit_predict(X_sample)

        sizes = pd.Series(labels).value_counts()
        silhouette = silhouette_score(X_sample, labels, metric="euclidean")
        db_score = davies_bouldin_score(X_sample, labels)

        row = {
            "Linkage": linkage_name,
            "K": k,
            "Silhouette": silhouette,
            "DaviesBouldin": db_score,
            "SmallestCluster": int(sizes.min()),
            "LargestCluster": int(sizes.max()),
        }
        results.append(row)

        print("Silhouette:", round(silhouette, 4))
        print("Davies-Bouldin:", round(db_score, 4))
        print("Smallest cluster:", int(sizes.min()))
        print("Largest cluster:", int(sizes.max()))


# ---------------------------------------------------------------------
# 6. Final table and selected configuration
# ---------------------------------------------------------------------

results_df = pd.DataFrame(results)

print("\n========== SEARCH RESULTS ==========")
print(results_df.round(4).to_string(index=False))

selected = results_df[
    (results_df["Linkage"] == "ward") & (results_df["K"] == 7)
]
print("\n========== DOCUMENTED PRACTICAL SELECTION ==========")
print(selected.round(4).to_string(index=False))

print(
    "\nNote: the practical Ward K=7 choice is not necessarily the "
    "numerical optimum. Inspect cluster-size balance and usefulness "
    "alongside internal metrics."
)
