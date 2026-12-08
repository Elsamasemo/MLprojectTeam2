"""
DBSCAN experiments for the CSE382 project.

Reproduces the documented 5,000-observation frequency-proportional sample.
The sample is drawn WITH replacement. SampleWeight determines sampling
probabilities; ordinary sklearn DBSCAN does not receive SampleWeight here.

Run from the project root:
    .venv\Scripts\python.exe src\clustering\dbscan_experiments.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.neighbors import NearestNeighbors


# ---------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------

RANDOM_STATE = 42
SAMPLE_SIZE = 5_000

INITIAL_EPS = (0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.2, 2.5)
INITIAL_MIN_SAMPLES = (5, 10, 15)

# The report says "1.30 through 1.70" but does not record the increment.
# This script makes the increment explicit: 0.05.
REFINED_EPS = tuple(np.round(np.arange(1.30, 1.7001, 0.05), 2))
REFINED_MIN_SAMPLES = (10, 15, 20)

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
print("Euclidean distance is used throughout.")


# ---------------------------------------------------------------------
# 4. Evaluation helper
# ---------------------------------------------------------------------

def evaluate_dbscan(eps, min_samples, stage):
    """Fit DBSCAN and report metrics on non-noise observations only."""

    model = DBSCAN(
        eps=float(eps),
        min_samples=int(min_samples),
        metric="euclidean",
    )
    labels = model.fit_predict(X_sample)

    noise_mask = labels == -1
    non_noise_mask = ~noise_mask

    noise_count = int(noise_mask.sum())
    noise_pct = 100.0 * noise_count / len(labels)
    non_noise_labels = labels[non_noise_mask]
    unique_clusters = np.unique(non_noise_labels)
    cluster_count = len(unique_clusters)

    if cluster_count >= 2 and non_noise_mask.sum() > cluster_count:
        X_non_noise = X_sample[non_noise_mask]
        silhouette = silhouette_score(
            X_non_noise,
            non_noise_labels,
            metric="euclidean",
        )
        db_score = davies_bouldin_score(X_non_noise, non_noise_labels)
    else:
        silhouette = np.nan
        db_score = np.nan

    if cluster_count:
        sizes = pd.Series(non_noise_labels).value_counts()
        smallest = int(sizes.min())
        largest = int(sizes.max())
    else:
        smallest = 0
        largest = 0

    result = {
        "Stage": stage,
        "eps": float(eps),
        "min_samples": int(min_samples),
        "Clusters": cluster_count,
        "NoiseCount": noise_count,
        "NoisePercent": noise_pct,
        "SmallestCluster": smallest,
        "LargestCluster": largest,
        "SilhouetteNonNoise": silhouette,
        "DaviesBouldinNonNoise": db_score,
    }

    print(
        f"{stage:8s} eps={eps:.2f}, min_samples={min_samples:2d} | "
        f"clusters={cluster_count:2d}, noise={noise_count:4d} "
        f"({noise_pct:5.2f}%), largest={largest:4d}, "
        f"silhouette={silhouette:.4f}, DB={db_score:.4f}"
        if np.isfinite(silhouette) and np.isfinite(db_score)
        else
        f"{stage:8s} eps={eps:.2f}, min_samples={min_samples:2d} | "
        f"clusters={cluster_count:2d}, noise={noise_count:4d} "
        f"({noise_pct:5.2f}%), largest={largest:4d}, "
        "metrics=undefined"
    )

    return result, labels


# ---------------------------------------------------------------------
# 5. Baseline: scikit-learn DBSCAN defaults
# ---------------------------------------------------------------------
# DBSCAN defaults: eps=0.5 and min_samples=5.

print("\n========== BASELINE: SCIKIT-LEARN DEFAULTS ==========")
baseline_result, _ = evaluate_dbscan(0.5, 5, "baseline")


# ---------------------------------------------------------------------
# 6. 10th-nearest-neighbor distance diagnostic
# ---------------------------------------------------------------------

print("\n========== 10TH-NEAREST-NEIGHBOR DISTANCES ==========")

neighbors = NearestNeighbors(n_neighbors=10, metric="euclidean")
neighbors.fit(X_sample)
distances, _ = neighbors.kneighbors(X_sample)

k_distance = np.sort(distances[:, -1])

for percentile in (25, 50, 75, 90, 95, 99):
    value = np.percentile(k_distance, percentile)
    print(f"{percentile}th percentile: {value:.4f}")


# ---------------------------------------------------------------------
# 7. Initial grid
# ---------------------------------------------------------------------

results = [baseline_result]
labels_by_config = {}

print("\n========== INITIAL GRID ==========")

for eps in INITIAL_EPS:
    for min_samples in INITIAL_MIN_SAMPLES:
        result, labels = evaluate_dbscan(eps, min_samples, "initial")
        results.append(result)
        labels_by_config[(float(eps), int(min_samples))] = labels


# ---------------------------------------------------------------------
# 8. Refined grid
# ---------------------------------------------------------------------

print("\n========== REFINED GRID ==========")
print("Refined eps values:", REFINED_EPS)
print("Refined min_samples values:", REFINED_MIN_SAMPLES)

for eps in REFINED_EPS:
    for min_samples in REFINED_MIN_SAMPLES:
        # Avoid rerunning combinations already evaluated in the initial grid.
        config = (float(eps), int(min_samples))
        if config in labels_by_config:
            continue

        result, labels = evaluate_dbscan(eps, min_samples, "refined")
        results.append(result)
        labels_by_config[config] = labels


# ---------------------------------------------------------------------
# 9. Reproduced representative configuration
# ---------------------------------------------------------------------

print("\n========== REPRODUCED CONFIGURATION ==========")

selected_config = (1.5, 15)
selected_labels = labels_by_config[selected_config]

selected_sizes = (
    pd.Series(selected_labels[selected_labels != -1])
    .value_counts()
    .sort_index()
)

selected_noise = int((selected_labels == -1).sum())

print("Configuration: eps=1.5, min_samples=15, metric='euclidean'")
print("Non-noise clusters:", len(selected_sizes))
print("Noise observations:", selected_noise)
print("Noise percentage:", round(100 * selected_noise / SAMPLE_SIZE, 2))
print("Non-noise cluster sizes:")
print(selected_sizes.to_string())


# ---------------------------------------------------------------------
# 10. Results table
# ---------------------------------------------------------------------

results_df = pd.DataFrame(results)

print("\n========== ALL RESULTS ==========")
print(results_df.round(4).to_string(index=False))

print(
    "\nInterpretation reminder: DBSCAN metrics above are calculated only "
    "on non-noise observations. They do not evaluate the noise points. "
    "The frequency-proportional sample is drawn with replacement, which "
    "can affect local density counts."
)
