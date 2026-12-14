
from pathlib import Path
import time

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.neighbors import NearestNeighbors


# 1. Configuration
RANDOM_STATE = 42
SAMPLE_SIZE = 5000
SILHOUETTE_SAMPLE_SIZE = 2000

INITIAL_EPS = (0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.2, 2.5)
INITIAL_MIN_SAMPLES = (5, 10, 15)

REFINED_EPS = tuple(
    np.round(np.arange(1.30, 1.7001, 0.05), 2)
)
REFINED_MIN_SAMPLES = (10, 15, 20)

ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "data" / "cleaned" / "clustering_data.csv"
RESULTS_DIR = ROOT / "report" / "clustering_results"


# 2. Load dataset
df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# 3. Select the same 13 features used by K-Means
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


# 4. Scale and encode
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


# 5. Random sample without replacement
rng = np.random.default_rng(RANDOM_STATE)

sample_size = min(SAMPLE_SIZE, len(df))

sample_indices = rng.choice(
    len(df),
    size=sample_size,
    replace=False
)

X_sample = X_ready[sample_indices]

print("Sample size:", len(X_sample))
print("Euclidean distance is used throughout.")


# 6. Evaluation function
def evaluate_dbscan(eps, min_samples, stage):

    model = DBSCAN(
        eps=float(eps),
        min_samples=int(min_samples),
        metric="euclidean"
    )

    start_time = time.perf_counter()
    labels = model.fit_predict(X_sample)
    training_time = time.perf_counter() - start_time

    noise_mask = labels == -1
    non_noise_mask = ~noise_mask

    noise_count = int(noise_mask.sum())
    noise_pct = 100 * noise_count / len(labels)

    non_noise_labels = labels[non_noise_mask]
    X_non_noise = X_sample[non_noise_mask]

    cluster_count = len(np.unique(non_noise_labels))

    silhouette = np.nan
    db_score = np.nan

    if cluster_count >= 2 and len(non_noise_labels) > cluster_count:

        silhouette = silhouette_score(
            X_non_noise,
            non_noise_labels,
            metric="euclidean",
            sample_size=min(
                SILHOUETTE_SAMPLE_SIZE,
                len(non_noise_labels)
            ),
            random_state=RANDOM_STATE
        )

        db_score = davies_bouldin_score(
            X_non_noise,
            non_noise_labels
        )

    if cluster_count > 0:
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
        "TrainingTimeSeconds": training_time
    }

    print(
        f"{stage:8s} eps={eps:.2f}, "
        f"min_samples={min_samples:2d} | "
        f"clusters={cluster_count:2d}, "
        f"noise={noise_count:4d} ({noise_pct:5.2f}%), "
        f"smallest={smallest:4d}, "
        f"largest={largest:4d}, "
        f"silhouette={silhouette:.4f}, "
        f"DB={db_score:.4f}, "
        f"time={training_time:.2f}s"
    )

    return result, labels


# 7. Default baseline
print("\n========== BASELINE: DEFAULTS ==========")

baseline_result, baseline_labels = evaluate_dbscan(
    0.5, 5, "baseline"
)


# 8. 10th-nearest-neighbor diagnostic
print("\n========== 10TH-NEAREST-NEIGHBOR DISTANCES ==========")

neighbors = NearestNeighbors(
    n_neighbors=10,
    metric="euclidean"
)

neighbors.fit(X_sample)

distances, _ = neighbors.kneighbors(X_sample)

k_distance = np.sort(distances[:, -1])

for percentile in (25, 50, 75, 90, 95, 99):
    value = np.percentile(k_distance, percentile)
    print(f"{percentile}th percentile: {value:.4f}")


# 9. Initial and refined experiments
results = [baseline_result]
labels_by_config = {}

print("\n========== INITIAL GRID ==========")

for eps in INITIAL_EPS:
    for min_samples in INITIAL_MIN_SAMPLES:

        result, labels = evaluate_dbscan(
            eps, min_samples, "initial"
        )

        results.append(result)
        labels_by_config[(float(eps), int(min_samples))] = labels


print("\n========== REFINED GRID ==========")

print("Refined eps values:", REFINED_EPS)
print("Refined min_samples values:", REFINED_MIN_SAMPLES)

for eps in REFINED_EPS:
    for min_samples in REFINED_MIN_SAMPLES:

        config = (float(eps), int(min_samples))

        if config in labels_by_config:
            continue

        result, labels = evaluate_dbscan(
            eps, min_samples, "refined"
        )

        results.append(result)
        labels_by_config[config] = labels


# 10. Inspect representative configuration
print("\n========== REPRESENTATIVE CONFIGURATION ==========")

selected_config = (1.5, 15)
selected_labels = labels_by_config[selected_config]

selected_sizes = (
    pd.Series(selected_labels[selected_labels != -1])
    .value_counts()
    .sort_index()
)

selected_noise = int((selected_labels == -1).sum())

print("Configuration: eps=1.5, min_samples=15")
print("Non-noise clusters:", len(selected_sizes))
print("Noise observations:", selected_noise)
print(
    "Noise percentage:",
    round(100 * selected_noise / SAMPLE_SIZE, 2)
)

print("Non-noise cluster sizes:")
print(selected_sizes.to_string())


# 11. Save results
results_df = pd.DataFrame(results)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    RESULTS_DIR / "dbscan_results.csv",
    index=False
)

print("\n========== ALL RESULTS ==========")
print(results_df.round(4).to_string(index=False))

print("\nEvaluation notes:")
print("- DBSCAN metrics exclude noise observations.")
print("- Silhouette uses a random sample of up to 2,000 non-noise rows.")
print("- Davies-Bouldin uses all non-noise rows.")
print("- Training time measures DBSCAN fitting, not metric calculation.")
print("- Sampling is without replacement.")

print("\nResults saved successfully!")
