
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from scipy.cluster.hierarchy import linkage, dendrogram, fcluster


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

RANDOM_STATE = 42

PCA_SAMPLE_SIZE = 10_000
DENDROGRAM_SAMPLE_SIZE = 200

BEST_K = 7
DENDROGRAM_CUT_DISTANCE = 10.1097

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "best_train_weighted.csv"
REPORT_DIR = ROOT / "report"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load the approved clustering data
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

weights = df["SampleWeight"].to_numpy(dtype=float)

print("Dataset shape:", df.shape)
print("Represented bookings:", int(weights.sum()))


# --------------------------------------------------
# 3. Select the same approved 11 features
# --------------------------------------------------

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

X_num = df[num_cols]
X_cat = df[cat_cols]


# --------------------------------------------------
# 4. Apply the same preprocessing
# --------------------------------------------------

scaler = StandardScaler()

scaler.fit(X_num, sample_weight=weights)

X_num_scaled = scaler.transform(X_num)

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


# --------------------------------------------------
# 5. Refit the approved weighted K-Means model
# --------------------------------------------------

kmeans = KMeans(
    n_clusters=BEST_K,
    random_state=RANDOM_STATE,
    n_init=10
)

kmeans.fit(X_ready, sample_weight=weights)

print("K-Means model fitted with K =", BEST_K)


# --------------------------------------------------
# 6. PCA visualization
# --------------------------------------------------

print("\nGenerating PCA visualization...")

rng_pca = np.random.default_rng(RANDOM_STATE)

probabilities = weights / weights.sum()

pca_indices = rng_pca.choice(
    len(df),
    size=PCA_SAMPLE_SIZE,
    replace=True,
    p=probabilities
)

X_pca_sample = X_ready[pca_indices]

pca_labels = kmeans.labels_[pca_indices]

pca = PCA(n_components=2)

X_pca_2d = pca.fit_transform(X_pca_sample)

explained_variance = pca.explained_variance_ratio_

print("PC1 variance:", round(explained_variance[0] * 100, 2), "%")
print("PC2 variance:", round(explained_variance[1] * 100, 2), "%")
print(
    "Total explained variance:",
    round(explained_variance.sum() * 100, 2),
    "%"
)

plt.figure(figsize=(11, 8))

scatter = plt.scatter(
    X_pca_2d[:, 0],
    X_pca_2d[:, 1],
    c=pca_labels,
    cmap="tab10",
    s=8,
    alpha=0.45
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.title(
    "PCA Visualization of Weighted K-Means Clusters (K=7)"
)

plt.legend(
    *scatter.legend_elements(),
    title="Cluster",
    loc="best"
)

plt.figtext(
    0.5,
    0.01,
    f"Explained variance: {explained_variance.sum() * 100:.2f}%",
    ha="center"
)

plt.tight_layout()

pca_path = REPORT_DIR / "clustering_pca.png"

plt.savefig(
    pca_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("PCA saved to:", pca_path)


# --------------------------------------------------
# 7. Hierarchical dendrogram
# --------------------------------------------------

print("\nGenerating hierarchical dendrogram...")

rng_dendrogram = np.random.default_rng(RANDOM_STATE)

dendrogram_indices = rng_dendrogram.choice(
    len(df),
    size=DENDROGRAM_SAMPLE_SIZE,
    replace=True,
    p=probabilities
)

X_dendrogram_sample = X_ready[dendrogram_indices]

# Ward linkage using Euclidean distance
linkage_matrix = linkage(
    X_dendrogram_sample,
    method="ward",
    metric="euclidean"
)

# Verify the number of clusters at the selected cut distance
dendrogram_labels = fcluster(
    linkage_matrix,
    t=DENDROGRAM_CUT_DISTANCE,
    criterion="distance"
)

number_of_clusters = len(np.unique(dendrogram_labels))

print("Dendrogram sample size:", DENDROGRAM_SAMPLE_SIZE)
print("Cut distance:", DENDROGRAM_CUT_DISTANCE)
print("Clusters at cut distance:", number_of_clusters)

plt.figure(figsize=(15, 8))

dendrogram(
    linkage_matrix,
    truncate_mode="lastp",
    p=30,
    show_leaf_counts=True,
    show_contracted=True
)

plt.axhline(
    y=DENDROGRAM_CUT_DISTANCE,
    linestyle="--",
    label=f"7-cluster cut ({DENDROGRAM_CUT_DISTANCE})"
)

plt.title(
    "Hierarchical Clustering Dendrogram (Ward Linkage)"
)

plt.xlabel("Merged observations / clusters")
plt.ylabel("Ward distance")

plt.legend()
plt.tight_layout()

dendrogram_path = REPORT_DIR / "clustering_dendrogram.png"

plt.savefig(
    dendrogram_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Dendrogram saved to:", dendrogram_path)


# --------------------------------------------------
# 8. Final verification
# --------------------------------------------------

print("\n========== VISUALIZATION GENERATION COMPLETE ==========")

print("PCA file exists:", pca_path.exists())
print("Dendrogram file exists:", dendrogram_path.exists())
