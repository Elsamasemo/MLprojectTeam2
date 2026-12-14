
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from scipy.sparse import hstack
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

RANDOM_STATE = 42

PCA_SAMPLE_SIZE = 10_000
DENDROGRAM_SAMPLE_SIZE = 200

BEST_K = 7

ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = ROOT / "data" / "cleaned" / "base_train.csv"
REPORT_DIR = ROOT / "report"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load the clustering data
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# --------------------------------------------------
# 3. Select the 11 clustering features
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

X_num = df[num_cols].copy()
X_cat = df[cat_cols].copy()


# --------------------------------------------------
# 4. Apply preprocessing
# --------------------------------------------------

# Fill missing numerical values with the median
X_num = X_num.fillna(X_num.median())

# Fill missing categorical values and convert to strings
X_cat = X_cat.fillna("Unknown").astype(str)

# Scale numerical features
scaler = StandardScaler()
X_num_scaled = scaler.fit_transform(X_num)

# One-hot encode categorical features
encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=True
)

X_cat_encoded = encoder.fit_transform(X_cat)

# Combine numerical and categorical features
X_ready = hstack([
    X_num_scaled,
    X_cat_encoded
]).tocsr()

print("Encoded feature matrix:", X_ready.shape)


# --------------------------------------------------
# 5. Fit K-Means with K=7
# --------------------------------------------------

kmeans = KMeans(
    n_clusters=BEST_K,
    random_state=RANDOM_STATE,
    n_init=10
)

kmeans.fit(X_ready)

print("K-Means model fitted with K =", BEST_K)


# --------------------------------------------------
# 6. PCA visualization
# --------------------------------------------------

print("\nGenerating PCA visualization...")

rng_pca = np.random.default_rng(RANDOM_STATE)

pca_size = min(PCA_SAMPLE_SIZE, len(df))

pca_indices = rng_pca.choice(
    len(df),
    size=pca_size,
    replace=False
)

# PCA needs a dense matrix, so convert only the selected sample
X_pca_sample = X_ready[pca_indices].toarray()

pca_labels = kmeans.labels_[pca_indices]

pca = PCA(n_components=2, random_state=RANDOM_STATE)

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
    "PCA Visualization of K-Means Clusters (K=7)"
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

rng_dendrogram = np.random.default_rng(RANDOM_STATE + 1)

dendrogram_size = min(DENDROGRAM_SAMPLE_SIZE, len(df))

dendrogram_indices = rng_dendrogram.choice(
    len(df),
    size=dendrogram_size,
    replace=False
)

# Convert only the small dendrogram sample to dense format
X_dendrogram_sample = X_ready[dendrogram_indices].toarray()

# Ward linkage using Euclidean distance
linkage_matrix = linkage(
    X_dendrogram_sample,
    method="ward",
    metric="euclidean"
)

# Calculate a cut distance intended to produce BEST_K clusters
cut_index = dendrogram_size - BEST_K - 1

lower_distance = linkage_matrix[cut_index, 2]
upper_distance = linkage_matrix[cut_index + 1, 2]

dendrogram_cut_distance = (lower_distance + upper_distance) / 2

dendrogram_labels = fcluster(
    linkage_matrix,
    t=dendrogram_cut_distance,
    criterion="distance"
)

number_of_clusters = len(np.unique(dendrogram_labels))

print("Dendrogram sample size:", dendrogram_size)
print("Cut distance:", round(dendrogram_cut_distance, 4))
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
    y=dendrogram_cut_distance,
    linestyle="--",
    label=f"Approximate {BEST_K}-cluster cut"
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
