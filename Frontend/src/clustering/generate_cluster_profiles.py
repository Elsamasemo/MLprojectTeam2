
from pathlib import Path

import pandas as pd

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans

from scipy.sparse import csr_matrix, hstack


# ==================================================
# 1. Configuration
# ==================================================

RANDOM_STATE = 42
N_CLUSTERS_VALUES = [6, 7]

ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = ROOT / "data" / "cleaned" / "clustering_data.csv"
OUTPUT_DIR = ROOT / "report" / "clustering_results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. Load dataset
# ==================================================

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)
print("Number of rows:", len(df))


# ==================================================
# 3. Select the same 13 clustering features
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


# ==================================================
# 4. Preprocess the features
# ==================================================

X_num = df[num_cols].copy()
X_cat = df[cat_cols].copy()

X_num = X_num.apply(pd.to_numeric, errors="coerce")
X_num = X_num.fillna(X_num.median())

X_cat = X_cat.fillna("Unknown").astype(str)

scaler = StandardScaler()
X_num_scaled = scaler.fit_transform(X_num)

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=True
)

X_cat_encoded = encoder.fit_transform(X_cat)

X = hstack([
    csr_matrix(X_num_scaled),
    X_cat_encoded
]).tocsr()

print("Encoded feature matrix:", X.shape)


# ==================================================
# 5. Generate profiles for K=6 and K=7
# ==================================================

for n_clusters in N_CLUSTERS_VALUES:

    print(f"\n========== GENERATING PROFILES: K = {n_clusters} ==========")

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=RANDOM_STATE,
        n_init=10
    )

    df_result = df.copy()
    df_result["Cluster"] = kmeans.fit_predict(X)

    # ----------------------------------------------
    # 5.1 Cluster sizes
    # ----------------------------------------------

    cluster_sizes = (
        df_result["Cluster"]
        .value_counts()
        .sort_index()
        .rename("NumberOfRows")
        .to_frame()
    )

    cluster_sizes["Percentage"] = (
        cluster_sizes["NumberOfRows"] / len(df_result) * 100
    ).round(2)

    cluster_sizes.index.name = "Cluster"

    cluster_sizes.to_csv(
        OUTPUT_DIR / f"kmeans_k{n_clusters}_cluster_sizes.csv"
    )

    # ----------------------------------------------
    # 5.2 Numerical profiles
    # ----------------------------------------------

    numerical_profiles = (
        df_result.groupby("Cluster")[num_cols]
        .agg(["mean", "median"])
        .round(2)
    )

    numerical_profiles.to_csv(
        OUTPUT_DIR / f"kmeans_k{n_clusters}_numerical_profiles.csv"
    )

    # ----------------------------------------------
    # 5.3 Categorical profiles
    # ----------------------------------------------

    categorical_results = []

    for cluster_id in sorted(df_result["Cluster"].unique()):

        cluster_data = df_result[
            df_result["Cluster"] == cluster_id
        ]

        for column in cat_cols:

            percentages = (
                cluster_data[column]
                .fillna("Unknown")
                .astype(str)
                .value_counts(normalize=True) * 100
            )

            categorical_results.append({
                "Cluster": cluster_id,
                "Feature": column,
                "TopCategory": percentages.index[0],
                "Percentage": round(percentages.iloc[0], 2)
            })

    categorical_profiles = pd.DataFrame(categorical_results)

    categorical_profiles.to_csv(
        OUTPUT_DIR / f"kmeans_k{n_clusters}_categorical_profiles.csv",
        index=False
    )

    # ----------------------------------------------
    # 5.4 Print verification
    # ----------------------------------------------

    print("\nCluster sizes:")
    print(cluster_sizes)

    print("\nTotal rows:", cluster_sizes["NumberOfRows"].sum())

    print(f"\nK={n_clusters} profiles generated successfully.")


print("\nAll K-Means profile files generated successfully.")
print("Output directory:", OUTPUT_DIR)
