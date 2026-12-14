
from pathlib import Path

import pandas as pd

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans

from scipy.sparse import hstack


# 1. Configuration
RANDOM_STATE = 42
N_CLUSTERS = 6

ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = ROOT / "data" / "cleaned" / "clustering_data.csv"
OUTPUT_DIR = ROOT / "report" / "clustering_results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# 2. Load dataset
df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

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


# 3. Preprocess the same 13 features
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
    X_num_scaled,
    X_cat_encoded
]).tocsr()

print("Encoded feature matrix:", X.shape)


# 4. Fit K-Means with K=6
kmeans = KMeans(
    n_clusters=N_CLUSTERS,
    random_state=RANDOM_STATE,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(X)


# 5. Cluster sizes
cluster_sizes = (
    df["Cluster"]
    .value_counts()
    .sort_index()
    .rename("NumberOfRows")
    .to_frame()
)

cluster_sizes["Percentage"] = (
    cluster_sizes["NumberOfRows"] / len(df) * 100
).round(2)

cluster_sizes.to_csv(
    OUTPUT_DIR / "kmeans_k6_cluster_sizes.csv"
)


# 6. Numerical profiles
numerical_profiles = (
    df.groupby("Cluster")[num_cols]
    .agg(["mean", "median"])
    .round(2)
)

numerical_profiles.to_csv(
    OUTPUT_DIR / "kmeans_k6_numerical_profiles.csv"
)


# 7. Categorical profiles
categorical_results = []

for cluster_id in sorted(df["Cluster"].unique()):
    cluster_data = df[df["Cluster"] == cluster_id]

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
    OUTPUT_DIR / "kmeans_k6_categorical_profiles.csv",
    index=False
)


# 8. Print results
print("\n========== CLUSTER SIZES ==========")
print(cluster_sizes)

print("\n========== NUMERICAL PROFILES ==========")
print(numerical_profiles)

print("\n========== CATEGORICAL PROFILES ==========")
print(categorical_profiles)

print("\nAll cluster profile files saved successfully.")
print("Output directory:", OUTPUT_DIR)
