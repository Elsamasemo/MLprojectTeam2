
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "report"
RESULTS_DIR = REPORT_DIR / "clustering_results"

router = APIRouter(
    prefix="/api/clustering",
    tags=["clustering"]
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def read_csv(filename):
    """Read a clustering results CSV file."""

    path = RESULTS_DIR / filename

    if not path.exists():
        return []

    df = pd.read_csv(path)

    return df.round(4).to_dict(orient="records")


def read_numerical_profile(k):
    """
    Read numerical profiles with two header rows:
    Feature name and statistic (mean / median).
    """

    path = RESULTS_DIR / f"kmeans_k{k}_numerical_profiles.csv"

    if not path.exists():
        return []

    df = pd.read_csv(
        path,
        header=[0, 1],
        index_col=0
    )

    records = []

    for cluster, row in df.iterrows():

        if pd.isna(cluster):
            continue

        record = {
            "Cluster": str(cluster)
        }

        for (feature, statistic), value in row.items():

            if pd.isna(value):
                continue

            column_name = f"{feature}_{statistic}"
            record[column_name] = round(float(value), 4)

        records.append(record)

    return records


# ============================================================
# 1. CLUSTERING SUMMARY
# ============================================================

@router.get("/summary")
def summary():

    return {
        "kmeans": read_csv("kmeans_results.csv"),

        "agglomerative": read_csv("agglomerative_results.csv"),

        "dbscan": read_csv("dbscan_results.csv"),

        "feature_selection": read_csv(
            "feature_selection_comparison.csv"
        ),

        "feature_expansion": read_csv(
            "feature_expansion_comparison.csv"
        ),

        "kmeans_cluster_sizes_by_k": read_csv(
            "kmeans_cluster_sizes_by_k.csv"
        )
    }


# ============================================================
# 2. K-MEANS CLUSTER PROFILES
# ============================================================

@router.get("/profiles/{k}")
def kmeans_profiles(k: int):

    if k not in (6, 7):
        raise HTTPException(
            status_code=404,
            detail="Only K-Means K=6 and K=7 profiles are available."
        )

    return {
        "k": k,

        "cluster_sizes": read_csv(
            f"kmeans_k{k}_cluster_sizes.csv"
        ),

        "numerical_profiles": read_numerical_profile(k),

        "categorical_profiles": read_csv(
            f"kmeans_k{k}_categorical_profiles.csv"
        )
    }


# ============================================================
# 3. CLUSTERING VISUALIZATIONS
# ============================================================

@router.get("/visualizations/{name}")
def visualization(name: str):

    images = {
        "pca": REPORT_DIR / "clustering_pca.png",
        "dendrogram": REPORT_DIR / "clustering_dendrogram.png"
    }

    if name not in images:
        raise HTTPException(
            status_code=404,
            detail="Visualization not found."
        )

    path = images[name]

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Visualization file does not exist."
        )

    return FileResponse(
        path,
        media_type="image/png"
    )


# ============================================================
# 4. CLUSTERING REPORT
# ============================================================

@router.get("/report")
def clustering_report():

    path = REPORT_DIR / "clustering_report_kerolos.md"

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Clustering report not found."
        )

    return {
        "content": path.read_text(encoding="utf-8")
    }
