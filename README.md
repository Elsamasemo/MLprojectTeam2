# CSE382 Machine Learning Project: City Hotel (H2)

Repository: https://github.com/Elsamasemo/MLprojectTeam2

Submitted commit SHA: `4aed59133fb0d5256f533130f34f3a15c57c9cd9`

## Project Status

The project includes classification and clustering contributions.

- Classification: booking cancellation prediction (`IsCanceled`).
- Clustering: unsupervised customer/booking segmentation using the H2 City Hotel dataset.

## Classification (IsCanceled) - Toqa Yehia & Sama

**Prediction point:** when the booking is first entered in the hotel system.

Leaky columns removed: `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`, `Country`, `ADR`, `RequiredCarParkingSpaces`, `TotalOfSpecialRequests`.

**Selected model:** XGBoost (tuned_3), CV F1 0.604, test F1 0.595, test ROC-AUC 0.789.

### Classification setup and execution

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run from the `Frontend` folder:

```powershell
python -m src.classification audit
python -m src.classification eda
python -m src.classification train --model logistic_regression
python -m src.classification train --model random_forest
python -m src.classification train --model xgboost
python -m src.classification pca_lda
python -m src.classification final
python -m src.classification predict
python -m unittest discover -s ..\tests
```

GUI (two terminals, from the repository root):

```powershell
cd Frontend\server
python -m uvicorn main:app --port 8001 --reload
```

```powershell
cd Frontend\client
npm install
npm run dev
```

Code: `Frontend/src/classification/`
Results: `outputs/classification/`
Saved model: `artifacts/classification/` (regenerate using `final`).

---

## Clustering - K-Means, Agglomerative Clustering, and DBSCAN

### 1. Dataset and preprocessing

The clustering experiments use the H2 City Hotel dataset.

- Original dataset: 79,330 rows.
- Prepared dataset: 79,330 rows.
- No rows were removed during preparation.
- 13 original clustering features: 8 numerical and 5 categorical.
- Missing values in the prepared feature dataset: 0.
- Numerical features are standardized.
- Categorical features are one-hot encoded.
- The resulting main encoded feature matrix contains 35 dimensions.

The prepared dataset and its metadata are saved in:

- `data/cleaned/clustering_data.csv`
- `data/cleaned/clustering_data_metadata.json`

The clustering pipeline excludes outcome or post-booking information such as `IsCanceled`, `ReservationStatus`, `ReservationStatusDate`, `ADR`, `AssignedRoomType`, and `BookingChanges`.

### 2. Algorithms and selected configurations

Three clustering algorithms were investigated:

| Algorithm | Selected configuration | Selection rationale |
|---|---|---|
| K-Means | K = 6 | Practical balance between clustering quality and cluster-size distribution |
| Agglomerative | Ward linkage, K = 6 | Practical multi-cluster candidate; alternatives were also evaluated |
| DBSCAN | eps = 1.5, min_samples = 15 | Selected as a compromise between cluster formation and noise percentage |

The experiments include baseline configurations and parameter-search experiments.

### 3. Evaluation

The experiments use:

- Silhouette Score.
- Davies-Bouldin Index.
- Cluster-size distributions.
- Training time.

The K-Means model is fitted on the full prepared dataset, while its evaluation metrics are calculated on a fixed 5,000-row sample.

Agglomerative clustering and DBSCAN are fitted and evaluated on a fixed 5,000-row sample because of their computational requirements.

Therefore, results from different algorithms should be interpreted with their different fitting scopes in mind.

DBSCAN evaluation excludes noise points from its clustering metrics. Its silhouette calculation uses at most 2,000 non-noise observations.

### 4. Feature selection experiment

A separate experiment compares:

- Full representation: all 13 original features.
- Reduced representation: 10 original features.

The reduced representation removes `PreviousCancellations`, `IsRepeatedGuest`, and `HasCompany`.

Both representations use the same 5,000-row sample and random seed. The experiment compares Silhouette Score, Davies-Bouldin Index, training time, and cluster sizes.

The full feature representation was retained for the main K-Means model because the reduced representation did not consistently outperform it across the evaluation criteria.

### 5. Cluster interpretation and visualizations

The selected K-Means model uses six clusters.

Cluster profiles are generated using numerical statistics and categorical distributions. Cluster sizes and percentages are also reported.

Visualizations include:

- PCA projection of the K-Means clustering results.
- Hierarchical clustering dendrogram based on a 200-observation sample.

The first two PCA components explain approximately 32.8% of the variance.

The dendrogram is an illustrative sample-based visualization, not a full-dataset hierarchical model.

### 6. Clustering code and generated outputs

Code:

`Frontend/src/clustering/`

Prepared data:

`data/cleaned/`

Report:

`report/clustering_report_kerolos.md`

Experiment results:

`report/clustering_results/`

Visualizations:

- `report/clustering_pca.png`
- `report/clustering_dendrogram.png`

### 7. Reproducing clustering experiments

Run the following commands from the repository root after installing the project dependencies:

```powershell
python Frontend/src/clustering/prepare_clustering_data.py

python Frontend/src/clustering/kmeans_baseline.py

python Frontend/src/clustering/agglomerative_experiments.py

python Frontend/src/clustering/dbscan_experiments.py

python Frontend/src/clustering/kmeans_feature_expansion.py

python Frontend/src/clustering/generate_cluster_profiles.py

python Frontend/src/clustering/generate_visualizations.py
```

The experiments use fixed random seeds where applicable to support reproducibility.

---

## Project structure

- `Frontend/src/classification/` - classification implementation.
- `Frontend/src/clustering/` - clustering implementation.
- `data/cleaned/` - prepared datasets and metadata.
- `report/` - project reports and visualizations.
- `report/clustering_results/` - clustering evaluation results.
- `tests/` - project tests.
