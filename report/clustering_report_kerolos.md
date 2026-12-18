# Clustering Experiments Report

**Project:** Hotel Booking Demand Analysis  
**Contributor:** Kerolos Ayman  
**Task:** Unsupervised Learning – Clustering

---

## 1. Introduction

The purpose of this work is to apply unsupervised learning techniques to hotel booking data to discover groups of bookings with similar characteristics.

Three clustering algorithms were implemented and evaluated:

1. K-Means
2. Agglomerative Clustering
3. DBSCAN

The experiments compare different configurations using Silhouette Score, Davies–Bouldin Index, cluster sizes, and execution time. The resulting clusters are also examined to understand their characteristics.

The main objective is not simply to maximize evaluation scores, but to identify useful clustering solutions while considering cluster balance, noise, computational cost, and interpretability.

## 2. Dataset Description

The clustering experiments use the **H2 City Hotel dataset**.

The original dataset contains:

- 79,330 booking records.
- 31 original columns.

After preprocessing, the clustering dataset contains:

- 79,330 records.
- 13 clustering features.
- One additional `RowID` column used to identify the original rows.

No records were removed during preparation, and the prepared dataset contains no missing values.

The prepared dataset is saved as:

`data/cleaned/clustering_data.csv`

### 2.1 Feature Selection

The clustering process uses eight numerical features:

- `LeadTime`
- `TotalNights`
- `Adults`
- `Children`
- `TotalOfSpecialRequests`
- `PreviousCancellations`
- `IsRepeatedGuest`
- `HasCompany`

And five categorical features:

- `MarketSegment`
- `DepositType`
- `CustomerType`
- `Meal`
- `ReservedRoomType`

`TotalNights` is derived from the number of weekend nights and week nights.

`HasCompany` is derived from whether a company value is available.

### 2.2 Excluded Features and Data Leakage Prevention

The following columns were excluded from the clustering feature set:

- `IsCanceled`
- `ReservationStatus`
- `ReservationStatusDate`
- `ADR`
- `AssignedRoomType`
- `BookingChanges`

Cancellation and reservation-status information were excluded to avoid grouping bookings based on their final outcomes.

The selected features focus on booking characteristics and customer information rather than the final reservation outcome.

`PreviousCancellations` was retained as historical booking behavior. It is different from the cancellation outcome of the current booking.

## 3. Data Preprocessing

The preprocessing procedure was implemented in:

`Frontend/src/clustering/prepare_clustering_data.py`

The procedure includes:

1. Loading the H2 City Hotel dataset.
2. Selecting the required clustering features.
3. Creating `TotalNights`.
4. Creating `HasCompany`.
5. Preparing the numerical and categorical columns.
6. Checking for missing values.
7. Saving the prepared dataset and metadata.

The final dataset contains 79,330 rows and 13 clustering features.

### 3.1 Feature Encoding and Scaling

Numerical features were standardized using `StandardScaler`.

Categorical features were transformed using `OneHotEncoder`.

The resulting main feature matrix contains **35 encoded dimensions**.

This preprocessing allows the algorithms to work with numerical and categorical booking information together.

The additional `RowID` column is used for row identification and is not included as a clustering feature.

## 4. Experimental Methodology

Three clustering algorithms were investigated using baseline configurations and additional parameter experiments.

The following evaluation criteria were used:

**Silhouette Score**

Measures how well-separated and compact the clusters are. Higher values generally indicate better-defined clusters.

**Davies–Bouldin Index**

Measures the similarity between clusters. Lower values generally indicate better separation.

**Cluster Sizes**

Used to identify highly imbalanced results, very small clusters, and possible outliers.

**Execution Time**

Recorded by the experiment scripts to compare computational cost.

The random seed used in the experiments is 42 where applicable.

### 4.1 Experimental Scope

The experiments use different fitting scopes because of their computational requirements:

- K-Means is fitted on the full prepared dataset of 79,330 observations. Its evaluation metrics are calculated on a fixed sample of 5,000 observations.
- Agglomerative Clustering is fitted and evaluated on a fixed sample of 5,000 observations.
- DBSCAN is fitted and evaluated on a fixed sample of 5,000 observations.
- The feature-selection comparison fits and evaluates K-Means on the same 5,000-row sample for both feature representations.

Therefore, scores from the different algorithms should not be interpreted as a perfectly controlled head-to-head comparison.

The detailed experiment CSV files preserve the configurations, evaluation results, cluster sizes, and recorded execution times.

---

## 5. K-Means Clustering

The K-Means implementation is located in:

`Frontend/src/clustering/kmeans_baseline.py`

K-Means was applied to the complete prepared dataset containing 79,330 records.

The experiment tested cluster counts from K=2 to K=8.

The model used:

- Random state: 42
- Number of initializations: 10
- Numerical scaling: StandardScaler
- Categorical encoding: OneHotEncoder

Evaluation metrics were calculated on a fixed random sample of 5,000 observations.

### 5.1 K-Means Results

| K | Silhouette Score | Davies–Bouldin Index |
|---|---:|---:|
| 2 | 0.4823 | 1.4886 |
| 3 | 0.1424 | 2.0024 |
| 4 | 0.1657 | 1.7266 |
| 5 | 0.1694 | 1.6467 |
| 6 | 0.1874 | 1.4298 |
| 7 | 0.1891 | 1.2779 |
| 8 | 0.1959 | 1.2973 |

### 5.2 Selecting K=6

Although K=2 achieved the highest Silhouette Score, its cluster distribution was highly imbalanced:

- Cluster 1: 4,589 observations.
- Cluster 2: 74,741 observations.

This means that most observations were assigned to one cluster.

K=7 and K=8 produced slightly higher Silhouette Scores than K=6, but their results included a very small cluster containing only 70 observations.

K=6 was selected as a practical compromise between cluster separation and cluster-size distribution.

Its cluster sizes on the full dataset were:

| Cluster | Observations | Percentage |
|---|---:|---:|
| 0 | 12,847 | 16.19% |
| 1 | 24,578 | 30.98% |
| 2 | 2,039 | 2.57% |
| 3 | 2,546 | 3.21% |
| 4 | 5,050 | 6.37% |
| 5 | 32,270 | 40.68% |
| **Total** | **79,330** | **100%** |

K=6 is therefore the selected configuration for cluster profiling and visualization. It is a practical choice rather than the numerical winner under every evaluation metric.

---

## 6. Agglomerative Clustering

The implementation is located in:

`Frontend/src/clustering/agglomerative_experiments.py`

Agglomerative Clustering was evaluated using a sample of 5,000 observations.

The experiments included:

- Ward linkage
- Complete linkage
- Average linkage

The number of clusters was varied from K=5 to K=9 for the linkage experiments.

A Ward K=2 baseline was also evaluated.

### 6.1 Baseline Result

| Configuration | Silhouette Score | Davies–Bouldin Index |
|---|---:|---:|
| Ward, K=2 | 0.5410 | 0.9386 |

The baseline produced two highly imbalanced clusters, containing 4,866 and 134 observations.

### 6.2 Linkage Comparison

| Linkage | K | Silhouette | Davies–Bouldin |
|---|---:|---:|---:|
| Ward | 5 | 0.1796 | 1.4946 |
| Ward | 6 | 0.1983 | 1.4000 |
| Ward | 7 | 0.1533 | 1.4958 |
| Ward | 8 | 0.1610 | 1.3960 |
| Ward | 9 | 0.1414 | 1.5250 |
| Complete | 5 | 0.4738 | 0.6527 |
| Complete | 6 | 0.4884 | 0.7266 |
| Complete | 7 | 0.4492 | 0.7394 |
| Complete | 8 | 0.4211 | 0.7429 |
| Complete | 9 | 0.4039 | 0.8773 |
| Average | 5 | 0.5077 | 0.3913 |
| Average | 6 | 0.5081 | 0.5856 |
| Average | 7 | 0.4779 | 0.6122 |
| Average | 8 | 0.4516 | 0.6826 |
| Average | 9 | 0.4513 | 0.6026 |

### 6.3 Interpretation and Configuration Selection

Average and Complete linkage achieved relatively high Silhouette Scores and low Davies–Bouldin values.

However, these results came with severe cluster imbalance:

- Complete linkage produced clusters as small as 2 observations.
- Average linkage produced singleton clusters containing only 1 observation.

Ward linkage produced more substantial cluster sizes. Its K=6 configuration had a Silhouette Score of 0.1983 and Davies–Bouldin Index of 1.4000.

Ward K=6 was selected as a practical multi-cluster candidate because it avoids the extremely small clusters produced by the other linkage methods in this experiment.

This selection prioritizes cluster usefulness and size distribution rather than selecting a configuration solely from its metric scores.

Training times for all configurations are recorded in:

`report/clustering_results/agglomerative_results.csv`

---

## 7. DBSCAN Clustering

The implementation is located in:

`Frontend/src/clustering/dbscan_experiments.py`

DBSCAN was evaluated on a sample of 5,000 observations.

The experiments investigated different values of:

- `eps`
- `min_samples`

The Euclidean distance metric was used.

The experiments first explored a broad range of epsilon values and then tested a narrower range around the selected region.

### 7.1 Baseline Configuration

The baseline configuration was:

- `eps = 0.5`
- `min_samples = 5`

The baseline produced:

| Metric | Result |
|---|---:|
| Number of clusters | 183 |
| Noise observations | 1,940 |
| Noise percentage | 38.80% |
| Silhouette Score | 0.3742 |
| Davies–Bouldin Index | 0.9420 |

The large number of clusters and high noise percentage indicate that this configuration fragmented the observations considerably.

### 7.2 Parameter Exploration

The initial experiment explored epsilon values from 0.8 to 2.5 and `min_samples` values of 5, 10, and 15.

A refined experiment tested epsilon values from 1.30 to 1.70 in increments of 0.05, with `min_samples` values of 10, 15, and 20.

The highest Silhouette Score in the reported search was:

| Parameter | Value |
|---|---:|
| Epsilon | 0.8 |
| Minimum samples | 15 |
| Number of clusters | 44 |
| Noise percentage | 37.96% |
| Silhouette Score | 0.3756 |
| Davies–Bouldin Index | 0.9970 |

Although this configuration achieved the highest reported Silhouette Score, it still classified a substantial portion of observations as noise.

### 7.3 Selected Representative Configuration

The selected representative configuration was:

- `eps = 1.5`
- `min_samples = 15`

Its results were:

| Metric | Result |
|---|---:|
| Number of clusters | 10 |
| Noise observations | 588 |
| Noise percentage | 11.76% |
| Non-noise observations | 4,412 |
| Silhouette Score | 0.1779 |
| Davies–Bouldin Index | 1.1450 |
| Training time | Approximately 0.0533 seconds |

This configuration was selected as a compromise between cluster formation and the percentage of observations classified as noise.

The highest Silhouette Score configuration was not selected because its noise percentage was substantially higher and it produced 44 clusters.

As epsilon increases, more observations can become connected to existing clusters, generally reducing noise and potentially merging groups.

### 7.4 DBSCAN Evaluation

For DBSCAN evaluation, noise observations were excluded from the clustering metrics.

Silhouette Score was calculated using up to 2,000 non-noise observations, while Davies–Bouldin Index was calculated using the non-noise observations.

The detailed results of the baseline and parameter experiments are saved in:

`report/clustering_results/dbscan_results.csv`

---

## 8. Feature Selection Experiment

An additional experiment compared a full 13-feature representation with a reduced 10-feature representation.

The purpose was to investigate how feature selection affects clustering quality and cluster balance.

The comparison was performed using a shared sample of 5,000 observations and random seed 42.

### 8.1 Compared Feature Sets

**Full representation:**

- 8 numerical features.
- 5 categorical features.
- 13 original features in total.

**Reduced representation:**

- 5 numerical features.
- 5 categorical features.
- 10 original features in total.

The reduced representation removes:

- `PreviousCancellations`
- `IsRepeatedGuest`
- `HasCompany`

The encoders were fitted separately on the shared 5,000-row sample for this experiment.

As a result:

- The full representation produced 32 encoded dimensions.
- The reduced representation produced 29 encoded dimensions.

These dimensions differ from the 35-dimensional main pipeline because the encoders in this separate experiment were fitted on the sample rather than the full prepared dataset.

### 8.2 Results

**Full 13-feature representation**

| K | Silhouette | Davies–Bouldin |
|---|---:|---:|
| 2 | 0.4933 | 1.4679 |
| 3 | 0.1475 | 1.9757 |
| 4 | 0.1623 | 1.5988 |
| 5 | 0.1710 | 1.5980 |
| 6 | 0.1895 | 1.4289 |
| 7 | 0.1924 | 1.4320 |
| 8 | 0.2032 | 1.3784 |

**Reduced 10-feature representation**

| K | Silhouette | Davies–Bouldin |
|---|---:|---:|
| 2 | 0.1711 | 2.2236 |
| 3 | 0.1695 | 1.8169 |
| 4 | 0.1819 | 1.6578 |
| 5 | 0.1932 | 1.6105 |
| 6 | 0.1971 | 1.5168 |
| 7 | 0.1810 | 1.6399 |
| 8 | 0.1738 | 1.5987 |

### 8.3 Interpretation

The results show that the effect of feature selection depends on the number of clusters and the evaluation metric.

For K=6, the reduced representation achieved a slightly higher Silhouette Score than the full representation:

- Full: 0.1895
- Reduced: 0.1971

However, the full representation achieved a lower Davies–Bouldin Index:

- Full: 1.4289
- Reduced: 1.5168

The full representation also achieved its best Silhouette Score at K=8, while the reduced representation achieved its best Silhouette Score at K=6.

Therefore, reducing the number of features did not consistently improve clustering quality.

The full 13-feature representation was retained for the main K-Means pipeline because it preserves the additional booking and customer information and was not consistently outperformed by the reduced representation.

This experiment is separate from the primary full-dataset K-Means experiment. Its scores should be interpreted within the shared-sample experiment rather than directly compared with the primary results.

The detailed comparison is saved in:

`report/clustering_results/feature_selection_comparison.csv`

---

## 9. Cluster Visualization

Two visualizations were generated using:

`Frontend/src/clustering/generate_visualizations.py`

### 9.1 PCA Visualization

Principal Component Analysis (PCA) was used to reduce the encoded feature space to two dimensions for visualization.

The explained variance was:

| Component | Explained Variance |
|---|---:|
| PC1 | 17.68% |
| PC2 | 15.12% |
| **Total** | **32.80%** |

The two-dimensional representation captures 32.80% of the total variance.

The PCA visualization provides a simplified view of the K-Means K=6 clustering result.

Because some information is lost during dimensionality reduction, the displayed separation may not fully represent the structure in the original 35-dimensional feature space.

Generated file:

`report/clustering_pca.png`

### 9.2 Hierarchical Dendrogram

A dendrogram was generated to illustrate the hierarchical relationships between observations.

To keep the visualization computationally manageable, a sample of 200 observations was used.

The dendrogram was cut at a distance of approximately 14.8075, producing six clusters in the displayed sample.

Generated file:

`report/clustering_dendrogram.png`

The dendrogram is an illustrative sample-based visualization, not a representation of a complete hierarchical clustering model fitted to all 79,330 observations.

---

## 10. Cluster Interpretation

The selected K-Means K=6 model was used to generate numerical and categorical cluster profiles.

The profiles are descriptive summaries of the groups rather than definitive customer personas.

### Cluster 0 – Long Lead-Time Group Bookings

- 12,847 observations (16.19%).
- Average lead time: approximately 297 days.
- Median lead time: 290 days.
- Groups account for approximately 54.83% of this cluster's market-segment distribution.
- Non-refundable deposits account for approximately 61.80%.

This cluster is characterized by bookings made far in advance and a strong representation of group bookings.

### Cluster 1 – Online Travel Agency Bookings

- 24,578 observations (30.98%).
- Average lead time: approximately 84 days.
- Average stay: approximately 3.54 nights.
- Online Travel Agencies account for approximately 87.37% of the market-segment distribution.
- No-deposit bookings account for approximately 99.96%.

This is a large group of bookings primarily associated with online travel agencies.

### Cluster 2 – Repeated Guests and Short Lead Times

- 2,039 observations (2.57%).
- Average lead time: approximately 37 days.
- Median lead time: 4 days.
- All observations in this cluster are repeated guests.
- Corporate bookings account for approximately 44.78%.
- The average previous-cancellation feature value is approximately 0.81.

This relatively small cluster contains repeated guests, many with short lead times and a noticeable corporate-booking presence.

### Cluster 3 – Company-Associated Bookings

- 2,546 observations (3.21%).
- Average lead time: approximately 43 days.
- Median lead time: 16 days.
- All observations have `HasCompany = 1`.
- Corporate bookings account for approximately 67.60%.

This cluster is distinguished by company-associated bookings and a strong corporate market-segment presence.

### Cluster 4 – Online Travel Agency Bookings with Longer Stays

- 5,050 observations (6.37%).
- Average stay: approximately 3.36 nights.
- Online Travel Agencies account for approximately 78.73%.
- Breakfast-inclusive bookings account for approximately 89.64%.

This cluster is strongly associated with online travel agencies and relatively longer stays.

### Cluster 5 – Large Mixed Market-Segment Group

- 32,270 observations (40.68%).
- Average lead time: approximately 68 days.
- Average stay: approximately 2.78 nights.
- Online Travel Agencies account for approximately 38.02%.
- No-deposit bookings account for approximately 86.06%.

This is the largest cluster and contains a more mixed market-segment distribution than Cluster 1.

### Overall Interpretation

The six clusters show differences in booking lead time, stay duration, customer characteristics, deposit type, and market segment.

Some clusters are relatively large, while Clusters 2 and 3 are small groups with more distinctive characteristics.

These patterns can help describe different booking behaviors, but further analysis would be required before using them for business decisions.

---

## 11. Results Comparison

The experiments show that each algorithm has different strengths and limitations.

**K-Means**

- Efficiently fitted the full dataset.
- Provides a practical six-cluster solution.
- Produces cluster profiles that are useful for interpretation.
- Requires selecting the number of clusters in advance.

**Agglomerative Clustering**

- Provides different hierarchical grouping behaviors depending on the linkage method.
- Complete and Average linkage achieved strong metric values.
- These methods also produced extremely small clusters, demonstrating that metric scores alone are insufficient.
- Ward K=6 was selected as a more practical multi-cluster candidate.

**DBSCAN**

- Does not require specifying the number of clusters in advance.
- Can identify noise and dense groups.
- Its results are sensitive to epsilon and minimum-sample parameters.
- Different configurations produce trade-offs between fragmentation and noise.

The algorithms were not all fitted on the same number of observations, so their scores should not be treated as a strictly controlled head-to-head ranking.

Overall, K-Means K=6 was selected as the main clustering solution because it was fitted on the full dataset and produced interpretable groups with a practical cluster-size distribution.

---
### Training-Time Comparison

The following table compares the baseline and selected configurations for each algorithm. Training times are reported in seconds and may vary depending on the execution environment.

| Algorithm | Baseline Configuration | Baseline Time (s) | Selected Configuration | Selected Time (s) |
|---|---|---:|---|---:|
| K-Means | K=2 | 0.2986 | K=6 | 1.5405 |
| Agglomerative | Ward, K=2 | 0.5024 | Ward, K=6 | 0.4776 |
| DBSCAN | eps=0.5, min_samples=5 | 0.0600 | eps=1.5, min_samples=15 | 0.0533 |

K-Means was fitted on the full dataset, whereas Agglomerative Clustering and DBSCAN were fitted on a 5,000-observation sample. Therefore, these execution times provide context about the experiments but should not be interpreted as a strictly controlled performance comparison.
## 12. Reproducibility and Output Files

The clustering scripts and generated outputs are organized in the project repository.

### Scripts

- `Frontend/src/clustering/prepare_clustering_data.py`
- `Frontend/src/clustering/kmeans_baseline.py`
- `Frontend/src/clustering/agglomerative_experiments.py`
- `Frontend/src/clustering/dbscan_experiments.py`
- `Frontend/src/clustering/generate_visualizations.py`
- `Frontend/src/clustering/generate_cluster_profiles.py`
- `Frontend/src/clustering/kmeans_feature_expansion.py`

### Prepared Data

- `data/cleaned/clustering_data.csv`
- `data/cleaned/clustering_data_metadata.json`

### Experiment Results

- `report/clustering_results/kmeans_results.csv`
- `report/clustering_results/kmeans_cluster_sizes_by_k.csv`
- `report/clustering_results/agglomerative_results.csv`
- `report/clustering_results/dbscan_results.csv`
- `report/clustering_results/feature_selection_comparison.csv`
- `report/clustering_results/kmeans_k6_cluster_sizes.csv`
- `report/clustering_results/kmeans_k6_numerical_profiles.csv`
- `report/clustering_results/kmeans_k6_categorical_profiles.csv`

### Visualizations

- `report/clustering_pca.png`
- `report/clustering_dendrogram.png`

### Reproduction Commands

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

The experiments use a fixed random seed of 42 where sampling and model initialization require reproducibility.

The output CSV files preserve the detailed experimental results, including execution times recorded by the scripts.

---
## 13. Clustering Leakage Audit

The clustering task is unsupervised. No target variable or final booking outcome is used to create the clusters.

### Excluded Variables

The following variables were excluded:

- `IsCanceled`: represents the cancellation outcome of the current booking.
- `ReservationStatus`: contains the final reservation status.
- `ReservationStatusDate`: may reveal information about events occurring after booking.
- `ADR`: excluded to avoid grouping bookings using the price outcome.
- `AssignedRoomType`: may reflect changes made after the initial booking.
- `BookingChanges`: may contain information accumulated after the booking was created.

### Retained Variables

The selected features describe booking characteristics, including lead time, stay duration, guest composition, market segment, deposit type, and customer type.

`PreviousCancellations` was retained because it represents historical cancellation behavior, not the outcome of the current booking.

`HasCompany` indicates whether company information is available, while `TotalNights` combines weekend and weekday nights.

### Preprocessing and Evaluation

- No supervised target labels were used for clustering or parameter selection.
- Numerical and categorical features were prepared separately.
- Numerical features were standardized, and categorical features were one-hot encoded.
- Fixed random seeds were used where applicable.
- Evaluation used internal clustering metrics: Silhouette Score and Davies-Bouldin Index.
- No final supervised test labels were used to select clustering configurations.

This audit helps ensure that the discovered groups reflect booking characteristics rather than being artificially determined by final booking outcomes.
## 14. Conclusion

This work applied three unsupervised learning algorithms to the H2 City Hotel booking dataset.

The data preparation process retained all 79,330 observations and selected 13 clustering features. Numerical scaling and categorical encoding produced a 35-dimensional representation for the main clustering pipeline.

K-Means, Agglomerative Clustering, and DBSCAN were investigated using baseline configurations and parameter experiments.

The experiments demonstrated that the highest Silhouette Score or lowest Davies–Bouldin Index does not necessarily produce the most useful clustering solution. Cluster balance, noise, computational requirements, and interpretability must also be considered.

K-Means with six clusters was selected as the primary solution because it provided a practical balance between cluster distribution and interpretability while being fitted on the complete dataset.

Finally, PCA visualization, a sample-based dendrogram, and cluster profiles were generated to support the interpretation of the clustering results.