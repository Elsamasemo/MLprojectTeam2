# CSE382 — Clustering Report

**Status:** Updated experimental report
**Date:** 14 December 2026
**Scope:** Clustering task only

> This report documents the clustering contribution. It does not change or redefine teammates' data-cleaning, regression, classification, or other work.

## 1. Objective

Apply unsupervised clustering to the cleaned hotel-booking dataset, compare multiple algorithms and configurations, evaluate the resulting groups using internal clustering metrics, and select a defensible clustering approach.

Three algorithms were investigated:

- K-Means
- Agglomerative Hierarchical Clustering
- DBSCAN

Feature expansion experiments were also conducted to investigate whether additional booking attributes improved K-Means results.

**Preferred baseline solution:** K-Means with K=7 using the original 11 selected input features. This is the most defensible baseline among the tested configurations when considering both clustering metrics and cluster-size distribution. It is not a claim that the dataset objectively contains exactly seven natural groups.

## 2. Input Data

The experiments documented in this report use:

- Input file: `data/cleaned/base_train.csv`
- Physical rows: **64,557**
- Original columns: **32**
- Frequency weights: **not used**
- Sample-weight column: **not available in this dataset**

All experiments in this report use the unweighted dataset. Earlier results obtained from `data/best_train_weighted.csv` are not included as current experimental results.

The clustering experiments use the available cleaned data as supplied. Cleaning-stage decisions and discrepancies are outside the scope of this report.

## 3. Feature Selection and Preprocessing

### 3.1 Baseline Feature Selection

The baseline representation uses 11 selected features.

**Numerical features:**

- `LeadTime`
- `TotalNights`
- `Adults`
- `Children`
- `ADR`
- `TotalOfSpecialRequests`

**Categorical features:**

- `MarketSegment`
- `DepositType`
- `CustomerType`
- `Meal`
- `ReservedRoomType`

### 3.2 Feature Exclusions

The following considerations guided the baseline representation:

- `AssignedRoomType` was excluded from the baseline because it can represent a later operational room-assignment decision rather than the originally requested room type.
- `Agent` and `Country` were excluded because of their high cardinality and potential to dominate distances.
- `ArrivalDateYear` and `ArrivalDateWeekNumber` were omitted initially because of time-coverage and redundancy concerns.
- `StaysInWeekendNights` and `StaysInWeekNights` were represented by `TotalNights` to avoid overlapping stay-duration features.
- Other booking indicators were considered in the feature-expansion experiments rather than included in the baseline.

### 3.3 Preprocessing

The same baseline preprocessing approach was used across the principal experiments:

1. Numerical missing values were filled using the median.
2. Categorical missing values were filled with `"Unknown"`.
3. Numerical features were standardized using `StandardScaler`.
4. Categorical features were transformed using `OneHotEncoder(handle_unknown="ignore")`.
5. Numerical and categorical matrices were combined into a sparse feature matrix.

The resulting baseline representation contains **32 encoded dimensions**.

The expanded representations contain different numbers of encoded dimensions, as documented in Section 8.

## 4. Evaluation Methodology

### K-Means

- Fitted on all 64,557 physical rows.
- `random_state=42`.
- `n_init=10`.
- K values from 2 to 8 were evaluated.
- Internal metrics were calculated on a fixed random sample of 5,000 observations selected without replacement.

### Agglomerative Clustering

- Fitted and evaluated on a random sample of 5,000 observations selected without replacement.
- Linkage methods: Ward, Complete, and Average.
- Cluster counts from K=5 to K=9 were tested.
- The default two-cluster Ward configuration was also evaluated.

### DBSCAN

- Fitted on a random sample of 5,000 observations selected without replacement.
- Euclidean distance was used.
- The initial and refined parameter searches investigated different combinations of `eps` and `min_samples`.
- Silhouette evaluation used up to 2,000 non-noise observations.
- Davies–Bouldin evaluation used all non-noise observations.

### Evaluation Metrics

Two internal metrics were used:

- **Silhouette Score:** higher values indicate better separation and cohesion.
- **Davies–Bouldin Index:** lower values indicate better separation relative to within-cluster dispersion.

These metrics do not establish business usefulness or prove that clusters are natural customer categories. Cluster-size distribution and interpretability must also be considered.

## 5. K-Means Experiments

### 5.1 K Selection

K-Means was fitted on the full dataset for each tested K. Evaluation used the same 5,000-row sample.

| K | Silhouette | Davies–Bouldin |
|---:|---:|---:|
| 2 | 0.1621 | 2.1887 |
| 3 | 0.1643 | 1.8577 |
| 4 | 0.1655 | 1.7455 |
| 5 | 0.1632 | 1.7815 |
| 6 | 0.1706 | 1.7102 |
| **7** | **0.1780** | **1.5807** |
| 8 | 0.1614 | 1.6682 |

**Interpretation:**

K=7 achieved the highest Silhouette Score and the lowest Davies–Bouldin Index among the tested values. It is therefore retained as the preferred baseline K-Means configuration.

The scores indicate modest separation rather than perfectly distinct clusters. K=7 is the best-supported tested choice, not a globally optimal cluster count.

### 5.2 K=7 Cluster Sizes

The full-data K-Means model produced the following physical row counts:

| Cluster | Number of rows | Percentage |
|---|---:|---:|
| C0 | 10,538 | 16.32% |
| C1 | 6,278 | 9.72% |
| C2 | 8,979 | 13.91% |
| C3 | 4,052 | 6.28% |
| C4 | 13,431 | 20.80% |
| C5 | 3,217 | 4.98% |
| C6 | 18,062 | 27.98% |
| **Total** | **64,557** | **100%** |

All seven clusters are non-empty. Their sizes are not equal, but the baseline solution does not collapse into one overwhelmingly dominant cluster.

### 5.3 Numerical Cluster Profiles

After fitting the selected K-Means model on the full dataset, numerical feature means and medians were calculated for each cluster.

The following table presents the mean values.

| Cluster | LeadTime | TotalNights | Adults | Children | ADR | Special Requests |
|---|---:|---:|---:|---:|---:|---:|
| C0 | 55.59 | 2.20 | 0.99 | 0.00 | 92.51 | 0.25 |
| C1 | 81.15 | 3.18 | 2.54 | 0.00 | 160.26 | 0.76 |
| C2 | 313.05 | 2.58 | 1.94 | 0.00 | 85.00 | 0.12 |
| C3 | 85.21 | 3.18 | 1.89 | 1.45 | 156.90 | 0.95 |
| C4 | 77.77 | 2.95 | 1.96 | 0.00 | 106.84 | 1.49 |
| C5 | 106.30 | 8.06 | 1.88 | 0.04 | 103.06 | 0.57 |
| C6 | 71.60 | 2.72 | 2.01 | 0.00 | 93.31 | 0.08 |

The median values provide additional context:

| Cluster | LeadTime | TotalNights | Adults | Children | ADR | Special Requests |
|---|---:|---:|---:|---:|---:|---:|
| C0 | 27 | 2 | 1 | 0 | 90.00 | 0 |
| C1 | 65 | 3 | 3 | 0 | 154.95 | 1 |
| C2 | 301 | 2 | 2 | 0 | 81.28 | 0 |
| C3 | 62 | 3 | 2 | 1 | 150.50 | 1 |
| C4 | 55 | 3 | 2 | 0 | 105.00 | 1 |
| C5 | 97 | 7 | 2 | 0 | 99.00 | 0 |
| C6 | 61 | 3 | 2 | 0 | 91.80 | 0 |

### 5.4 Categorical Cluster Profiles

The most frequent category for each categorical feature was examined within every cluster.

| Cluster | Market Segment | Deposit Type | Customer Type | Meal | Reserved Room |
|---|---|---|---|---|---|
| C0 | Online TA (27.90%) | No Deposit (85.05%) | Transient (68.01%) | BB (85.78%) | A (89.44%) |
| C1 | Online TA (85.97%) | No Deposit (99.33%) | Transient (94.30%) | BB (90.76%) | D (76.44%) |
| C2 | Groups (58.55%) | Non Refund (60.88%) | Transient (57.23%) | BB (83.81%) | A (98.71%) |
| C3 | Online TA (79.44%) | No Deposit (99.93%) | Transient (91.49%) | BB (89.88%) | A (43.76%) |
| C4 | Online TA (89.91%) | No Deposit (99.96%) | Transient (87.47%) | BB (66.57%) | A (84.05%) |
| C5 | Online TA (70.22%) | No Deposit (97.61%) | Transient (88.93%) | BB (77.31%) | A (69.75%) |
| C6 | Online TA (33.42%) | No Deposit (82.54%) | Transient (71.80%) | BB (74.79%) | A (90.49%) |

Percentages represent the proportion of observations in the corresponding cluster belonging to the listed category.

### 5.5 Cluster Interpretation

Combining the numerical and categorical profiles provides the following preliminary interpretations:

- **Cluster 0 — Short, low-occupancy stays:** Represents 16.32% of the dataset. It has an average stay of 2.20 nights and approximately one adult per booking. Its average ADR is 92.51. Reserved room type A and BB meals are strongly represented.

- **Cluster 1 — Higher-rate, larger adult bookings:** Represents 9.72% of the dataset. It has the highest average ADR (160.26) and the highest average adult count (2.54). Online TA bookings and reserved room type D are strongly represented.

- **Cluster 2 — Very early bookings:** Represents 13.91% of the dataset. Its average lead time is approximately 313 days, substantially higher than all other clusters. Group bookings account for 58.55%, and non-refundable deposits account for 60.88%.

- **Cluster 3 — Bookings with children:** Represents 6.28% of the dataset. It has the highest average number of children (1.45) and an average stay of 3.18 nights. Its average ADR is 156.90, and Online TA is the dominant market segment.

- **Cluster 4 — Bookings with more special requests:** Represents 20.80% of the dataset. It has the highest average number of special requests (1.49). Online TA accounts for 89.91% of the cluster, while reserved room type A accounts for 84.05%.

- **Cluster 5 — Long-stay bookings:** Represents 4.98% of the dataset and is the smallest cluster. Its average stay is 8.06 nights, considerably higher than the other clusters.

- **Cluster 6 — Lower-request, standard-length bookings:** Represents 27.98% of the dataset and is the largest cluster. It has an average stay of 2.72 nights and the lowest average number of special requests (0.08).

These descriptions are based on observed feature patterns. They are preliminary interpretations rather than externally validated customer personas or definitive business categories.

### 5.6 Baseline K-Means Conclusion

The baseline K=7 solution is retained because:

1. It achieved the strongest Silhouette and Davies–Bouldin results among K=2–8.
2. All seven clusters contain observations.
3. Its cluster-size distribution is more balanced than the first expanded representation.
4. It uses a relatively compact and interpretable set of 11 input features.
5. The numerical and categorical profiles provide distinguishable characteristics for preliminary interpretation.

## 6. Agglomerative Hierarchical Clustering

Agglomerative experiments used a 5,000-observation sample. Ward, Complete, and Average linkage were tested with K=5–9.

### 6.1 Linkage and Cluster-Count Comparison

| Linkage | K | Silhouette | Davies–Bouldin | Smallest cluster | Largest cluster |
|---|---:|---:|---:|---:|---:|
| Ward | 5 | 0.1575 | 1.8014 | 347 | 2,503 |
| Ward | 6 | 0.1270 | 2.0250 | 347 | 1,460 |
| Ward | 7 | 0.1298 | 1.8595 | 107 | 1,353 |
| Ward | 8 | 0.1401 | 1.7225 | 107 | 1,353 |
| Ward | 9 | 0.1437 | 1.7182 | 107 | 1,353 |
| Complete | 5 | 0.1876 | 1.6839 | 9 | 4,422 |
| Complete | 6 | 0.1725 | 1.5740 | 9 | 4,422 |
| Complete | 7 | 0.1178 | 1.7716 | 9 | 3,868 |
| Complete | 8 | 0.0972 | 1.7314 | 9 | 3,868 |
| Complete | 9 | 0.0707 | 1.5958 | 9 | 3,868 |
| Average | 5 | 0.3570 | 1.0877 | 6 | 4,823 |
| Average | 6 | 0.3520 | 0.9785 | 1 | 4,823 |
| Average | 7 | 0.3511 | 0.9518 | 1 | 4,823 |
| Average | 8 | 0.2964 | 0.9713 | 1 | 4,821 |
| Average | 9 | 0.2833 | 0.8961 | 1 | 4,821 |

### 6.2 Baseline Configuration

The default two-cluster Ward configuration produced:

| Metric | Result |
|---|---:|
| Silhouette | 0.3393 |
| Davies–Bouldin | 1.3360 |
| Cluster sizes | 4,653 and 347 |

Although its internal metrics are stronger, this configuration produces a highly imbalanced two-cluster split.

### 6.3 Interpretation and Selection

- Ward produces a more practical distribution for a multi-cluster comparison than Complete or Average linkage.
- Complete linkage creates very small clusters alongside a dominant cluster.
- Average linkage has attractive numerical scores but extreme imbalance, including singleton clusters.
- Ward K=7 is retained as the practical seven-cluster hierarchical comparison, although it does not achieve the strongest numerical scores.

This demonstrates why cluster balance and usefulness must be considered alongside internal metrics.

## 7. DBSCAN

DBSCAN was tested on a 5,000-observation sample.

### 7.1 Parameter Exploration

The baseline configuration was:

- `eps=0.5`
- `min_samples=5`

The initial parameter grid tested:

- `eps`: 0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.2, 2.5
- `min_samples`: 5, 10, 15

A refined grid tested:

- `eps`: 1.30 through 1.70 in increments of 0.05
- `min_samples`: 10, 15, 20

### 7.2 Baseline and Representative Configuration

| Configuration | eps | min_samples | Clusters | Noise observations | Noise % | Silhouette | Davies–Bouldin |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0.5 | 5 | 159 | 2,517 | 50.34% | 0.3489 | 0.9630 |
| Representative | 1.5 | 15 | 7 | 623 | 12.46% | 0.1194 | 1.3318 |

The metrics are calculated on non-noise observations. The Silhouette Score uses a random subset of up to 2,000 non-noise observations, while Davies–Bouldin uses all non-noise observations.

### 7.3 Representative Cluster Sizes

For `eps=1.5` and `min_samples=15`:

| Cluster | Number of observations |
|---|---:|
| C0 | 3,215 |
| C1 | 762 |
| C2 | 193 |
| C3 | 105 |
| C4 | 69 |
| C5 | 17 |
| C6 | 16 |
| Noise | 623 |
| **Total** | **5,000** |

### 7.4 Interpretation

- Smaller `eps` values tend to produce more fragmented clusters and more noise.
- Increasing `eps` merges observations into larger clusters.
- The baseline creates many clusters and classifies approximately half the sample as noise.
- The representative configuration reduces the noise percentage and produces seven non-noise clusters, but one cluster contains most of the observations.

The representative configuration is useful for documenting the fragmentation-versus-dominant-cluster trade-off. It is not a well-balanced density-based solution.

## 8. Feature Expansion Experiments

Two additional K-Means feature-expansion experiments were conducted to investigate whether additional booking attributes improve clustering.

The baseline representation in both experiments was the original 11-feature representation with 32 encoded dimensions.

### 8.1 Experiment V1: First Expanded Representation

The first experiment used the following additional features.

**Additional numerical features:**

- `IsRepeatedGuest`
- `PreviousCancellations`
- `HasCompany`
- `TotalGuests`
- `HasWaitingList`
- `HasParking`
- `HasPrevBookingsNotCanceled`

**Additional categorical features:**

- `DistributionChannel`
- `AssignedRoomType`

The resulting representation had 52 encoded dimensions and 20 raw input features.

At K=7, the results were:

| Metric | Baseline | Expanded V1 |
|---|---:|---:|
| Silhouette | 0.1780 | **0.2374** |
| Davies–Bouldin | 1.5807 | **1.3264** |

The expanded representation improved both internal metrics at K=7.

However, its cluster distribution was highly imbalanced:

| Cluster | Number of rows |
|---|---:|
| C0 | 36,625 |
| C1 | 1,227 |
| C2 | 10,555 |
| C3 | 2,777 |
| C4 | 8,004 |
| C5 | 3,939 |
| C6 | 1,430 |

One cluster contains approximately 56.7% of all observations. Therefore, the improvement in internal metrics does not automatically make this representation more useful.

In addition, `AssignedRoomType` requires particular care because it may reflect a later operational decision. The expanded representation should not be treated as a leakage-safe prospective booking-time representation without further temporal validation.

### 8.2 Experiment V2: Revised Expanded Representation

The second experiment used a different set of additional features.

**Additional numerical feature:**

- `PreviousCancellations`

**Additional categorical features:**

- `DistributionChannel`
- `IsRepeatedGuest`
- `HasCompany`

The revised expanded representation contained 15 raw input features and 41 encoded dimensions.

The K-Means results were:

| K | Baseline Silhouette | Revised Silhouette | Baseline DB | Revised DB |
|---:|---:|---:|---:|---:|
| 2 | 0.1621 | 0.1369 | 2.1887 | 2.3332 |
| 3 | 0.1643 | 0.1677 | 1.8577 | 1.9045 |
| 4 | 0.1655 | 0.1689 | 1.7455 | 1.7263 |
| 5 | 0.1632 | 0.1711 | 1.7815 | 1.7383 |
| 6 | 0.1706 | 0.1618 | 1.7102 | 1.7110 |
| 7 | 0.1780 | 0.1685 | 1.5807 | 1.6636 |
| 8 | 0.1614 | 0.1747 | 1.6682 | 1.5704 |

At K=7, the baseline performs better on both metrics. At K=8, the revised representation improves both metrics relative to the baseline.

However, the revised representation does not provide a consistent improvement across the tested K values.

### 8.3 Feature Expansion Conclusion

The two expansion experiments demonstrate that adding features does not automatically improve clustering usefulness.

- V1 improves the internal metrics at K=7 but produces a highly imbalanced cluster distribution.
- V2 produces mixed results and does not improve both metrics at K=7.
- Additional encoded dimensions can change Euclidean distances and cluster structure.
- Feature timing and meaning must also be considered, particularly for attributes that may be recorded after the initial booking.

**Representation decision:** Retain the original 11-feature baseline as the preferred practical representation for the main K-Means solution. The expanded representations are documented as experimental alternatives rather than automatically replacing the baseline.

## 9. PCA Visualization

PCA was used to visualize the K-Means clustering in two dimensions.

- Input: baseline 32-dimensional encoded representation.
- Sample size: 10,000 observations.
- Sampling: without replacement.
- Random state: 42.
- Number of components: 2.

Explained variance:

| Component | Explained variance |
|---|---:|
| PC1 | 23.42% |
| PC2 | 15.52% |
| **Combined** | **38.94%** |

The first two components retain 38.94% of the variance.

The two-dimensional projection is useful for visual inspection, but it loses information from the original feature space. It cannot independently establish that the seven clusters are completely separated.

Figure: `report/clustering_pca.png`

## 10. Hierarchical Dendrogram

A Ward-linkage dendrogram was generated using:

- A 200-observation sample.
- Euclidean distance.
- Ward linkage.

A cut distance of approximately **10.7022** produced exactly seven clusters in the sampled hierarchy.

The dendrogram is an illustrative visualization of a small sample. It is not a hierarchical model fitted to all 64,557 observations and should not be treated as proof that the full dataset contains exactly seven hierarchical clusters.

Figure: `report/clustering_dendrogram.png`

## 11. Overall Model Selection

### Preferred Practical Baseline: K-Means, K=7

The original 11-feature K-Means representation with K=7 is retained as the preferred practical baseline because:

1. It achieved the strongest Silhouette Score and lowest Davies–Bouldin Index among the tested baseline K values.
2. All seven clusters are non-empty.
3. Its cluster-size distribution is more balanced than the first expanded representation.
4. It uses a relatively compact feature set.
5. Agglomerative experiments showed that alternative linkage methods can produce highly imbalanced clusters.
6. DBSCAN produced either substantial fragmentation and noise or a dominant cluster, depending on the parameters.
7. The numerical and categorical profiles provide interpretable differences between the seven clusters.

The first expanded representation achieved better internal metrics at K=7, but its severe cluster imbalance and the temporal concerns around some additional features make it less attractive as the main practical solution.

**Qualification:** The baseline K=7 solution is the most defensible practical choice among the experiments documented here. Its Silhouette Score indicates modest separation, and further validation would be needed before treating the clusters as established business segments.

## 12. Limitations and Reporting Cautions

1. **Sample-based metrics:** K-Means internal metrics are evaluated on a 5,000-observation sample rather than the entire dataset.
2. **Different fitting procedures:** K-Means is fitted on the full dataset, whereas Agglomerative and DBSCAN are fitted on a 5,000-observation sample.
3. **DBSCAN noise exclusion:** DBSCAN metrics exclude observations labelled as noise.
4. **DBSCAN Silhouette sample:** Its Silhouette Score is calculated on up to 2,000 non-noise observations, while Davies–Bouldin uses all non-noise observations.
5. **Cluster imbalance:** Some Agglomerative and DBSCAN configurations produce very small clusters or one dominant cluster.
6. **PCA information loss:** The first two PCA components retain 38.94% of the variance.
7. **Dendrogram sample size:** The Ward dendrogram represents only 200 observations.
8. **Feature expansion:** Better internal metrics do not necessarily imply better cluster balance or business usefulness.
9. **Interpretation:** Cluster labels and descriptions should be treated as summaries of observed patterns, not causal explanations or externally validated customer segments.
10. **Temporal validity:** Features should be checked against the intended prediction or segmentation time. Attributes recorded after booking creation may not be suitable for prospective booking-time segmentation.

## 13. Clustering Leakage Audit

This section covers the clustering contribution only. The team's regression and classification leakage audits must be documented separately.

### Analysis Target and Outcome Separation

- Clustering is treated as an unsupervised analysis of booking attributes.
- No supervised target labels were used to optimize the clustering configurations.
- The selected baseline representation uses booking and stay characteristics rather than a supervised prediction target.

### Feature Timing and Meaning

- `LeadTime`, `TotalNights`, `Adults`, and `Children` describe booking timing and party or stay characteristics.
- `MarketSegment`, `DepositType`, `CustomerType`, `Meal`, and `ReservedRoomType` describe booking or requested-product characteristics.
- `AssignedRoomType` was excluded from the baseline because it may represent a later operational decision. It was used only in the first expanded experiment and requires temporal validation.
- `ADR` and `TotalOfSpecialRequests` are retained as recorded booking attributes. A strictly prospective segmentation should verify that these values are available at the intended analysis time.
- High-cardinality features such as `Agent` and `Country` were excluded from the baseline to avoid category dominance and reduce interpretability problems.
- `TotalNights` represents the combined stay duration rather than including both weekend and weekday night counts as separate overlapping features.

### Separation of Tuning and Evaluation

- K-Means K selection and Agglomerative/DBSCAN parameter searches use unsupervised internal metrics and cluster-structure diagnostics.
- No supervised target labels were used to select the configurations.
- Metric limitations and sampling differences are documented in this report.

**Scope limitation:** This is the clustering contribution to the team's leakage audit. It does not replace the regression and classification leakage analyses or the integrated team-level audit.

## 14. Final Evidence Checklist

- [x] Use the current `data/cleaned/base_train.csv` dataset.
- [x] Document the 11-feature baseline representation and preprocessing.
- [x] Run K-Means experiments for K=2–8.
- [x] Run Agglomerative experiments using Ward, Complete, and Average linkage.
- [x] Run DBSCAN baseline, initial parameter search, and refined parameter search.
- [x] Calculate Silhouette and Davies–Bouldin metrics.
- [x] Generate the PCA visualization.
- [x] Generate the Ward dendrogram.
- [x] Run two feature-expansion experiments.
- [x] Document cluster imbalance and metric limitations.
- [x] Generate current-data numerical and categorical profiles for the seven baseline K-Means clusters.
- [ ] Review the official milestone instructions against the final deliverables.
- [ ] Verify all report figure and output paths before submission.

### Cluster Profile Evidence Files

The following files were generated from the current unweighted dataset:

- `report/clustering_results/kmeans_k7_cluster_sizes.csv`
- `report/clustering_results/kmeans_k7_numerical_profiles.csv`
- `report/clustering_results/kmeans_k7_categorical_profiles.csv`

---

**Evidence status:** Numerical results in this report are based on the unweighted `base_train.csv` experiments and their recorded terminal outputs. Earlier weighted-dataset results have not been reused as current results.