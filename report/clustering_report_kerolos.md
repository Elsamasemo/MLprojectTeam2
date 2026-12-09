# CSE382 — Clustering Report Notes

**Status:** Working evidence notes, not a final submitted report
**Last updated:** 8 December 2026
**Scope:** Clustering task only

> These notes cover clustering only. They do not change or redefine teammates' cleaning, regression, classification, or other work.

## 1. Objective

Apply unsupervised clustering to the approved cleaned hotel-booking data, compare multiple algorithms and configurations using unsupervised evaluation, interpret the resulting groups, and select a defensible approach.

**Current preferred solution:** frequency-weighted K-Means with K=7. This is the best-supported choice among the configurations tested, not a claim of a globally optimal cluster count.

## 2. Input data and frequency weights

- Official input: `data/best_train_weighted.csv`
- Physical rows: **52,419**; columns: **30**.
- Sum of `SampleWeight`: **78,939 represented bookings**.
- Missing values in the inspected input: **0**.
- `SampleWeight` represents the frequency of original bookings represented by each compressed row. It is used as a frequency weight for scaling and K-Means fitting, not as a feature.
- The clustering work adopts the supplied latest cleaned file. Cleaning-stage decisions and discrepancies are outside this task's scope and are not reworked here.

## 3. Feature selection and leakage considerations

### Approved baseline features

Numerical:
- `LeadTime`
- `TotalNights`
- `Adults`
- `Children`
- `ADR`
- `TotalOfSpecialRequests`

Categorical:
- `MarketSegment`
- `DepositType`
- `CustomerType`
- `Meal`
- `ReservedRoomType`

After one-hot encoding, the representation has **31 dimensions**.

### Exclusions and rationale

- `IsCanceled`: excluded because it is an outcome and could introduce target leakage into discovery of booking groups.
- `AssignedRoomType`: excluded because it is a later operational outcome.
- `Agent` and `Country`: excluded from the baseline because of high cardinality and risk of identifier/category dominance.
- `ArrivalDateYear` and `ArrivalDateWeekNumber`: omitted initially because of time-coverage and redundancy concerns.
- `RequiredCarParkingSpaces`: omitted because it is highly sparse.
- `StaysInWeekendNights` and `StaysInWeekNights`: represented by combined `TotalNights`.
- `SampleWeight`: frequency weight, never an ordinary feature.

## 4. Preprocessing and evaluation methodology

- Numerical features are standardized with `StandardScaler`.
- For weighted K-Means, `StandardScaler.fit_transform` receives `SampleWeight`.
- Categorical features are transformed with `OneHotEncoder(handle_unknown="ignore")`.
- The numerical and encoded categorical matrices are combined into a 31-dimensional representation.
- K-Means is fitted on all 52,419 physical rows with `sample_weight=SampleWeight`.
- K-Means configuration uses `random_state=42`, `n_init=10`.

**Metric caveat:** Scikit-learn's `silhouette_score` and `davies_bouldin_score` do not natively accept frequency weights. K-Means metrics are therefore approximated on a 10,000-observation frequency-proportional evaluation sample drawn with replacement (seed 42). They are not exact weighted full-population metrics. Sampling with replacement can create duplicate observations and affect the scores.

Agglomerative and DBSCAN experiments use a 5,000-observation frequency-proportional sample drawn with replacement (seed 42). Their metrics are sample-based, not full-data weighted metrics.

## 5. K-Means experiments

### 5.1 K selection

Full-data weighted K-Means fits were compared using the same 10,000-observation frequency-proportional evaluation sample for each K.

| K | Silhouette | Davies–Bouldin | Smallest weighted cluster | Largest weighted cluster | Weighted inertia |
|---:|---:|---:|---:|---:|---:|
| 6 | 0.1693 | 1.7083 | 4,745 | 22,981 | 353,851.8996 |
| **7** | **0.1769** | **1.5829** | **3,900** | **22,369** | 330,252.9647 |
| 8 | 0.1619 | 1.6810 | 3,779 | 17,282 | 315,766.2723 |
| 9 | 0.1590 | 1.6703 | 3,750 | 14,618 | 304,559.3416 |
| 10 | 0.1686 | 1.6150 | 1,857 | 18,723 | 292,613.1291 |

Earlier baseline results for K=2..8:

| K | Silhouette | Davies–Bouldin |
|---:|---:|---:|
| 2 | 0.1627 | 2.1943 |
| 3 | 0.1627 | 1.8430 |
| 4 | 0.1617 | 1.7450 |
| 5 | 0.1649 | 1.7691 |
| 6 | 0.1693 | 1.7083 |
| 7 | 0.1769 | 1.5829 |
| 8 | 0.1619 | 1.6810 |

**Interpretation:** K=7 has the highest Silhouette and lowest Davies–Bouldin among the tested values. K=10 has lower inertia, which is expected as K increases and is not by itself evidence of better clustering. Retain K=7 as the best tested compromise, supported by metrics and interpretability.

### 5.2 K=7 weighted cluster sizes

These weighted booking counts sum to 78,939:

| Cluster | Weighted size |
|---|---:|
| C0 | 11,144 |
| C1 | 16,012 |
| C2 | 3,900 |
| C3 | 13,512 |
| C4 | 22,369 |
| C5 | 4,604 |
| C6 | 7,398 |
| **Total** | **78,939** |

### 5.3 K=7 numerical weighted profiles

Weighted means:

| Feature | C0 | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LeadTime | 319.26 | 78.82 | 108.44 | 59.37 | 73.35 | 83.74 | 81.02 |
| TotalNights | 2.52 | 2.95 | 7.91 | 2.24 | 2.70 | 3.17 | 3.16 |
| Adults | 1.94 | 1.96 | 1.88 | 1.00 | 2.01 | 1.98 | 2.55 |
| Children | 0.00 | 0.00 | 0.04 | 0.00 | 0.00 | 1.41 | 0.00 |
| ADR | 85.69 | 106.83 | 103.35 | 92.71 | 93.26 | 159.46 | 160.43 |
| TotalOfSpecialRequests | 0.14 | 1.51 | 0.56 | 0.23 | 0.09 | 0.96 | 0.77 |

### 5.4 Selected categorical profiles

Weighted category percentages:

**MarketSegment**
- C0: Groups 57.1%, Offline TA/TO 36.8%, Online TA 5.2%.
- C1: Online TA 90.6%.
- C2: Online TA 68.1%, Offline TA/TO 16.7%, Direct 10.5%.
- C3: Corporate 16.7%, Groups 19.4%, Offline TA/TO 26.7%, Online TA 25.9%.
- C4: Offline TA/TO 33.6%, Online TA 32.5%, Groups 21.3%.
- C5: Online TA 78.9%, Direct 15.5%.
- C6: Online TA 85.9%, Direct 9.0%.

**DepositType**
- C0: Non Refund 59.5%, No Deposit 40.5%.
- C1: No Deposit 100%.
- C2: No Deposit 96.7%, Non Refund 3.2%.
- C3: No Deposit 84.1%, Non Refund 15.9%.
- C4: No Deposit 82.4%, Non Refund 17.5%.
- C5: No Deposit 99.9%.
- C6: No Deposit 99.4%.

**CustomerType**
- C0: Transient 53.2%, Transient-Party 40.2%, Contract 6.5%.
- C1: Transient 87.4%, Transient-Party 6.2%, Contract 6.0%.
- C2: Transient 88.2%, Transient-Party 9.0%.
- C3: Transient 64.5%, Transient-Party 34.1%.
- C4: Transient 70.7%, Transient-Party 27.9%.
- C5: Transient 92.8%, Transient-Party 4.5%.
- C6: Transient 94.3%, Transient-Party 4.6%.

**Meal**
- C0: BB 81.0%, HB 17.7%.
- C1: BB 66.4%, SC 30.6%.
- C2: BB 77.8%, SC 15.8%.
- C3: BB 86.1%, SC 8.7%.
- C4: BB 75.4%, SC 15.4%.
- C5: BB 89.7%, HB 7.8%.
- C6: BB 90.4%, HB 8.8%.

**ReservedRoomType**
- C0: A 98.8%.
- C1: A 83.7%, D 13.3%.
- C2: A 70.0%, D 24.6%.
- C3: A 90.6%, D 7.1%.
- C4: A 90.5%, D 7.2%.
- C5: A 45.2%, F 32.6%, E 5.6%, G 5.7%.
- C6: D 76.1%, A 10.5%, E 8.9%.

Temporary descriptive labels (interpretive summaries, not causal claims):
- C0: Long-lead group bookings.
- C1: Online travel-agent bookings.
- C2: Longer-stay bookings.
- C3: Solo-adult and mixed-channel bookings.
- C4: General mixed-channel bookings.
- C5: Higher-priced bookings with children.
- C6: Higher-priced, larger adult parties.

### 5.5 K-Means stability

K=7 was fitted on the full dataset with the same weighted setup for seeds 42, 0, 1, 7, and 21. Adjusted Rand Index (ARI) was calculated on frequency-expanded labels relative to seed 42:

| Seed | ARI vs seed 42 | Weighted inertia |
|---:|---:|---:|
| 42 | 1.00000 | 330,252.96 |
| 0 | 1.00000 | 330,252.96 |
| 1 | 0.99996 | 330,252.95 |
| 7 | 0.99993 | 330,252.97 |
| 21 | 0.99666 | 330,245.75 |

**Interpretation:** The K=7 solution is highly consistent across tested initializations. Cluster IDs are arbitrary; ARI accounts for label permutations. Seed 21 gives a slightly different but still highly similar partition.

### 5.6 Initial reference vs selected K

The initial K=2 run is used here as the K-Means reference configuration from the original K search. It is not presented as a universal scikit-learn default. The selected K=7 configuration improves both internal metrics on the same 10,000-observation frequency-proportional evaluation sample.

| Configuration | K | Silhouette | Davies–Bouldin |
|---|---:|---:|---:|
| Initial reference | 2 | 0.1627 | 2.1943 |
| Selected | **7** | **0.1769** | **1.5829** |

K=7 is retained because it improves both reported metrics relative to the initial K=2 reference and was the strongest tested K in the extended comparison. The comparison remains sample-based; it is not an exact frequency-weighted full-population evaluation.

## 6. Agglomerative Hierarchical Clustering

A 5,000-observation frequency-proportional sample (with replacement, seed 42) and the same 31-dimensional representation were used. Linkage methods `ward`, `complete`, and `average` were tested with K=5..9.

| Linkage | K | Silhouette | Davies–Bouldin | Smallest cluster | Largest cluster |
|---|---:|---:|---:|---:|---:|
| Ward | 5 | 0.1550 | 1.8464 | 292 | 2,142 |
| Ward | 6 | 0.1511 | 1.7646 | 197 | 1,945 |
| **Ward** | **7** | **0.1502** | **1.6773** | **197** | **1,945** |
| Ward | 8 | 0.1247 | 1.8416 | 197 | 1,197 |
| Ward | 9 | 0.1284 | 1.8106 | 127 | 1,197 |
| Complete | 5 | 0.1409 | 1.5139 | 3 | 3,368 |
| Complete | 6 | 0.1378 | 1.5893 | 3 | 3,368 |
| Complete | 7 | 0.1382 | 1.5018 | 3 | 3,368 |
| Complete | 8 | 0.1156 | 1.4953 | 3 | 3,368 |
| Complete | 9 | 0.0882 | 1.5210 | 3 | 3,188 |
| Average | 5 | 0.4189 | 0.9397 | 3 | 4,838 |
| Average | 6 | 0.4150 | 0.8900 | 3 | 4,838 |
| Average | 7 | 0.4142 | 0.7590 | 1 | 4,838 |
| Average | 8 | 0.3398 | 0.8238 | 1 | 4,821 |
| Average | 9 | 0.3202 | 0.9112 | 1 | 4,821 |

**Interpretation and selection:**
- Retain Ward K=7 as the practical hierarchical comparison because it produces seven usable clusters without the extreme collapse seen with complete and average linkage.
- Complete and average linkage can show attractive metric values, but their distributions are pathological. For example, average linkage puts 4,838 of 5,000 observations in one cluster and leaves a cluster with one observation at K=7.
- Evaluate cluster balance and usefulness alongside internal metrics; do not select a configuration based on a metric alone.

### Baseline vs selected configuration

The baseline uses the scikit-learn defaults: `n_clusters=2`, `linkage="ward"`. The selected practical configuration is Ward with K=7.

| Configuration | Linkage | K | Silhouette | Davies–Bouldin | Smallest cluster | Largest cluster |
|---|---|---:|---:|---:|---:|---:|
| Baseline (library defaults) | Ward | 2 | 0.3774 | 1.2179 | 292 | 4,708 |
| Selected practical configuration | Ward | **7** | 0.1502 | 1.6773 | 197 | 1,945 |

The baseline's stronger numerical scores accompany a highly imbalanced two-cluster split. Ward K=7 is retained as a more useful multi-segment hierarchical comparison, not because it wins on either metric. This explicitly records the trade-off between internal scores and cluster structure.

### Matched K-Means vs Ward comparison

Both algorithms were fitted unweighted on the exact same 5,000-observation sample and evaluated on those same observations:

| Algorithm | Configuration | Silhouette | Davies–Bouldin |
|---|---|---:|---:|
| K-Means | K=7 | **0.1769** | **1.5953** |
| Agglomerative | Ward, K=7 | 0.1502 | 1.6773 |

Both metrics favor K-Means in this matched sample. This is the appropriate direct numerical comparison between these two methods.

### Dendrogram

- Ward linkage, Euclidean distance, on a 200-observation frequency-proportional sample (seed 42).
- Display settings: `truncate_mode="lastp"`, `p=30`, `show_leaf_counts=True`, `show_contracted=True`.
- Cut distance **10.1097** produced exactly seven clusters with `fcluster(..., criterion="distance")`.
- Sample cluster sizes: **33, 43, 5, 57, 14, 47, 1**.
- This is an illustrative sample dendrogram, not a hierarchy fitted to the full dataset. One resulting group is a singleton.
- Default dendrogram branch colors are not the final seven cluster labels.

![Ward hierarchical clustering dendrogram](clustering_dendrogram.png)

## 7. DBSCAN

DBSCAN was explored on a 5,000-observation frequency-proportional sample (with replacement, seed 42), using the same 31-dimensional representation and Euclidean distance.

### Parameter exploration

10th-nearest-neighbor distance distribution:
- 25th percentile: 0.5243
- 50th percentile: 0.7553
- 75th percentile: 1.4116
- 90th percentile: 1.7678
- 95th percentile: 2.0927
- 99th percentile: 2.9675

An exploratory region around eps 2.0–2.5 was considered from the distance curve, followed by a parameter grid.

Initial grid:
- `eps`: 0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.2, 2.5
- `min_samples`: 5, 10, 15

Refined grid:
- `eps`: 1.30 through 1.70 in increments of 0.05 (nine values).
- `min_samples`: 10, 15, 20

Observed trade-off:
- Smaller eps values produced many fragmented clusters and more noise.
- Larger eps values produced a dominant cluster containing most observations.
- No tested configuration produced a compelling balanced solution.

Representative outcomes:
- eps=0.8, min_samples=15: 39 clusters, 44.44% noise, largest cluster 4.60%, Silhouette 0.3489, DB 1.0390 (metrics on non-noise observations only).
- eps=1.5, min_samples=15: 6 clusters, 11.44% noise, largest cluster 64.42%, Silhouette 0.1620, DB 1.3532 (metrics on non-noise observations only).
- eps=1.8, min_samples=15: 5 clusters, 5.08% noise, largest cluster 66.74%, Silhouette 0.1766, DB 1.5384.
- eps=2.2: 3 clusters, largest cluster approximately 93.4%, indicating near-collapse.

Refined-grid observations:
- eps 1.30–1.40: 26–44 clusters, 18.12–29.84% noise, largest cluster about 11.1%.
- eps 1.45–1.70: 5–8 clusters, 5.16–15.60% noise, largest cluster 62.54–66.74%.

### Baseline vs selected configuration

The baseline is the scikit-learn default configuration (`eps=0.5`, `min_samples=5`). The selected practical configuration is `eps=1.5`, `min_samples=15`.

| Configuration | eps | min_samples | Non-noise clusters | Noise observations | Noise percentage | Silhouette* | Davies–Bouldin* |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (library defaults) | 0.5 | 5 | 154 | 2,498 | 49.96% | 0.3506 | 0.9534 |
| Selected practical configuration | 1.5 | 15 | 6 | 572 | 11.44% | 0.1620 | 1.3532 |

*Both internal metrics are calculated on non-noise observations only. The baseline's numerically stronger scores must be interpreted alongside its 154 clusters and nearly 50% noise. The selected configuration reduces fragmentation and noise but creates one dominant cluster. It is therefore a practical representative of the explored trade-off, not a metric-optimal or well-balanced density solution.

### Reproduced DBSCAN configuration

Configuration: `eps=1.5`, `min_samples=15`, Euclidean distance.

| Metric | Result |
|---|---:|
| Non-noise clusters | 6 |
| Noise observations | 572 |
| Noise percentage | 11.44% |
| Smallest non-noise cluster | 15 |
| Largest non-noise cluster | 3,221 |
| Silhouette (excluding noise) | 0.1620 |
| Davies–Bouldin (excluding noise) | 1.3532 |

Non-noise cluster sizes:
- C0: 835
- C1: 3,221
- C2: 85
- C3: 216
- C4: 56
- C5: 15

The six cluster sizes sum to 4,428; adding 572 noise observations gives 5,000 sample observations.

**Interpretation:** This setting produces one dominant cluster, several very small clusters, and 11.44% noise. Metrics exclude noise and do not describe the entire sample. Sampling with replacement may affect DBSCAN density counts.

## 8. PCA visualization

- PCA was fitted on a 10,000-observation frequency-proportional sample with replacement (seed 42).
- PCA itself was unweighted.
- PC1 explained variance: **23.93%**.
- PC2 explained variance: **14.81%**.
- Combined explained variance: **38.74%**.
- The 2D projection showed some directional/outer-region structure but substantial overlap in the central region.

**Interpretation:** The first two components retain only 38.74% of the original variance. PCA is a useful visualization, but it cannot prove separation in all 31 dimensions or replace numerical evaluation.

![PCA visualization of weighted K-Means clusters](clustering_pca.png)

## 9. Overall model selection

### Preferred solution: frequency-weighted K-Means, K=7

Reasons:
1. K=7 achieved the best Silhouette (0.1769) and Davies–Bouldin (1.5829) among the tested K values in the extended K-Means comparison.
2. In the matched 5,000-observation comparison with Ward Agglomerative, K-Means had a higher Silhouette and lower Davies–Bouldin score.
3. The weighted cluster sizes are nonzero and the seven profiles have interpretable booking characteristics.
4. The solution was highly stable across tested random seeds.
5. DBSCAN produced a dominant cluster, several very small clusters, and a noise fraction of 11.44%.
6. Complete and average Agglomerative linkage produced extreme cluster imbalance; Ward was the more practical hierarchical alternative.

**Qualification:** Separation is modest and substantial overlap remains. The conclusion is that K-Means K=7 is the most defensible solution among the tested configurations under this feature representation and evaluation methodology—not that the dataset objectively contains exactly seven distinct groups.

## 10. Limitations and reporting cautions

1. **Approximate metrics:** Silhouette and Davies–Bouldin are calculated on samples and are not exact frequency-weighted full-population metrics.
2. **Sampling with replacement:** Frequency-proportional sampling with replacement can duplicate physical rows and affect metrics and density-based clustering.
3. **Different sample sizes:** K-Means K-selection uses 10,000 evaluation observations; Agglomerative and DBSCAN use 5,000. Do not compare those scores as if they came from one identical evaluation protocol.
4. **DBSCAN noise exclusion:** Its reported Silhouette and Davies–Bouldin scores exclude noise observations.
5. **Cluster imbalance:** DBSCAN and some Agglomerative linkage settings produce highly imbalanced groups.
6. **PCA information loss:** The first two components retain 38.74% of variance.
7. **Interpretive labels:** Descriptive cluster names summarize observed profiles; they are not causal explanations or externally validated customer segments.
8. **No supervised target optimization:** `IsCanceled` is excluded from the feature set and is not used to tune the unsupervised models.

## 11. Clustering leakage audit

This audit covers the clustering task only. The team's regression and classification leakage audits must be documented separately in the overall project report.

### Analysis target and outcome separation

- Clustering is treated as an unsupervised analysis of booking attributes. `IsCanceled` is excluded and is not used as a clustering feature, cluster-selection criterion, or tuning target. This prevents the discovered groups from being constructed using the cancellation outcome.
- `AssignedRoomType` is excluded because it can reflect a later operational room-assignment decision rather than the originally requested booking attribute.
- No supervised target labels are used to choose K-Means, Agglomerative, or DBSCAN configurations.

### Timing and meaning of retained features

- `LeadTime`, `TotalNights`, `Adults`, and `Children` describe booking timing or party/stay characteristics and are meaningful dimensions for booking segmentation.
- `MarketSegment`, `DepositType`, `CustomerType`, `Meal`, and `ReservedRoomType` describe booking or requested-product characteristics. They are one-hot encoded rather than treated as ordinal numbers.
- `ADR` and `TotalOfSpecialRequests` require attention to the intended analysis point. They are retained as recorded booking attributes in this exploratory dataset, but a strictly prospective segmentation performed at the instant of booking should verify that the values are available at that instant and are not updated later. If they are only finalized after booking creation, they should be removed or replaced with booking-time snapshots.
- `Agent` and `Country` are excluded from the baseline because their high cardinality could make the grouping dominated by agent/country categories. This is a representation and interpretability decision, not a claim that these columns are target leakage.
- `ArrivalDateYear` and `ArrivalDateWeekNumber` were omitted initially because of time-coverage and redundancy concerns. `StaysInWeekendNights` and `StaysInWeekNights` are represented by `TotalNights` to avoid including overlapping stay-duration measures.
- `RequiredCarParkingSpaces` was omitted because it is highly sparse.
- `SampleWeight` is used only as a frequency weight for weighted scaling and K-Means fitting. It is not included in the feature matrix, because doing so would make cluster membership directly depend on the compression frequency.

### Separation of preprocessing, tuning, and evaluation

- The feature list and encoding/scaling approach define the clustering representation before model fitting. Numerical scaling and categorical one-hot encoding are applied consistently to the clustering inputs.
- K-Means uses `SampleWeight` for weighted scaling and full-data fitting. Agglomerative and DBSCAN use the documented 5,000-observation frequency-proportional sample because of computational and algorithmic constraints.
- Hyperparameters are selected using unsupervised internal criteria and cluster-structure diagnostics. `IsCanceled` and other supervised outcomes are not used for tuning.
- Reported Silhouette and Davies–Bouldin values are sample-based; DBSCAN scores additionally exclude noise observations. These limitations are stated alongside the results rather than presenting the scores as exact full-population weighted estimates.

**Scope limitation:** This is the clustering contribution to the team's leakage audit. It does not replace the required regression and classification leakage analyses or the integrated team-level audit.

## 12. Final evidence checklist before submission

- [ ] Confirm the official milestone instructions and ensure every required deliverable is addressed.
- [x] Include the final K-Means K-selection table and explain why K=7 was retained.
- [x] Include the matched K-Means vs Ward comparison, clearly identifying the shared 5,000-observation sample.
- [x] Include DBSCAN parameter search and explain the fragmentation-versus-dominant-cluster trade-off.
- [x] Include the PCA plot and explain its 38.74% explained variance.
- [x] Include the Ward dendrogram and state that it is based on a 200-observation sample.
- [x] Include the weighted K-Means cluster-size table and seven cluster profiles.
- [x] Include feature rationale and leakage exclusions.
- [x] State all sampling and metric limitations.
- [x] Verify final figure filenames and report formatting before submission.

---

**Evidence status:** Numerical results above are recorded from experiment outputs supplied during the project work. Preserve the distinctions between full-data weighted fitting, frequency-proportional sample fitting, and sample-based metric evaluation in the final report.

## 13. Feature Expansion Experiments

### 13.1 Objective

After establishing the 11-feature baseline representation, two additional experiments were conducted to evaluate whether four candidate booking characteristics could improve the discovered clusters:

- `BookingChanges`
- `IsRepeatedGuest`
- `HasCompany`
- `DistributionChannel`

Both experiments used the same cleaned dataset, frequency weights, K-Means configuration, K values (2-8), and fixed 10,000-observation frequency-proportional evaluation sample (seed 42). The baseline results were reproduced for direct comparison.

### 13.2 Experiment V1: Expanded representation with standardized indicators

The first experiment added the four candidate features to the original 11-feature representation:

- `BookingChanges`, `IsRepeatedGuest`, and `HasCompany` were treated as numerical features and standardized.
- `DistributionChannel` was one-hot encoded.

The results showed an unusually high Silhouette score for K=2 (0.4421). However, the resulting clusters were highly imbalanced: 74,438 and 4,501 represented bookings. Inspection also showed that rare binary indicators could disproportionately influence Euclidean distances when standardized. Some clusters became strongly associated with individual rare categories, such as company bookings or repeated guests.

Therefore, the high K=2 score was not considered sufficient evidence that this representation was preferable.

### 13.3 Experiment V2: Expanded representation with one-hot encoded indicators

A second experiment was conducted to investigate the effect of the binary encoding choice.

The representation retained the original six numerical features and added `BookingChanges` as a standardized numerical feature. The following categorical features were one-hot encoded:

- Original categorical features: `MarketSegment`, `DepositType`, `CustomerType`, `Meal`, and `ReservedRoomType`.
- Added categorical features: `DistributionChannel`, `IsRepeatedGuest`, and `HasCompany`.

This produced a 40-dimensional expanded representation, compared with 31 dimensions in the baseline.

The results did not demonstrate a consistent improvement over the baseline.

### 13.4 Metric comparison

All values below are calculated using the same evaluation sampling procedure.

| K | Baseline Silhouette | V1 Silhouette | V2 Silhouette | Baseline DB | V1 DB | V2 DB |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 0.1627 | 0.4421 | 0.1461 | 2.1943 | 1.3918 | 2.3751 |
| 3 | 0.1627 | 0.1493 | 0.1446 | 1.8430 | 2.0095 | 2.0085 |
| 4 | 0.1617 | 0.1501 | 0.1411 | 1.7450 | 1.8084 | 1.9122 |
| 5 | 0.1649 | 0.1558 | 0.1460 | 1.7691 | 1.6991 | 1.7869 |
| 6 | 0.1693 | 0.1704 | 0.1507 | 1.7083 | 1.4973 | 1.7517 |
| 7 | 0.1769 | 0.1623 | 0.1530 | 1.5829 | 1.5188 | 1.7274 |
| 8 | 0.1619 | 0.1649 | 0.1543 | 1.6810 | 1.5351 | 1.6231 |

A lower Davies-Bouldin score is preferable, while a higher Silhouette score is preferable.

### 13.5 Interpretation and representation decision

The experiments led to the following observations:

1. V1 produced a misleadingly attractive K=2 Silhouette score alongside a highly imbalanced cluster split. Standardizing rare binary indicators can amplify their influence on Euclidean distance.
2. V2 avoided standardizing the two binary indicators, instead treating them as categorical variables. Nevertheless, its Silhouette scores were lower than the baseline for every tested K.
3. V2 also had higher Davies-Bouldin scores than the baseline for K=2 through K=7. Although V2 had a lower Davies-Bouldin score at K=8, its Silhouette score remained lower than the baseline.
4. One-hot encoding does not eliminate the influence of added categorical dimensions on Euclidean distance. The expanded representation therefore cannot be assumed to be automatically better balanced.

**Final decision:** Retain the original 11-feature representation as the selected K-Means representation and K=7 as the selected number of clusters. Among K=2-8, the baseline K=7 achieved the highest Silhouette score (0.1769) and lowest Davies-Bouldin score (1.5829).

The two expanded representations are retained as documented experimental alternatives, but neither replaces the selected baseline.
