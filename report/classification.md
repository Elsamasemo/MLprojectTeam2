# Task B – Classification (IsCanceled)

**Authors:** Sections B.1–B.5 – Toqa Yehia; Sections B.6–B.12 – Sama.

| Section | Topic | Author | Code |
|---|---|---|---|
| B.1–B.3 | Prediction point, data preparation, EDA, leakage audit | Toqa Yehia | `config.py`, `data.py`, `audit.py`, `eda.py`, `preprocess.py` |
| B.4 | Model 1 – Logistic Regression (and the shared experiment protocol) | Toqa Yehia | `experiment.py`, `models/logistic_regression.py` |
| B.5 | PCA and LDA | Toqa Yehia | `dimred.py` |
| B.6–B.7 | Model 2 – Random Forest, Model 3 – XGBoost | Sama | `models/random_forest.py`, `models/xgboost_model.py` |
| B.8–B.10 | Model comparison, final test evaluation, confusion matrix | Sama | `final.py` |
| B.11–B.12 | Saved pipeline, inference and application | Sama | `predict.py`, `Frontend/server/classification_api.py`, `Frontend/client/src/Classification.jsx` |

All code is in `Frontend/src/classification/`; all results are in `outputs/classification/`.

---

## B.1 Prediction point

We predict cancellation **at the moment a booking is first entered into the hotel's Property Management System (PMS)**. A model used at that moment can only see information the hotel has when the booking is created. Every feature below was checked against this rule; anything filled in or updated later in the booking's life (up to check-in or cancellation) was removed.

## B.2 Data preparation

### B.2.1 Order of operations
1. Load `H2.csv` (79,330 rows × 31 columns) and verify all 31 source columns are present. The `NULL`/`NA` text is kept as text at load time so nothing is silently converted.
2. **Remove exact duplicate rows**: 25,902 removed, leaving 53,428. This happens *before* splitting; otherwise the same booking could appear in both train and test, inflating test scores. Removing duplicates also changed the class balance: the cancellation rate fell from 41.7% (raw) to 30.0%, and 93% of the Non Refund bookings (12,868 → 845) were duplicates, mostly identical group bookings. We accepted this because keeping them would put copies of the same booking in both train and test and inflate the scores.
3. **Stratified 80/20 split** (seed 42): 42,742 training rows and 10,686 test rows. The cancellation rate is preserved (train 0.301, test 0.300). The test set is not used again until final evaluation.
4. Clean the training set, *learning* the few required values (modes) from training data only.
5. Clean the test set with the values learned on train. Test rows are never dropped.

### B.2.2 Cleaning steps

| Step | Action | Justification |
|---|---|---|
| a | Trim whitespace in all text columns | Prevents `"BB "` and `"BB"` from becoming separate categories |
| b | `NULL` / `NA` text → missing (Children 2, Country 5, Agent 4,464, Company 40,527 in train) | Placeholders used by the source file |
| c | `Children` missing → 0 | Only 4 rows in the whole file; 0 is the dominant value |
| d | `Meal = "Undefined"` → `"SC"` | Both mean "no meal package" (dataset paper) |
| e | Drop rows with 0 adults, 0 children and 0 babies (**train only**, 122 rows) | Not valid bookings; the test set is left as it would arrive in practice (32 such rows kept) |
| f | `MarketSegment` / `DistributionChannel = "Undefined"` → training mode (`Online TA`, `TA/TO`) | Mode learned on train only, reused on test |
| g | `Agent` missing → `"No Agent"` | Missing means "booked without an agent", a real category |
| h | `Company` → binary `HasCompany` | 95% missing; only "is this a company booking?" carries information |
| i | `TotalNights = weekend + week nights`, `TotalGuests = adults + children + babies` | Row-wise features; nothing is learned across rows, so no leakage |
| j | Drop leaky and non-useful columns (B.3) and keep the 21 final features | — |

**Final features (21):**
- Numeric (13): LeadTime, ArrivalDateWeekNumber, ArrivalDateDayOfMonth, StaysInWeekendNights, StaysInWeekNights, Adults, Children, IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled, HasCompany, TotalNights, TotalGuests
- Categorical (8): ArrivalDateMonth, Meal, MarketSegment, DistributionChannel, ReservedRoomType, DepositType, Agent, CustomerType

### B.2.3 Preprocessing pipeline
All data-dependent transformations are inside one scikit-learn `Pipeline`:

```
numeric (13)     → SimpleImputer(median) → StandardScaler*
categorical (8)  → SimpleImputer(most_frequent) → OneHotEncoder(min_frequency=100, handle_unknown="infrequent_if_exist")
→ model
```
\* Scaling is applied for Logistic Regression and before PCA/LDA. Tree models skip it, because their threshold splits are unaffected by scale.

- **Why a Pipeline:** during cross-validation, the imputer, scaler and encoder are re-fitted on the training folds only and then applied to the held-out fold. The validation fold never influences the means, standard deviations or category lists, which prevents preprocessing leakage.
- **`min_frequency=100`:** categories with fewer than 100 training rows (e.g. rare agents) are merged into one "infrequent" column. After encoding there are 83 input columns.
- **`handle_unknown`:** a category never seen in training (e.g. a new agent entered in the GUI) is mapped to the infrequent column instead of raising an error.

### B.2.4 Exploratory analysis (training set only)

All EDA for this task was done on the **training split only**, so the test set stays unseen. Command: `python -m src.classification eda`.

**Class balance.** 29,792 bookings were not cancelled and 12,828 were cancelled (30.1%). The classes are imbalanced, which is why we use F1 instead of accuracy and try class weighting in every model (`eda_class_balance.png`).

**Cancellation rate by feature** (`eda_cancel_rate_by_category.png`, `eda_cancel_rate_by_number.png`):

| Feature | Finding |
|---|---|
| DepositType | Non Refund 96.9% cancelled (653 rows), No Deposit 29.0%. This is the strongest single signal. |
| LeadTime | The cancel rate rises steadily with lead time: 10.7% for 0–7 days, 49.0% for more than a year. |
| PreviousCancellations | Guests with exactly 1 earlier cancellation cancel 79.9% of the time (787 rows). |
| MarketSegment | Online TA 36.2% vs Corporate 12.2% and Complementary 9.9%. |
| CustomerType | Transient 32.5% vs Group 9.1%. |
| IsRepeatedGuest | Repeated guests 11.5% vs new guests 30.7%. |
| DistributionChannel | TA/TO 33.1% vs Direct 15.8%. |
| ArrivalDateMonth | Small differences (25–35%), so the season matters less than the booking type. |

These patterns match what we expect from hotel bookings, and none of these features is filled in after the booking is made.

**Skewness and outliers** (`eda_skew_outliers.csv`, `eda_numeric_distributions.png`, `eda_boxplots.png`). Outliers were counted with the IQR rule (value > Q3 + 1.5·IQR):

| Feature | Skewness | Outliers (IQR) | Max |
|---|---|---|---|
| PreviousCancellations | 23.2 | 2.2% | 21 |
| PreviousBookingsNotCanceled | 19.1 | 2.8% | 72 |
| TotalNights | 3.3 | 2.2% | 48 |
| StaysInWeekNights | 2.6 | 1.3% | 34 |
| LeadTime | 1.6 | 3.2% | 629 |

**Decision on outliers.** We kept them. They are real bookings, not data errors: a 629-day lead time or a 48-night stay is unusual but possible. Removing them would also mean removing the same kind of bookings at prediction time. The only rows we removed were the 122 bookings with zero guests, which are invalid.

**Decision on skewness.**
- *Tree models (Random Forest, XGBoost):* no transform needed. Trees split on thresholds, so any order-preserving transform such as a log gives exactly the same splits.
- *Logistic Regression:* we tested `log1p` on the five most skewed features with the balanced Logistic Regression and the same 5 folds (`eda_log_transform_check.csv`). F1 went from 0.578 to 0.594 and ROC-AUC from 0.749 to 0.760. So the log transform does help the linear model a little. We did **not** add it to the final pipeline, because the deployed model is XGBoost, where it changes nothing, and Logistic Regression stays clearly below the tree models either way (0.594 vs 0.604). We report it as a possible improvement for the linear model.

## B.3 Leakage audit – classification

Evidence is computed on the de-duplicated data (`outputs/classification/leakage_evidence.txt`, produced by `python -m src.classification audit`).

| Column | Type | Evidence (cancellation rate) | Decision |
|---|---|---|---|
| ReservationStatus | Direct | Check-Out 0.0%, Canceled 100%, No-Show 100% | **Drop**: it *is* the label |
| ReservationStatusDate | Direct | Set on the day of cancellation or check-out | **Drop**: its timing reveals the label |
| AssignedRoomType | Indirect | Assigned ≠ reserved: 5.2% vs 33.2% | **Drop**: rooms are assigned at check-in, so a changed room implies arrival |
| BookingChanges | Indirect | >0 changes: 16.4% vs 32.7% | **Drop**: counted until check-in *or* cancellation, so it grows over time |
| DaysInWaitingList | Indirect | Known only once the booking leaves the waiting list | **Drop** |
| Country | Indirect | PRT 37.0% vs FRA 20.9%, DEU 20.8% | **Drop**: the paper notes nationality is corrected at check-in; cancelled bookings keep the default |
| RequiredCarParkingSpaces | Borderline | >0: **0.0%** cancelled (1,896 rows) | **Drop**: requested at or near arrival |
| TotalOfSpecialRequests | Borderline | >0: 22.0% vs 38.3% | **Drop**: requests can be added later in the booking's life |
| ADR | Borderline | ADR = 0: 10.2% vs 30.4% | **Drop**: recalculated over the stay |
| ArrivalDateYear | Not useful | — | **Drop**: a deployed model only sees future years it was never trained on; month/week/day carry seasonality |
| Company, Babies | Not useful | Company 95% missing; Babies almost always 0 | Replaced by `HasCompany` / kept only inside `TotalGuests` |

**Quantifying the Country decision.** Using Random Forest (tuned_2) on the same 5 folds, adding `Country` back raises ROC-AUC from 0.780 to 0.845 and F1 from 0.596 to 0.653. A gain that large from a single "origin" field is consistent with the leak described in the dataset paper. We accept the lower score in exchange for a model that is valid at the prediction point. Adding `ArrivalDateYear` changes ROC-AUC by only +0.003, so dropping it costs essentially nothing.

**Separation of stages.**
- De-duplication happens before the split, and the split before any learning.
- Cleaning values (modes) are learned on train only.
- Scaling, encoding, PCA and LDA are fitted inside the pipeline on the training folds only.
- Hyperparameter search uses 5-fold CV on the training set only.
- The test set is used **once**, after the final model is chosen (B.9).

## B.4 Model 1 – Logistic Regression

Experimental protocol (identical for all three models):
- 5-fold stratified CV on the 42,620 training rows, with fixed seed 42, so every configuration is scored on the same folds.
- Metrics: accuracy, precision, recall, F1, ROC-AUC, PR-AUC.
- **Selection metric: F1.** Only 30% of bookings are cancelled, so a model that always predicts "not cancelled" reaches 70% accuracy with F1 = 0.

| Config | Hyperparameters | Accuracy | Precision | Recall | **F1** | ROC-AUC | Train F1 |
|---|---|---|---|---|---|---|---|
| baseline | defaults (C=1, L2, lbfgs) | 0.736 | 0.660 | 0.251 | 0.363 | 0.748 | 0.365 |
| tuned_1 | C = 0.1 | 0.735 | 0.660 | 0.246 | 0.358 | 0.748 | 0.360 |
| tuned_2 | C = 1, class_weight = balanced | 0.661 | 0.462 | 0.770 | 0.578 | 0.749 | 0.579 |
| tuned_3 | RandomizedSearchCV (20 trials): C ∈ logU[1e-3, 1e2], penalty {L1, L2}, class_weight {None, balanced}, liblinear → **C = 1.146, L2, balanced** | 0.662 | 0.463 | 0.771 | **0.578** | 0.749 | 0.579 |

**Interpretation.**
- *Regularisation (tuned_1) has no effect.* Train and CV F1 are almost identical, so the model is not overfitting and stronger shrinkage changes nothing.
- *Class weighting is the decisive change.* Up-weighting the minority class moves the decision boundary: recall rises from 25% to 77% at the cost of precision (66% → 46%), and F1 improves from 0.36 to 0.58.
- *ROC-AUC stays at 0.75 in every configuration.* Weighting changes *where* the threshold sits, not how well the model *ranks* bookings. The linear model's ranking ability is the limit, which motivates the non-linear tree models.
- The systematic search confirms tuned_2: the best configuration found is essentially the same (C ≈ 1.15, balanced).

## B.5 PCA and LDA

**PCA.** PCA was fitted on the preprocessed (scaled + one-hot, 83-column) training matrix. **24 components explain 95% of the variance** (figure `pca_explained_variance.png`). We use the 95% threshold as a standard compromise between compression (83 → 24) and information retained.

**LDA.** With two classes, LDA yields at most one discriminant component (classes − 1).

All comparisons use each model's best tuned configuration and the same 5 folds. PCA and LDA are pipeline steps, fitted on training folds only.

| Model | Features | F1 | ROC-AUC |
|---|---|---|---|
| Logistic Regression | Original (83) | **0.578** | **0.749** |
| Logistic Regression | PCA (24) | 0.559 | 0.725 |
| Logistic Regression | LDA (1) | 0.569 | 0.739 |
| Random Forest | Original (83) | **0.603** | **0.782** |
| Random Forest | PCA (24) | 0.579 | 0.760 |

**Interpretation.**
- *PCA lowers both models.* PCA keeps the directions of largest **variance**, which are not necessarily the directions that **separate** cancelled from non-cancelled bookings.
- *Random Forest loses more with PCA.* Rotated components mix features together, so the trees can no longer make clean splits such as `DepositType = Non Refund`. Training also becomes slower (2.8 s vs 1.2 s per fold), because the trees lose their simple axis-aligned splits.
- *LDA keeps most of the performance with a single feature* (F1 0.569 vs 0.578), because its one component is chosen specifically to separate the two classes.
- **Conclusion:** the deployed models use the original feature space.

**Saved artifacts.** The fitted PCA and LDA pipelines are also saved, so they can be reused without refitting. `pca_lda` fits each one on the full training set and writes it to `artifacts/classification/`:
- `lr_pca.joblib`: preprocessing + PCA (24 components) + Logistic Regression
- `rf_pca.joblib`: preprocessing + PCA (24 components) + Random Forest
- `lr_lda.joblib`: preprocessing + LDA (1 component) + Logistic Regression

Each file holds the whole pipeline, so the scaler, encoder and PCA/LDA learned on train are applied to new data in the same way. Like the main model, these files are not in git and are regenerated with `python -m src.classification pca_lda` (see Reproduce at the end).

---

## Protocol for the tree models (B.6–B.7)

All experiments use the same protocol as Logistic Regression (Section B.4):
- the same cleaned training set (42,620 rows, 21 features, see B.2),
- the same 5 stratified folds (seed 42),
- the same metrics,
- **F1 as the selection metric.**

Tree models use the same preprocessing pipeline **without** scaling, because threshold splits do not depend on feature scale.

## B.6 Model 2 – Random Forest

**How it works.** A Random Forest trains many decision trees. Each tree sees a bootstrap sample of the rows (sampling with replacement), and at every split it may only consider a random subset of the features. The final prediction is the average of all trees' votes. Averaging many decorrelated, individually overfitting trees reduces variance; this technique is called *bagging*. Random Forest is the ensemble model required by the specification.

| Config | Hyperparameters | Accuracy | Precision | Recall | **F1** | ROC-AUC | PR-AUC | Train F1 | Fit s/fold |
|---|---|---|---|---|---|---|---|---|---|
| baseline | defaults (100 trees, unlimited depth) | 0.738 | 0.586 | 0.444 | 0.505 | 0.757 | 0.590 | **0.979** | 0.8 |
| tuned_1 | 200 trees, max_depth 20, min_samples_leaf 3 | 0.748 | 0.700 | 0.284 | 0.404 | 0.781 | 0.628 | 0.506 | 1.1 |
| tuned_2 | 300 trees, min_samples_leaf 2, class_weight balanced | 0.715 | 0.520 | 0.699 | 0.596 | 0.780 | 0.618 | 0.782 | 1.8 |
| tuned_3 | RandomizedSearchCV (15 trials) → **300 trees, max_depth 20, min_samples_leaf 2, max_features sqrt, class_weight balanced** | 0.699 | 0.500 | 0.762 | **0.604** | 0.782 | 0.624 | 0.654 | 1.9 |

**Search space (tuned_3):**
- n_estimators {200, 300, 500}
- max_depth {10, 15, 20, 30, None}
- min_samples_leaf {1, 2, 4, 8}
- max_features {sqrt, log2, 0.3, 0.5}
- class_weight {None, balanced, balanced_subsample}
- optimisation metric: mean 5-fold CV F1

**Interpretation.**
- *The baseline overfits heavily.* Train F1 is 0.98 but CV F1 is only 0.50: unlimited-depth trees memorise the training rows.
- *Limiting tree size (tuned_1) removes the overfitting* (train 0.51 vs CV 0.40) and gives the best ROC-AUC/PR-AUC so far. But the model becomes cautious: it predicts "cancel" rarely, so recall falls to 28% and F1 drops.
- *Class weighting (tuned_2) is the key change.* Cancellations are the minority (30%); weighting them more raises recall to 70% and F1 to 0.60.
- *The search (tuned_3) combines both ideas* (depth limit + class weighting) and gives the best F1 with a much smaller train–CV gap (0.65 vs 0.60).

## B.7 Model 3 – XGBoost

**How it works.** XGBoost is a gradient-boosted tree ensemble. Unlike Random Forest, trees are built **sequentially**: each new, shallow tree is fitted to the errors (gradients) of the current ensemble, and its contribution is scaled by the learning rate. Bagging reduces variance by averaging independent trees; boosting reduces bias by correcting mistakes step by step.

| Config | Hyperparameters | Accuracy | Precision | Recall | **F1** | ROC-AUC | PR-AUC | Train F1 | Fit s/fold |
|---|---|---|---|---|---|---|---|---|---|
| baseline | defaults (100 trees, lr 0.3, depth 6) | 0.746 | 0.633 | 0.372 | 0.469 | 0.778 | 0.623 | 0.573 | 0.5 |
| tuned_1 | 400 trees, lr 0.05, depth 6 | 0.747 | 0.654 | 0.342 | 0.449 | 0.780 | 0.625 | 0.502 | 1.0 |
| tuned_2 | 600 trees, lr 0.05, depth 8, subsample 0.8, colsample 0.8, scale_pos_weight 1.9 | 0.724 | 0.533 | 0.663 | 0.591 | 0.782 | 0.632 | 0.764 | 2.2 |
| tuned_3 | RandomizedSearchCV (25 trials) → **774 trees, lr 0.0115, depth 9, min_child_weight 3, subsample 0.79, colsample 0.63, scale_pos_weight 1.9** | 0.715 | 0.519 | 0.723 | **0.604** | **0.785** | 0.632 | 0.643 | 2.7 |

**Search space (tuned_3):**
- n_estimators 200–900
- learning_rate log-uniform 0.01–0.3
- max_depth 3–10
- subsample 0.6–1.0
- colsample_bytree 0.5–1.0
- min_child_weight 1–9
- scale_pos_weight {1.0, 1.5, 1.9}
- optimisation metric: mean 5-fold CV F1

`scale_pos_weight` gives cancelled bookings more weight; it plays the same role as `class_weight="balanced"` in Random Forest. The exact ratio (non-cancelled / cancelled) in the training set is 29,792 / 12,828 ≈ 2.32. We searched {1.0, 1.5, 1.9}, and the search chose 1.9, a slightly milder weight than the exact ratio.

**Interpretation.**
- *The defaults already rank well* (ROC-AUC 0.778, better than any Logistic Regression run) but have low recall (37%).
- *A smaller learning rate with more trees (tuned_1) barely changes anything.* The ranking ability is already saturated at this feature set.
- *Weighting the positive class (tuned_2, tuned_3) again gives the big F1 jump* (0.47 → 0.60).
- The search prefers a **very small learning rate (0.0115) with many trees (774)**, plus row and column subsampling. This is the classic recipe for boosting that generalises well, and it shows in the moderate train–CV gap (0.64 vs 0.60).

## B.8 Model comparison and selection

All 12 runs are in `outputs/classification/model_comparison.csv` (with hyperparameters and training time), and the chart is `figures/model_comparison_f1.png`.

| Model | baseline F1 | tuned_1 F1 | tuned_2 F1 | tuned_3 F1 | best ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.363 | 0.358 | 0.578 | **0.578** | 0.749 |
| Random Forest | 0.505 | 0.404 | 0.596 | **0.604** | 0.782 |
| XGBoost | 0.469 | 0.449 | 0.591 | **0.604** | 0.785 |

**Selection criterion (fixed before looking at the test set):** the configuration with the highest mean 5-fold CV F1 on the training set. This gives **XGBoost tuned_3 (CV F1 0.6040)**, marginally ahead of Random Forest tuned_3 (0.6036). XGBoost also has the best CV ROC-AUC (0.785).  
**Cross-model observations.**
1. For all three models, tuning improved F1 substantially over the baseline (+0.21, +0.10, +0.14).
2. The single most important hyperparameter for every model was the **class weight**, because of the 30/70 class imbalance.
3. Both tree ensembles beat the linear model on every ranking metric (ROC-AUC 0.78 vs 0.75, PR-AUC 0.63 vs 0.58). Cancellation depends on non-linear interactions, e.g. long lead time **and** non-refundable deposit.

## B.9 Final test-set evaluation

Each model's best configuration was refitted on the **entire** training set and evaluated **once** on the untouched 10,686-row test set. The test set was not used for any choice: preprocessing, features, hyperparameters and model selection were all fixed beforehand.

| Model (best config) | Selected | CV F1 | Test Acc | Test Prec | Test Rec | **Test F1** | Test ROC-AUC | Test PR-AUC | Train time (s) |
|---|---|---|---|---|---|---|---|---|---|
| XGBoost tuned_3 | ✅ | 0.604 | 0.707 | 0.509 | 0.715 | **0.595** | **0.789** | **0.634** | 2.8 |
| Random Forest tuned_3 | | 0.604 | 0.698 | 0.498 | 0.757 | 0.601 | 0.786 | 0.625 | 2.3 |
| Logistic Regression tuned_3 | | 0.578 | 0.658 | 0.459 | 0.763 | 0.573 | 0.745 | 0.572 | 0.7 |

- **The model generalises.** Test F1 (0.595) is within 0.01 of CV F1 (0.604), and test ROC-AUC (0.789) is even slightly higher than CV (0.785). Cross-validation gave an honest estimate.
- **Why we keep XGBoost even though Random Forest has a slightly higher test F1 (0.601):** switching models after seeing test results would turn the test set into a second validation set, and the reported score would no longer be unbiased. The difference is also within normal sampling noise, and XGBoost is better on ROC-AUC and PR-AUC.
- **Limitation: random split, not a time-based split.** The train/test split is random (stratified), so training and test bookings come from the same period. In the data, the cancellation rate rises over time (about 19% for arrivals in late 2015 and about 36% in 2017). A deployed model would always predict *future* bookings, so a time-based split (train on earlier arrivals, test on later ones) would give a more realistic, probably lower, estimate. We note this as future work.

## B.10 Confusion matrix and ROC / PR curves

Selected model (XGBoost), test set, threshold 0.5 (`figures/test_confusion_matrix.png`):

| | Predicted not cancelled | Predicted cancelled |
|---|---|---|
| **Actually not cancelled** | 5,260 (TN) | 2,216 (FP) |
| **Actually cancelled** | 914 (FN) | 2,296 (TP) |

- **Recall 71.5%:** the model catches about 7 of every 10 real cancellations.
- **Precision 50.9%:** about half of the "will cancel" warnings are correct, compared with a 30% base rate. A flagged booking is about 1.7× more likely to cancel than a random one.
- **What the errors mean for the hotel.** A *false negative* (914) is a cancellation the hotel did not see coming, which means an empty room and lost revenue. A *false positive* (2,216) is a guest flagged unnecessarily; the cost is small if the action is cheap (e.g. a reminder email or asking for a deposit). This trade-off is why we favoured recall through class weighting.
- **Decision threshold.** A booking is labelled "will cancel" when its predicted probability is at least 0.5. The threshold was not tuned. Raising it (e.g. to 0.7) would flag fewer bookings: precision goes up and recall goes down; lowering it does the opposite. The threshold could be chosen on cross-validation (never on the test set) to match the hotel's real costs of false positives and false negatives. We kept 0.5 for simplicity, and because class weighting already moved the model towards higher recall.
- **Curves** (`figures/test_roc_pr_curves.png`): XGBoost and Random Forest overlap closely (AUC 0.789 / 0.786) and both dominate Logistic Regression (0.745). On the PR curve, all models are well above the no-skill line at 0.30.

## B.11 Saved pipeline, inference and application

**Saved artifact.** `python -m src.classification final` writes `artifacts/classification/cancel_model.joblib`, which contains:
- the fitted **pipeline** (imputers + one-hot encoder + XGBoost model) as one object,
- the **cleaning parameters** learned on train (modes for MarketSegment / DistributionChannel),
- the feature list, the decision threshold (0.5), the model name and its hyperparameters.

A readable copy without the model goes to `outputs/classification/selected_model.json`. The `.joblib` file is excluded from git (as the specification requires) and is regenerated with the same command.

**Inference** (`predict.py`). A new booking is passed through the *same* `clean()` function using the saved training parameters, then through the saved pipeline. **Nothing is retrained.** Example with default inputs: probability of cancellation 53.6% → "Will cancel".

**Application.**
- CLI: `python -m src.classification predict` asks for the 20 booking fields.
- GUI: the InnSight **Classification** page (`Frontend/client/src/Classification.jsx`), backed by FastAPI endpoints in `Frontend/server/classification_api.py`:
  - `GET /api/classification/summary`: selected model, the 12-run comparison, test results, PCA/LDA table
  - `GET /api/classification/models`: the three models and how many search trials each one ran
  - `GET /api/classification/trials/{model}`: the RandomizedSearchCV trials of one model, ranked by CV F1
  - `GET /api/classification/eda`: the skewness/outlier table and the log1p check
  - `GET /api/classification/fields`: the booking form definition
  - `POST /api/classification/predict`: prediction for one booking using the saved pipeline
  - `GET /api/classification/figure/{name}`: the saved figures

The GUI only reads files that the CLI already saved (`outputs/classification/` and the `.joblib` model). It never retrains, so the numbers on the page are always the same as in this report.

## B.12 GUI walkthrough

The Classification page has these sections, from top to bottom:

1. **Selected model**: the chosen model (XGBoost tuned_3), its hyperparameters and its test metrics.
2. **Predict a booking**: a form with the 20 booking fields (dropdowns for categories). Pressing *Predict cancellation* returns the label and the probability. With the default inputs it shows *Will cancel, 53.6%*.
3. **Baseline vs tuned**: all 12 runs (3 models × 4 configs) with CV metrics, fit time and hyperparameters.
4. **Hyperparameter search (tuned_3)**: a dropdown to pick a model, then its top 10 RandomizedSearchCV trials ranked by CV F1 (20 trials for Logistic Regression, 15 for Random Forest, 25 for XGBoost). This shows that the chosen tuned_3 settings are the best trial, and how close the next trials are (for XGBoost the top two differ by only 0.0002 F1).
5. **Final test set**: the one-time test results for each model's best config.
6. **Original vs PCA vs LDA**: the dimensionality reduction comparison.
7. **Model figures**: comparison chart, confusion matrix, ROC/PR curves, PCA variance, PCA/LDA chart.
8. **Exploratory analysis**: the skewness/outlier table, the log1p check and the five EDA figures from Section B.2.4.

---

## Reproduce (from the `Frontend` folder: `cd Frontend`)
```
python -m src.classification audit                              # data check + leakage evidence (B.3)
python -m src.classification eda                                # EDA on the training set (B.2.4)
python -m src.classification train --model logistic_regression  # B.4
python -m src.classification train --model random_forest        # B.6
python -m src.classification train --model xgboost              # B.7
python -m src.classification pca_lda                            # B.5 (needs Random Forest results)
python -m src.classification final                              # B.8–B.11: compare, test once, save model
python -m src.classification predict                            # predict one booking
python -m unittest discover -s ..\tests                         # unit tests
```
GUI (two terminals, from the repo root):
```
cd Frontend\server; ..\..\.venv\Scripts\python.exe -m uvicorn main:app --port 8001 --reload
cd Frontend\client; npm install; npm run dev
```
