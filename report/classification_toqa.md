# Task B – Classification (IsCanceled): Data, Preprocessing, Logistic Regression, PCA/LDA

*Author: Toqa Yehia. Code: `src/classification/` (config, data, audit, preprocess, experiment, models/logistic_regression, dimred).*

---

## B.1 Prediction point

We predict cancellation **at the moment a booking is first entered into the hotel's Property Management System (PMS)**. A model used at that moment can only see information the hotel has when the booking is created. Every feature below was checked against this rule; anything filled in or updated later in the booking's life (up to check-in or cancellation) was removed.

## B.2 Data preparation

### B.2.1 Order of operations
1. Load `H2.csv` (79,330 rows × 31 columns) and verify all 31 source columns are present. The `NULL`/`NA` text is kept as text at load time so nothing is silently converted.
2. **Remove exact duplicate rows**: 25,902 removed, leaving 53,428. This happens *before* splitting; otherwise the same booking could appear in both train and test, inflating test scores.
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
- The test set is used **once**, after the final model is chosen (B.5, by Sama).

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

Each file holds the whole pipeline, so the scaler, encoder and PCA/LDA learned on train are applied to new data in the same way. Like the main model, these files are not in git and are regenerated with the command below.

---

### Reproduce
```
python -m src.classification audit
python -m src.classification eda
python -m src.classification train --model logistic_regression
python -m src.classification pca_lda      # after Random Forest results exist
```
