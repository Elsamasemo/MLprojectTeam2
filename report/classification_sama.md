# Task B – Classification (IsCanceled): Tree Models, Model Selection, Test Evaluation, Deployment

*Author: Sama. Code: `src/classification/models/random_forest.py`, `models/xgboost_model.py`, `final.py`, `predict.py`, `frontend/classification_api.py`, `frontend/src/Classification.jsx`.*

All experiments use the same protocol as Logistic Regression (Section B.4):
- the same cleaned training set (42,620 rows, 21 features, see B.2),
- the same 5 stratified folds (seed 42),
- the same metrics,
- **F1 as the selection metric.**

Tree models use the same preprocessing pipeline **without** scaling, because threshold splits do not depend on feature scale.

---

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

## B.10 Confusion matrix and ROC / PR curves

Selected model (XGBoost), test set, threshold 0.5 (`figures/test_confusion_matrix.png`):

| | Predicted not cancelled | Predicted cancelled |
|---|---|---|
| **Actually not cancelled** | 5,260 (TN) | 2,216 (FP) |
| **Actually cancelled** | 914 (FN) | 2,296 (TP) |

- **Recall 71.5%:** the model catches about 7 of every 10 real cancellations.
- **Precision 50.9%:** about half of the "will cancel" warnings are correct, compared with a 30% base rate. A flagged booking is about 1.7× more likely to cancel than a random one.
- **What the errors mean for the hotel.** A *false negative* (914) is a cancellation the hotel did not see coming, which means an empty room and lost revenue. A *false positive* (2,216) is a guest flagged unnecessarily; the cost is small if the action is cheap (e.g. a reminder email or asking for a deposit). This trade-off is why we favoured recall through class weighting.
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
- GUI: the InnSight **Classification** page (`frontend/src/Classification.jsx`), backed by FastAPI endpoints in `frontend/classification_api.py`:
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




### Reproduce
```
python -m src.classification train --model random_forest
python -m src.classification train --model xgboost
python -m src.classification final
python -m src.classification predict
```
GUI (two terminals, from the repo root):
```
cd frontend; ..\.venv\Scripts\python.exe -m uvicorn main:app --port 8001 --reload
cd frontend; npm install; npm run dev
```