# Classification (IsCanceled) — Review & 2-Day Study Guide
*For Sama & Toqa. Based on: CSE382 project description, H2.csv, repo `Elsamasemo/MLprojectTeam2` (main @ 61692f9).*

---

## 0. The verdict in one paragraph

**Your structure is not too complicated. It is good, and you should not restructure it.** It covers every classification requirement in the spec, and each file does one job. The structure feels heavy because there are 10 files and you haven't traced how they connect. Section 2 shows that connection. With 3 days to submission and the discussion on 18–24 Dec, rewriting would only add risk. Spend the time on **understanding**, plus the handful of small fixes in Section 5.

---

## 1. What the spec requires vs what you have

| Spec requirement (Section 8, 9, 11, 12, 16) | Your repo | Status |
|---|---|---|
| Target `IsCanceled`, binary | `config.TARGET` | ✅ |
| Define a prediction point | "when the booking is first entered in the PMS" | ✅ |
| Features consistent with the prediction point | 9 leaky/borderline columns dropped | ✅ (strong) |
| ≥3 models, baseline + tuned each | LR, RF, XGBoost × (baseline, tuned_1, tuned_2, tuned_3) | ✅ |
| ≥1 ensemble/boosting | RF + XGBoost | ✅ |
| Accuracy, Precision, Recall, F1, Confusion matrix, ROC-AUC/PR-AUC | all in `experiment.SCORING` + `final.py` | ✅ |
| Cross-validation results | 5-fold stratified CV | ✅ |
| Final test-set performance, test used once | `final.py` | ✅ |
| Search space + optimisation metric documented | model files + reports | ✅ |
| PCA: explained variance, justify #components | 95% → 24 of 83 components | ✅ |
| PCA vs no-PCA for ≥2 supervised models | LR and RF | ✅ |
| LDA, original vs PCA vs LDA for ≥1 classifier | LR | ✅ |
| Transforms inside the pipeline | `make_pipeline(extra_steps=…)` | ✅ |
| Saved artifacts, inference loads them | `cancel_model.joblib`, `predict.py` | ✅ |
| Training time recorded | `fit_time_s`, `train_time_s` | ✅ |
| Leakage audit section | report B.3 + `audit.py` | ✅ |
| Reproducible / fixed seeds | `SEED = 42` everywhere | ✅ |
| Tests | `tests/test_classification_data.py` (12 tests) | ✅ bonus |

You are not missing any requirement. What's left is polish and preparing for the discussion.

---

## 2. How the code flows (learn this map first)

Everything starts from `python -m src.classification <command>`, which runs `__main__.py`. It reads the command and calls the right module.

```
                      config.py   (all constants: paths, SEED, feature lists, leakage lists)
                          │
H2.csv ──► data.py ───────┴─────────────────────────────────────────────┐
           load_raw → remove_exact_duplicates → split_train_test(80/20)  │
           → clean(train, learn modes) → clean(test, reuse modes)        │
                          │                                              │
            ┌─────────────┼──────────────┬──────────────┬───────────────┤
            ▼             ▼              ▼              ▼               ▼
        audit.py       eda.py      experiment.py    dimred.py        final.py
     (leakage        (plots on    (CV + Randomized  (PCA/LDA        (pick best by CV F1,
      evidence)      train only)   SearchCV per      comparison)     refit on all train,
                                   model)                            test ONCE, save .joblib)
                                      │                                  │
                         preprocess.py (ColumnTransformer:               ▼
                         impute → scale → one-hot) + models/*.py      predict.py / frontend
                         (make_model, CONFIGS, SEARCH_SPACE)          (load .joblib, no retraining)
```

**Order you run things in:** `audit` → `eda` → `train --model …` (×3) → `pca_lda` → `final` → `predict`.

### What each file does (one sentence each — memorise these)

| File | Lines | One-sentence job |
|---|---|---|
| `config.py` | 68 | Every constant in one place: paths, seed, test size, which columns are leaky, which are features. |
| `data.py` | 95 | Load → dedupe → split → clean. Cleaning learns values (modes) from train only and reuses them on test. |
| `preprocess.py` | 35 | Builds the sklearn Pipeline: numeric = median-impute + scale, categorical = mode-impute + one-hot. |
| `models/*.py` | ~30 each | For each model: how to build it, the baseline/tuned_1/tuned_2 configs, and the random-search space. |
| `experiment.py` | 86 | Runs 5-fold CV for each config, then RandomizedSearchCV for tuned_3, and saves the results CSVs. |
| `audit.py` | 66 | Prints cancel rate per value of suspicious columns. This is your numerical *evidence* of leakage. |
| `eda.py` | 137 | Class balance, cancel-rate plots, skew/outliers, and a log1p test. Uses the train set only. |
| `dimred.py` | 118 | PCA variance curve, then original vs PCA vs LDA in CV. Saves the PCA/LDA pipelines. |
| `final.py` | 166 | Picks the winner by CV F1, refits on all train, evaluates on test once, saves the model bundle. |
| `predict.py` | 67 | Loads the bundle, runs a new booking through the same `clean()` and pipeline, and returns a probability. |

---

## 3. The data — facts you must know by heart

(Verified by running pandas on your H2.csv.)

| Fact | Value | Why it matters |
|---|---|---|
| Raw shape | 79,330 × 31 | matches spec |
| Raw cancel rate | **41.7%** | |
| Exact duplicate rows | **25,902 (32.7%)** | removed → 53,428 rows |
| Cancel rate after dedup | **30.0%** | dedup changes the class balance a lot |
| Neg/pos ratio after dedup | **2.33** | (see fix #1 below) |
| Duplicated rows' cancel rate | 61% | duplicates are mostly cancelled group bookings |
| `Non Refund` rows: raw → after dedup | **12,868 → 845** | dedup removed 93% of them |
| `Non Refund` cancel rate | 99.8% | counter-intuitive; known quirk of this dataset (60% are *Groups*) |
| Missing | Agent "NULL" 8,131; Company "NULL" 75,641; Country 24; Children 4 | |
| Text padding | `"HB       "`, `"A               "` | that's why `clean()` strips whitespace |
| Zero-guest rows | 167 raw | dropped from train only |
| Train / test | 42,742 / 10,686 → train 42,620 after zero-guest drop | |
| Cancel-rate drift over time | 19% (2015 Q4) → 36% (2017 Q2) | relevant to the random vs temporal split question |

---

## 4. Leakage: understand the WHY behind every column

The discussion will spend the most time here (the spec mentions leakage in 4 different sections). For each column, you should be able to say *when* its value becomes known.

| Column | Decision | The one-line reason you say in the discussion |
|---|---|---|
| ReservationStatus | drop (direct) | It *is* the label: Canceled/No-Show = 1, Check-Out = 0. |
| ReservationStatusDate | drop (direct) | It's the date of cancellation or checkout, so before vs after arrival reveals the answer. |
| AssignedRoomType | drop (indirect) | The room is assigned at check-in. If assigned ≠ reserved, the guest arrived (5% vs 45% cancel). |
| BookingChanges | drop (indirect) | It keeps counting until check-in or cancellation, so it's a future value at booking time. |
| DaysInWaitingList | drop | Only known once the booking leaves the waiting list; it's 0 at entry. |
| Country | drop (indirect) | Per the paper, nationality is corrected at check-in. Cancelled bookings keep the default (often PRT), so PRT = 65% cancel. Proof: adding it raises AUC 0.78 → 0.845. |
| RequiredCarParkingSpaces | drop (borderline) | Parking > 0 means 0% cancelled. It's requested near arrival, so it effectively says "the guest came". |
| TotalOfSpecialRequests | drop (borderline) | Requests can be added later in the booking's life. |
| ADR | drop (borderline) | It's recomputed over the stay, and it's also the regression target. |
| ArrivalDateYear | drop (not useful) | A deployed model only sees future years. |
| Company | → `HasCompany` | 95% missing and too many IDs, so only "is it a company booking?" is kept. |
| **DepositType** | **KEEP** | It's known at booking time. *Be ready:* Non Refund = 99.8% cancel looks like leakage. Answer: it's set when booking, not later, so it's allowed. The strange rate is a known data quirk (mostly group/TA blocks). |
| **Agent** | **KEEP** | The agent who made the booking is known at entry. |
| **PreviousCancellations / IsRepeatedGuest** | **KEEP** | These describe the customer's history *before* this booking. |

**Separation of stages (also asked):** dedup → split → learn modes on train only → scaler/encoder/PCA/LDA fitted *inside* the Pipeline, so each CV fold refits them → tuning uses CV on train only → test used once in `final.py`.

---

## 5. Things I recommend fixing (small, ordered by priority)

1. **Wrong number in Sama's report (B.7).** It says *"scale_pos_weight = 1.9 ≈ (non-cancelled / cancelled)"*. After dedup, the actual ratio is **29,792 / 12,828 ≈ 2.32**. 1.9 is the ratio for roughly a 34% cancel rate, not your 30%. An examiner who does the arithmetic will catch this.
   *Easiest fix:* change the sentence to "1.9 is a milder weight than the exact ratio (2.32); the search chose it over 1.0 and 1.5." Optionally add `2.32` to `SEARCH_SPACE` and rerun `train --model xgboost`, but **don't** rerun `final` because you've already seen test results (see Q8 below).
2. **README:** it still shows the **Milestone 1 SHA** (`858176…`). The spec requires the *submitted* commit SHA, so update it at submission time. The README also only covers classification; coordinate with the team on one top-level README that covers all three tasks and the GUI.
3. **Delete `requirments.txt`** (typo duplicate with unpinned versions). Keep `requirements.txt`.
4. **Commit messages "sama's" (×13).** The commit history gets graded, and these messages say nothing. Don't rewrite history now, but use descriptive messages from here on (e.g. "Fix scale_pos_weight explanation in report").
5. **Add 3 sentences to the report** that examiners are likely to ask about:
   - Dedup shifted the cancel rate from 41.7% to 30.0% and removed 93% of Non Refund rows (duplicates are mostly identical group bookings). Explain why you accepted this trade-off (see Q2).
   - Limitation: you used a *random* stratified split, but the cancel rate drifts from 19% to 36% over time. A *time-based* split (train on earlier arrivals, test on later ones) would be more realistic; mention it as future work.
   - The threshold is fixed at 0.5. It could be tuned on CV to trade precision against recall.
6. *(Tiny)* `dimred.py` uses `scale=True` for Random Forest while `experiment.py` uses `scale=False`. This has no effect on trees, but if asked, say "scaling doesn't change tree splits, and PCA needs scaled input".

**Do NOT:** restructure folders, rename files, add new models, or change features. All of that would invalidate your results tables a few days before submission.

---

## 6. Likely discussion questions — with answers

**Q1. What is your prediction point and why?**
When the booking is first entered in the PMS. That's when a hotel would want to know the risk (to ask for a deposit or overbook). Every feature must be known at that moment.

**Q2. Why remove duplicates? Couldn't they be real separate bookings?**
They could be: the dataset has no booking ID, so 10 identical rooms in a group look identical. We removed them because otherwise copies of the same row land in both train and test, and the model gets graded on rows it memorised, which inflates test scores. The cost is that we under-represent group bookings (93% of Non Refund rows were duplicates). That's why our cancel rate is 30%, not 42%.

**Q3. Why F1 and not accuracy?**
With 30% positives, always predicting "not cancelled" gives 70% accuracy and F1 = 0. F1 balances precision and recall on the class we care about.

**Q4. Why did class weighting matter more than any other hyperparameter?**
Without it, models minimise overall error, so they favour the majority class (recall 25–44%). Weighting makes each cancellation count more, which moves the decision boundary (recall rises to 70–77%). ROC-AUC barely changes because weighting shifts the *threshold*, not the *ranking*.

**Q5. Explain Random Forest vs XGBoost.**
RF = bagging: deep trees on bootstrap samples with random feature subsets, averaged together, which reduces **variance**. XGBoost = boosting: shallow trees built one after another, each fitting the errors of the previous ones and scaled by the learning rate, which reduces **bias**.

**Q6. RF baseline: train F1 0.98, CV F1 0.50. What does that mean?**
Overfitting: unlimited-depth trees memorise the training data. `max_depth=20` and `min_samples_leaf=2` close the gap (0.65 vs 0.60).

**Q7. Why did PCA make things worse?**
PCA keeps directions of maximum *variance*, which aren't necessarily the directions that *separate the classes*. Trees suffer more because rotated components break clean splits like `DepositType = Non Refund`.

**Q8. RF had higher test F1 (0.601) than XGBoost (0.595). Why didn't you switch?**
Picking a model by test score turns the test set into a validation set, and the reported score stops being unbiased. We fixed the criterion (best CV F1) beforehand. The gap is also within noise, and XGBoost wins on ROC-AUC/PR-AUC.

**Q9. Why does LDA have only 1 component?**
LDA gives at most (classes − 1) components, and there are 2 classes.

**Q10. How do PCA/scaler/encoder avoid leakage in CV?**
They're steps inside the sklearn `Pipeline`. `cross_validate` refits the whole pipeline on each training fold, so the validation fold never affects means, variances, categories or components.

**Q11. What happens if the GUI sends an agent ID never seen in training?**
`OneHotEncoder(handle_unknown="infrequent_if_exist")` maps it to the "infrequent" column. There's a unit test for exactly this (`test_preprocessor_handles_unseen_category`).

**Q12. Why `min_frequency=100`?**
Agent has 224 values, and many are rare. Rare categories get merged so the model doesn't learn from a handful of rows. This also keeps the matrix at 83 columns.

**Q13. Why didn't you drop outliers / why no log transform?**
Outliers are real bookings (a 629-day lead time is possible), and the same kinds of bookings will arrive at prediction time. Log1p helps LR slightly (F1 0.578 → 0.594) but doesn't change tree splits, and the deployed model is XGBoost.

**Q14. Interpret the confusion matrix.**
TN 5,260, FP 2,216, FN 914, TP 2,296. Recall 71.5% (catches 7 in 10 cancellations). Precision 50.9% (vs a 30% base rate). An FN means an empty room and lost revenue; an FP means an unnecessary reminder or deposit request, which is cheap. So recall is preferred.

**Q15. What does `tuned_3` mean, and why is its CV score slightly optimistic?**
tuned_3 is the best result of RandomizedSearchCV over N trials (20/15/25). Because it was chosen on the same folds it's scored on, its CV score is slightly optimistic. The test set (scored once) confirms it: 0.595 vs 0.604.

**Q16. Why a random split, not by date?** → see fix #5 (limitation and future work).

**Q17. How does inference avoid retraining?**
`predict.py` loads `cancel_model.joblib`, which contains the fitted pipeline plus the cleaning modes learned on train. It runs the new row through the same `clean()` function, then calls `pipeline.predict_proba`.

---

## 7. 2-day plan (both of you learn everything; the spec says anyone can be asked anything)

### Day 1 — Data, cleaning, leakage, pipeline
| Block | What | How |
|---|---|---|
| 1 h | Read the spec sections 6, 8, 9, 11, 12, 16 | Highlight every "must". |
| 1.5 h | `config.py` + `data.py` line by line | Run `python -m src.classification prepare` and match each log line to a line of code. |
| 1.5 h | `audit.py`, run `audit` | For every row in the Section 4 table, find the number in `leakage_evidence.txt`. |
| 1 h | `preprocess.py` | Draw the ColumnTransformer on paper. Explain why the imputer comes before the scaler. |
| 1 h | `eda.py`, run `eda`, look at every figure | Each person explains 2 figures to the other. |
| 30 min | Run `python -m unittest discover tests` | Read each test name and say what bug it prevents. |

### Day 2 — Models, tuning, evaluation, deployment
| Block | What | How |
|---|---|---|
| 1.5 h | `models/*.py` + `experiment.py` | For each model, explain baseline → tuned_1 → tuned_2 → tuned_3 *and why each changed the score*. |
| 1 h | `dimred.py`, `pca_lda_comparison.csv` | Explain the 95% rule and why PCA hurt performance. |
| 1 h | `final.py`, `test_results.csv`, confusion matrix | Compute precision and recall by hand from the confusion matrix. |
| 45 min | `predict.py` + GUI page | Run a prediction in both the CLI and the GUI and get the same probability. |
| 1 h | Make the small fixes from Section 5 | One descriptive commit each, under your own accounts. |
| 1.5 h | **Mock discussion** | Ask each other the questions in Section 6 *without notes*, swapping roles. |

**Rule for both days:** whenever you read a line of code, ask "if I deleted this line, what would break or leak?" If you can answer that for every line, you're ready.

Also read (lightly) the regression and clustering parts. The discussion can ask about any component, and leakage for ADR and clustering is in the same audit section of the report.
