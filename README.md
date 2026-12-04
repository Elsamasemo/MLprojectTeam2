# CSE382 Machine Learning Project: City Hotel (H2)

Repository: https://github.com/Elsamasemo/MLprojectTeam2
Milestone 1 code version (commit SHA): 858176301413829b987b341dc2e333ac072e13c7



## Status
Milestone 1: data preparation and baseline experiments.
## Classification (IsCanceled) — Toqa Yehia & Sama

**Prediction point:** when the booking is first entered in the hotel system.
Leaky columns removed: ReservationStatus, ReservationStatusDate, AssignedRoomType,
BookingChanges, DaysInWaitingList, Country, ADR, RequiredCarParkingSpaces, TotalOfSpecialRequests.

### Setup
```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Run (from the repo root)
```
python -m src.classification audit                              # data check + leakage evidence
python -m src.classification eda                                # plots, skewness, outliers (train only)
python -m src.classification train --model logistic_regression  # Toqa
python -m src.classification train --model random_forest        # Sama
python -m src.classification train --model xgboost              # Sama
python -m src.classification pca_lda                            # PCA / LDA comparison
python -m src.classification final                              # compare, test once, save model
python -m src.classification predict                            # predict one booking
python -m unittest discover tests                               # run the tests
```
Results: `outputs/classification/`. Saved model: `artifacts/classification/` (not in git; regenerate with `final`).

**Selected model:** XGBoost (tuned_3), CV F1 0.604, test F1 0.595, test ROC-AUC 0.789.
