# Explores the training data with charts before any training

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.classification.config import OUT_DIR, TARGET, NUMERIC_FEATURES
from src.classification.data import prepare_data, to_xy
from src.classification.experiment import run_cv
from src.classification.models import logistic_regression
from src.classification.preprocess import make_pipeline

FIG_DIR = OUT_DIR / "figures"
SKEW_CHECK = ["LeadTime", "PreviousCancellations", "PreviousBookingsNotCanceled",
              "StaysInWeekNights", "TotalNights"]
COUNT_COLUMNS = ["IsRepeatedGuest", "HasCompany"]


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=130)
    plt.close(fig)


def class_balance(train):
    counts = train[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.bar(["Not canceled", "Canceled"], counts.values, color=["#4f81bd", "#c0504d"])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}\n({v / counts.sum():.1%})", ha="center", va="bottom")
    ax.set_ylim(0, counts.max() * 1.2)
    ax.set_title("Class balance (train)")
    save(fig, "eda_class_balance.png")


def cancel_rate_by_category(train):
    cols = ["DepositType", "MarketSegment", "CustomerType", "ArrivalDateMonth",
            "Meal", "DistributionChannel"]
    month_order = ["January", "February", "March", "April", "May", "June", "July",
                   "August", "September", "October", "November", "December"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.ravel(), cols):
        rate = train.groupby(col)[TARGET].agg(["mean", "size"])
        rate = rate.reindex(month_order) if col == "ArrivalDateMonth" else rate.sort_values("mean")
        ax.bar(rate.index.astype(str), rate["mean"], color="#4f81bd")
        ax.axhline(train[TARGET].mean(), color="red", ls="--", lw=1)
        ax.set_title(f"Cancel rate by {col}")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=45)
    save(fig, "eda_cancel_rate_by_category.png")


def cancel_rate_by_number(train):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    lead_bins = pd.cut(train["LeadTime"], [-1, 7, 30, 90, 180, 365, 1000],
                       labels=["0-7", "8-30", "31-90", "91-180", "181-365", "365+"])
    rate = train.groupby(lead_bins, observed=True)[TARGET].mean()
    axes[0].bar(rate.index.astype(str), rate.values, color="#4f81bd")
    axes[0].set_title("Cancel rate by LeadTime (days)")

    prev = train["PreviousCancellations"].clip(upper=3).astype(str).replace("3", "3+")
    rate = train.groupby(prev)[TARGET].mean()
    axes[1].bar(rate.index, rate.values, color="#4f81bd")
    axes[1].set_title("Cancel rate by PreviousCancellations")

    rate = train.groupby("IsRepeatedGuest")[TARGET].mean()
    axes[2].bar(["New guest", "Repeated guest"], rate.values, color="#4f81bd")
    axes[2].set_title("Cancel rate by IsRepeatedGuest")
    for ax in axes:
        ax.axhline(train[TARGET].mean(), color="red", ls="--", lw=1)
        ax.set_ylim(0, 1)
    save(fig, "eda_cancel_rate_by_number.png")


# Find outliers with the IQR rule. We count them but keep them, because they are real bookings
def skew_and_outliers(train):
    rows = []
    for col in NUMERIC_FEATURES:
        if col in COUNT_COLUMNS:
            continue
        s = train[col]
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        high = q3 + 1.5 * iqr
        n_out = int((s > high).sum()) if iqr > 0 else int((s > q3).sum())
        rows.append({"feature": col, "mean": s.mean(), "median": s.median(),
                     "max": s.max(), "skewness": s.skew(),
                     "outliers_iqr": n_out, "outliers_pct": n_out / len(s) * 100})
    table = pd.DataFrame(rows).sort_values("skewness", ascending=False)
    table.round(3).to_csv(OUT_DIR / "eda_skew_outliers.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for ax, col in zip(axes.ravel(), ["LeadTime", "TotalNights", "StaysInWeekNights",
                                      "Adults", "PreviousCancellations", "TotalGuests"]):
        ax.hist(train[col], bins=40, color="#4f81bd")
        ax.set_title(f"{col} (skew {train[col].skew():.2f})")
        ax.set_yscale("log")
    save(fig, "eda_numeric_distributions.png")

    fig, ax = plt.subplots(figsize=(10, 4))
    cols = ["LeadTime", "TotalNights", "StaysInWeekNights", "StaysInWeekendNights"]
    ax.boxplot([train[c] for c in cols], vert=False)
    ax.set_yticks(range(1, len(cols) + 1), cols)
    ax.set_title("Outliers (boxplots, train)")
    save(fig, "eda_boxplots.png")
    return table


# log1p shrinks big values. It helps Logistic Regression a little (F1 0.578 -> 0.594)
# We didn't use it, because the final model is XGBoost
def log_transform_check(train):
    X, y = to_xy(train)
    rows = []
    for name, data in [("original", X), ("log1p on skewed", X.copy())]:
        if name != "original":
            for col in SKEW_CHECK:
                data[col] = np.log1p(data[col])
        pipe = make_pipeline(logistic_regression.make_model(class_weight="balanced"), scale=True)
        s = run_cv(pipe, data, y)
        rows.append({"features": name, "cv_f1": s["cv_f1"], "cv_roc_auc": s["cv_roc_auc"]})
    table = pd.DataFrame(rows)
    table.round(4).to_csv(OUT_DIR / "eda_log_transform_check.csv", index=False)
    return table


def run_eda():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train, _test, _ = prepare_data(verbose=False)
    print(f"EDA on the training set only: {len(train):,} rows")
    class_balance(train)
    cancel_rate_by_category(train)
    cancel_rate_by_number(train)
    skew = skew_and_outliers(train)
    print("\nSkewness and outliers (IQR rule):")
    print(skew.round(2).to_string(index=False))
    check = log_transform_check(train)
    print("\nLogistic Regression with and without log1p on skewed features:")
    print(check.round(4).to_string(index=False))
    print(f"\nsaved figures to {FIG_DIR}")
