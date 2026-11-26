"""
00_missing         placeholder / hidden-null counts
01_target          ADR distribution
02_numeric         one page per numeric feature  + numeric_summary.csv
03_categorical     one page per categorical feature + one csv table per feature
04_relationships   correlation heatmaps, high-correlation pairs, mutual information
05_time            seasonality / trend plots
06_interactions    median-ADR heatmaps for pairs of features
07_adr_zero        who has ADR = 0
08_duplicates      duplicate groups and ADR variation inside them
"""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # to save output plots without open window for each one
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.feature_selection import mutual_info_regression
from sklearn.model_selection import GroupShuffleSplit
import cleaning

warnings.filterwarnings("ignore") #hiding warning messages
sns.set_theme(style="whitegrid", context="notebook") #consistent visual styles of charts

# CONFIGURATION

OUT = Path(__file__).resolve().parent / "eda_output"
RANDOM_STATE = 42
TEST_SIZE = 0.15

MONTH_ORDER = [
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
]
MONTHS = {m: i for i, m in enumerate(MONTH_ORDER, start=1)}
DOW_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
NUMERIC = [
    "LeadTime", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "StaysInWeekendNights", "StaysInWeekNights", "TotalNights",
    "Adults", "Children", "Babies", "TotalGuests",
    "PreviousCancellations", "PreviousBookingsNotCanceled",
    "BookingChanges", "DaysInWaitingList",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
]
CATEGORICAL = [
    "ArrivalDateYear", "ArrivalDateMonth", "ArrivalDOW",
    "Meal", "Country", "MarketSegment", "DistributionChannel",
    "IsRepeatedGuest", "IsCanceled",
    "ReservedRoomType", "AssignedRoomType", "RoomMismatch",
    "DepositType", "Agent", "Company", "CustomerType",
    "ReservationStatus",
]
TEXT_PLACEHOLDERS = {"", "NULL", "NA", "N/A", "NONE", "NAN", "<NA>", "UNDEFINED"}

# HELPERS

def save(fig, folder, name):
    d = OUT / folder
    d.mkdir(parents=True, exist_ok=True) #create the folder if not exist
    fig.tight_layout() #adjust spacing (overlapping)
    fig.savefig(d / f"{name}.png", dpi=130)
    plt.close(fig)

def rotate(ax, angle=60): #for long labels
    ax.tick_params(axis="x", labelrotation=angle)
    for lab in ax.get_xticklabels():
        lab.set_ha("right")

def load_dev():
    raw = cleaning.add_group_id(cleaning.load_raw(cleaning.DATA_PATH))
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    dev_idx, _ = next(splitter.split(raw, groups=raw["GroupID"])) #data and test
    raw_dev = raw.iloc[dev_idx].copy() #make (copy) with int selection, not with original
    return raw_dev, light_prep(raw_dev)

def light_prep(raw):
    df = raw.copy()
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype("string").str.strip() #trim for non-numeric

    for col, bad in cleaning.PLACEHOLDERS.items(): #for each value
        mask = df[col].str.upper().isin(bad)
        df[col] = df[col].mask(mask)
    df["Children"] = pd.to_numeric(df["Children"], errors="coerce") #childern column is originally string, if values are missing treat them as null
    month_num = df["ArrivalDateMonth"].map(MONTHS)
    df["ArrivalDate"] = pd.to_datetime(dict(
        year=df["ArrivalDateYear"], month=month_num, day=df["ArrivalDateDayOfMonth"]
    )) #create full date
    df["ArrivalDOW"] = df["ArrivalDate"].dt.day_name()
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["TotalGuests"] = df["Adults"] + df["Children"].fillna(0) + df["Babies"]
    df["RoomMismatch"] = (df["ReservedRoomType"] != df["AssignedRoomType"]).astype(int)
    return df

# 00. MISSING / HIDDEN NULLS

def plot_missing(raw_dev):
    rows = []
    for c in raw_dev.columns:
        if c in ("RowID", "GroupID"):
            continue
        v = raw_dev[c].astype(str).str.strip().str.upper()
        rows.append({
            "Column": c,
            "Placeholders": int(v.isin(TEXT_PLACEHOLDERS).sum()),
        }) #count missing values
    t = pd.DataFrame(rows)
    t["Pct"] = t["Placeholders"] / len(raw_dev) * 100 #statistic about missing
    t = t[t["Placeholders"] > 0].sort_values("Placeholders", ascending=False)
    OUT.joinpath("00_missing").mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "00_missing" / "placeholder_counts.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=t, y="Column", x="Pct", ax=ax, color="tab:red")
    ax.set_title("Hidden nulls / placeholders (NULL, NA, Undefined, blank) - % of rows")
    save(fig, "00_missing", "placeholders")

# 01. TARGET

def plot_target(df):
    y = df["ADR"].astype(float)
    clip = y.quantile(0.995) #to limit showing figure on hist
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    sns.histplot(y[y <= clip], bins=60, kde=True, ax=axes[0, 0])
    axes[0, 0].set_title(f"ADR (<= 99.5th pct = {clip:.0f}), skew={y.skew():.2f}")
    sns.histplot(np.log1p(y[y >= 0]), bins=60, kde=True, ax=axes[0, 1]) #take log to see skewness clearly
    axes[0, 1].set_title(f"log1p(ADR), skew={np.log1p(y[y >= 0]).skew():.2f}")
    sns.boxplot(x=y, ax=axes[0, 2], fliersize=2)
    axes[0, 2].set_title("ADR boxplot (all rows, extreme values visible)")
    sns.ecdfplot(y[y <= clip], ax=axes[1, 0]) #ecdf
    axes[1, 0].set_title("ADR ECDF")
    stats.probplot(y[y <= clip], dist="norm", plot=axes[1, 1]) #check normal dist
    axes[1, 1].set_title("Q-Q plot vs normal (<= 99.5th pct)")
    cats = pd.Series({
        "ADR < 0": int((y < 0).sum()),
        "ADR = 0": int((y == 0).sum()),
        "0 < ADR <= 400": int(((y > 0) & (y <= 400)).sum()),
        "ADR > 400": int((y > 400).sum()),
    })
    sns.barplot(x=cats.index, y=cats.values, ax=axes[1, 2])
    axes[1, 2].set_yscale("log")
    axes[1, 2].set_title("ADR groups (log count)")
    for i, v in enumerate(cats.values):
        axes[1, 2].text(i, max(v, 1), str(v), ha="center", va="bottom")
    save(fig, "01_target", "adr_distribution")
    q = y.quantile([0, .01, .05, .25, .5, .75, .9, .95, .99, .995, 1]).to_frame("ADR")
    q.to_csv(OUT / "01_target" / "adr_quantiles.csv")

# 02. NUMERIC FEATURES

def make_bins(x, max_levels=12): #check no of unique
    if x.nunique() <= max_levels:
        lab = x.round(2)
        order = [str(v) for v in sorted(lab.unique())]
        return lab.astype(str), order
    q = pd.qcut(x, 10, duplicates="drop")
    return q.astype(str), [str(c) for c in q.cat.categories]

def plot_numeric(df, col): #make plots and statistics
    x_all = df[col].astype(float)
    ok = x_all.notna()
    x, y = x_all[ok], df.loc[ok, "ADR"].astype(float)
    ylim = y.quantile(0.995)
    skew = x.skew()
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    # A. histogram + KDE
    try:
        sns.histplot(x, bins=50, kde=True, ax=axes[0, 0])
    except Exception:
        sns.histplot(x, bins=50, ax=axes[0, 0])
    axes[0, 0].set_title(f"{col}: histogram + KDE (skew={skew:.2f})")
    # B. boxplot
    sns.boxplot(x=x, ax=axes[0, 1], fliersize=2)
    axes[0, 1].set_title(f"{col}: boxplot")
    # C. transformed version
    if x.min() >= 0:
        sk_log, sk_sqrt = np.log1p(x).skew(), np.sqrt(x).skew()
        sns.histplot(np.log1p(x), bins=50, ax=axes[0, 2])
        axes[0, 2].set_title(f"log1p({col}): skew={sk_log:.2f}  (sqrt skew={sk_sqrt:.2f})")
    else:
        sk_log = sk_sqrt = np.nan
        axes[0, 2].axis("off")
    # D. relation with ADR
    axes[1, 0].hexbin(x, y.clip(upper=ylim), gridsize=40, bins="log", cmap="viridis", mincnt=1)
    axes[1, 0].set_xlabel(col)
    axes[1, 0].set_ylabel("ADR (clipped at 99.5th pct)")
    axes[1, 0].set_title(
        f"ADR vs {col} (pearson={x.corr(y):.2f}, spearman={x.corr(y, method='spearman'):.2f})"
    ) #corelations
    # E. ADR per value / per decile
    lab, order = make_bins(x)
    sns.boxplot(x=lab, y=y, order=order, showfliers=False, ax=axes[1, 1])
    axes[1, 1].set_title(f"ADR by {col} (value or decile)")
    rotate(axes[1, 1], 45)
    # F. value counts or ECDF
    if x.nunique() <= 20:
        vc = x.value_counts().sort_index()
        sns.barplot(x=[str(v) for v in vc.index], y=vc.values, ax=axes[1, 2], color="tab:blue")
        axes[1, 2].set_yscale("log")
        axes[1, 2].set_title(f"{col}: value counts (log scale)")
    else:
        sns.ecdfplot(x, ax=axes[1, 2])
        axes[1, 2].set_title(f"{col}: ECDF")
    save(fig, "02_numeric", col)
    q1, q3 = x.quantile(.25), x.quantile(.75)
    iqr = q3 - q1
    outliers = ((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).mean() * 100
    return {
        "Feature": col, "Unique": x.nunique(), "Missing": int((~ok).sum()),
        "Pct_Zero": (x == 0).mean() * 100,
        "Mean": x.mean(), "Median": x.median(), "Std": x.std(),
        "Min": x.min(), "P99": x.quantile(.99), "Max": x.max(),
        "Skew": skew, "Kurtosis": x.kurt(),
        "Skew_log1p": sk_log, "Skew_sqrt": sk_sqrt,
        "Pct_IQR_Outliers": outliers,
        "Pearson_ADR": x.corr(y), "Spearman_ADR": x.corr(y, method="spearman"),
    }

# 03. CATEGORICAL FEATURES

def plot_categorical(df, col, top_n=25):
    tmp = pd.DataFrame({
        "cat": df[col].astype("string").fillna("MISSING").astype(str),
        "ADR": df["ADR"].astype(float),
    })
    tmp["zero"] = tmp["ADR"].eq(0)
    g = tmp.groupby("cat").agg(
        Count=("ADR", "size"), Mean_ADR=("ADR", "mean"),
        Median_ADR=("ADR", "median"), Std_ADR=("ADR", "std"),
        Pct_ADR_zero=("zero", "mean"),
    )
    g["Pct_ADR_zero"] *= 100
    g["Pct"] = g["Count"] / len(tmp) * 100
    g = g.sort_values("Count", ascending=False)
    g["Cum_Pct"] = g["Pct"].cumsum()
    (OUT / "03_categorical").mkdir(parents=True, exist_ok=True)
    g.to_csv(OUT / "03_categorical" / f"{col}_table.csv")
    top = list(g.head(top_n).index)
    fig, axes = plt.subplots(2, 2, figsize=(19, 11))
    # A. frequency of top categories
    sns.barplot(x=top, y=g.loc[top, "Pct"].values, ax=axes[0, 0], color="tab:blue")
    axes[0, 0].set_title(f"{col}: % of rows per category (top {len(top)} of {len(g)})")
    axes[0, 0].set_ylabel("% of rows")
    rotate(axes[0, 0])
    # B. ADR distribution per category
    sub = tmp[tmp["cat"].isin(top)]
    order = list(sub.groupby("cat")["ADR"].median().sort_values().index)
    sns.boxplot(data=sub, x="cat", y="ADR", order=order, showfliers=False, ax=axes[0, 1])
    axes[0, 1].set_title(f"{col}: ADR by category (ordered by median)")
    rotate(axes[0, 1])
    # C. mean ADR vs frequency, with 95% interval of the mean
    ax = axes[1, 0]
    err = (1.96 * g["Std_ADR"].fillna(0) / np.sqrt(g["Count"])).values
    ax.errorbar(g["Count"], g["Mean_ADR"], yerr=err, fmt="o", alpha=0.5, ms=4)
    ax.set_xscale("log")
    ax.set_xlabel("category frequency (log)")
    ax.set_ylabel("mean ADR")
    ax.set_title(f"{col}: mean ADR vs frequency (bars = 95% CI of the mean)")
    label_idx = set(g.head(12).index) | set(g[g["Count"] >= 30].nlargest(4, "Mean_ADR").index) \
        | set(g[g["Count"] >= 30].nsmallest(4, "Mean_ADR").index)
    for idx in label_idx:
        ax.annotate(str(idx), (g.loc[idx, "Count"], g.loc[idx, "Mean_ADR"]), fontsize=8)
    # D. Pareto: how many categories cover the data
    axes[1, 1].plot(range(1, len(g) + 1), g["Cum_Pct"].values, marker=".")
    axes[1, 1].set_xlabel("number of categories (most frequent first)")
    axes[1, 1].set_ylabel("cumulative % of rows")
    axes[1, 1].set_title(f"{col}: cumulative coverage (unique = {len(g)})")
    save(fig, "03_categorical", col)

# 04. RELATIONSHIPS

def plot_correlations(df):
    cols = NUMERIC + ["IsRepeatedGuest", "IsCanceled", "ADR"]
    data = df[cols].astype(float)
    fig, axes = plt.subplots(1, 2, figsize=(26, 11))
    for ax, method in zip(axes, ["pearson", "spearman"]):
        c = data.corr(method=method)
        mask = np.triu(np.ones_like(c, dtype=bool), k=1)
        sns.heatmap(c, mask=mask, annot=True, fmt=".2f", annot_kws={"size": 7},
                    cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax, cbar=False)
        ax.set_title(f"{method.capitalize()} correlation")
    save(fig, "04_relationships", "correlation_heatmaps")
    c = data.corr().abs()
    pairs = c.where(np.triu(np.ones(c.shape, dtype=bool), k=1)).stack()
    pairs = pairs[pairs > 0.5].sort_values(ascending=False).rename("abs_pearson")
    pairs.to_csv(OUT / "04_relationships" / "highly_correlated_pairs.csv")
    # Correlation of every feature with ADR, sorted
    rel = pd.DataFrame({
        "Pearson": data.corr()["ADR"], "Spearman": data.corr(method="spearman")["ADR"],
    }).drop("ADR").sort_values("Spearman")
    fig, ax = plt.subplots(figsize=(9, 8))
    rel.plot.barh(ax=ax)
    ax.set_title("Correlation with ADR")
    save(fig, "04_relationships", "correlation_with_adr")

def plot_mutual_information(df, sample=30000):
    use = NUMERIC + CATEGORICAL
    use = [c for c in use if c != "ReservationStatus"]  # post-outcome
    d = df.sample(min(sample, len(df)), random_state=RANDOM_STATE)
    X = pd.DataFrame(index=d.index)
    discrete = []
    for c in use:
        if c in CATEGORICAL:
            X[c] = pd.factorize(d[c].astype("string").fillna("MISSING"))[0]
            discrete.append(True)
        else:
            X[c] = d[c].fillna(0).astype(float)
            discrete.append(False)
    mi = mutual_info_regression(
        X, d["ADR"].astype(float), discrete_features=np.array(discrete),
        random_state=RANDOM_STATE,
    )
    mi = pd.Series(mi, index=use).sort_values()
    mi.to_csv(OUT / "04_relationships" / "mutual_information.csv", header=["MI"])
    fig, ax = plt.subplots(figsize=(9, 9))
    mi.plot.barh(ax=ax)
    ax.set_title("Mutual information with ADR (screening only;\n"
                 "high-cardinality columns such as Agent/Company/Country are inflated)")
    save(fig, "04_relationships", "mutual_information")

# 05. TIME / SEASONALITY

def plot_time(df):
    fig, axes = plt.subplots(2, 3, figsize=(20, 10))
    per = df.groupby(df["ArrivalDate"].dt.to_period("M"))["ADR"].agg(["mean", "median", "count"])
    per.index = per.index.to_timestamp()
    axes[0, 0].plot(per.index, per["mean"], label="mean")
    axes[0, 0].plot(per.index, per["median"], label="median")
    axes[0, 0].legend()
    axes[0, 0].set_title("ADR by arrival month over time")
    d = df.assign(Year=df["ArrivalDateYear"].astype(str))
    sns.lineplot(data=d, x="ArrivalDateWeekNumber", y="ADR", hue="Year", estimator="median",
                 errorbar=None, ax=axes[0, 1])
    axes[0, 1].set_title("Median ADR by week of year (per year)")
    sns.boxplot(data=df, x="ArrivalDOW", y="ADR", order=DOW_ORDER, showfliers=False, ax=axes[0, 2])
    axes[0, 2].set_title("ADR by arrival day of week")
    rotate(axes[0, 2], 30)
    pv = df.pivot_table(index="ArrivalDateMonth", columns="ArrivalDateYear",
                        values="ADR", aggfunc="median").reindex(MONTH_ORDER)
    sns.heatmap(pv, annot=True, fmt=".0f", cmap="viridis", ax=axes[1, 0])
    axes[1, 0].set_title("Median ADR: month x year")
    axes[1, 1].bar(per.index, per["count"], width=20)
    axes[1, 1].set_title("Number of bookings per arrival month")
    sns.lineplot(data=d, x="ArrivalDateDayOfMonth", y="ADR", hue="Year", estimator="median",
                 errorbar=None, ax=axes[1, 2])
    axes[1, 2].set_title("Median ADR by day of month")
    save(fig, "05_time", "time_patterns")
    # ADR by month, full distribution
    fig, ax = plt.subplots(figsize=(14, 6))
    sns.boxplot(data=df, x="ArrivalDateMonth", y="ADR", order=MONTH_ORDER, showfliers=False, ax=ax)
    ax.set_title("ADR by arrival month (all years)")
    rotate(ax, 30)
    save(fig, "05_time", "adr_by_month")

# 06. INTERACTIONS

def median_heatmap(df, rows, cols, name, min_count=20):
    pv = df.pivot_table(index=rows, columns=cols, values="ADR", aggfunc="median")
    cnt = df.pivot_table(index=rows, columns=cols, values="ADR", aggfunc="count")
    pv = pv.where(cnt >= min_count)
    if rows == "ArrivalDateMonth":
        pv = pv.reindex(MONTH_ORDER)
    if cols == "ArrivalDateMonth":
        pv = pv[[m for m in MONTH_ORDER if m in pv.columns]]
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * pv.shape[1] + 4), max(6, 0.5 * pv.shape[0] + 3)))
    sns.heatmap(pv, annot=True, fmt=".0f", cmap="viridis", ax=ax,
                cbar_kws={"label": "median ADR"})
    ax.set_title(f"Median ADR: {rows} x {cols} (cells with < {min_count} rows hidden)")
    save(fig, "06_interactions", name)

def plot_interactions(df):
    d = df.assign(
        AdultsC=df["Adults"].clip(upper=4),
        ChildrenC=df["Children"].clip(upper=3),
        GuestsC=df["TotalGuests"].clip(upper=6),
        NightsC=df["TotalNights"].clip(upper=10),
        LeadTimeBin=pd.cut(df["LeadTime"], [-1, 7, 30, 90, 180, 365, 1000]).astype(str),
    )
    pairs = [
        ("ReservedRoomType", "ArrivalDateMonth"),
        ("MarketSegment", "ArrivalDateMonth"),
        ("ReservedRoomType", "MarketSegment"),
        ("ReservedRoomType", "GuestsC"),
        ("AdultsC", "ChildrenC"),
        ("DepositType", "CustomerType"),
        ("ReservedRoomType", "NightsC"),
        ("MarketSegment", "LeadTimeBin"),
    ]
    for r, c in pairs:
        median_heatmap(d, r, c, f"{r}_x_{c}")

# 07. ADR = 0

def plot_adr_zero(df):
    d = df.assign(
        ADR_zero=df["ADR"].eq(0),
        ZeroNights=df["TotalNights"].eq(0).map({True: "0 nights", False: ">0 nights"}),
        IsCanceled=df["IsCanceled"].astype(str),
    )
    cols = ["MarketSegment", "ReservedRoomType", "DepositType", "CustomerType",
            "IsCanceled", "ZeroNights"]
    fig, axes = plt.subplots(2, 3, figsize=(19, 10))
    for ax, c in zip(axes.ravel(), cols):
        r = d.groupby(c)["ADR_zero"].agg(["mean", "size"])
        r["mean"] *= 100
        r = r.sort_values("mean", ascending=False)
        sns.barplot(x=r.index.astype(str), y=r["mean"].values, ax=ax, color="tab:orange")
        ax.set_title(f"% of rows with ADR = 0, by {c}")
        ax.set_ylabel("% ADR = 0")
        rotate(ax, 45)
    save(fig, "07_adr_zero", "adr_zero_rates")
    # What ADR = 0 rows look like vs the rest
    summary = d.groupby("ADR_zero")[["LeadTime", "TotalNights", "TotalGuests",
                                     "TotalOfSpecialRequests", "BookingChanges"]].mean()
    summary.to_csv(OUT / "07_adr_zero" / "adr_zero_profile.csv")

# 08. DUPLICATES

def plot_duplicates(df):
    g = df.groupby("GroupID")["ADR"].agg(Size="size", Std="std", Min="min", Max="max")
    dup = g[g["Size"] > 1].copy()
    dup["Range"] = dup["Max"] - dup["Min"]
    rows_in_dup = int(g.loc[g["Size"] > 1, "Size"].sum())
    print(f"  Rows in duplicate groups: {rows_in_dup} of {len(df)} "
          f"({rows_in_dup / len(df) * 100:.1f}%)")
    print(f"  Duplicate groups with different ADR values: {(dup['Range'] > 0).mean() * 100:.1f}%")
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    bucket = pd.cut(g["Size"], [0, 1, 2, 5, 10, 1000], labels=["1", "2", "3-5", "6-10", ">10"])
    rows_by_bucket = g.groupby(bucket)["Size"].sum()
    sns.barplot(x=rows_by_bucket.index.astype(str), y=rows_by_bucket.values, ax=axes[0])
    axes[0].set_title("Rows by size of their identical-feature group")
    sns.histplot(dup["Range"].clip(upper=dup["Range"].quantile(0.99)), bins=50, ax=axes[1])
    axes[1].set_title("ADR range inside duplicate groups (clipped at 99th pct)")
    axes[2].scatter(dup["Size"], dup["Std"], s=6, alpha=0.3)
    axes[2].set_xscale("log")
    axes[2].set_xlabel("group size")
    axes[2].set_ylabel("ADR std inside group")
    axes[2].set_title("Group size vs ADR spread")
    save(fig, "08_duplicates", "duplicate_groups")

def main():
    OUT.mkdir(exist_ok=True)
    print("Loading data and splitting off the test set...")
    raw_dev, df = load_dev()
    print(f"  EDA rows (train + validation part): {len(df)}")
    print("00 missing / placeholders");   plot_missing(raw_dev)
    print("01 target");                    plot_target(df)
    print("02 numeric features")
    summary = []
    for c in NUMERIC:
        print("  ", c)
        summary.append(plot_numeric(df, c))
    pd.DataFrame(summary).to_csv(OUT / "02_numeric" / "numeric_summary.csv", index=False)
    print("03 categorical features")
    for c in CATEGORICAL:
        print("  ", c)
        plot_categorical(df, c)

    print("04 relationships")
    plot_correlations(df)
    plot_mutual_information(df)
    print("05 time");                      plot_time(df)
    print("06 interactions");              plot_interactions(df)
    print("07 ADR = 0");                   plot_adr_zero(df)
    print("08 duplicates");                plot_duplicates(df)
    print(f"\nDone. Open the folder: {OUT}")

if __name__ == "__main__":
    main()