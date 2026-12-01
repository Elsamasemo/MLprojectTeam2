"""
SKELETON of linear_regression_adr_transformed.py

Your job: replace each `pass` with your own code, one function at a time, top to bottom.
After each function, run the "CHECK" lines written under it, then move on.
The settings in section 1 are already filled in because typing them teaches nothing new.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ============================================================
# 1. SETTINGS (given)
# ============================================================

#OUT_DIR = Path("/content/cleaned")
OUT_DIR = Path(r"C:\Users\user\ML\MLprojectTeam2\data\cleaned")

VARIANT = "combined_best_features"
EXPERIMENT = "keep_all"

TARGET_TRANSFORM = "sqrt"            # "none" | "sqrt" | "log1p"
MIN_CATEGORY_COUNT = 100

NON_FEATURES = ["ADR", "RowID", "GroupID", "SampleWeight"]
LEAKY = ["ReservationStatus", "ReservationStatusDate"]

FEATURE_TRANSFORMS = {
    "LeadTime": "sqrt",
    "StaysInWeekNights": "log1p",
    "StaysInWeekendNights": "sqrt",
    "DaysInWaitingList": "log1p",
    "PreviousBookingsNotCanceled": "log1p",
    "PreviousCancellations": "sqrt",
    "BookingChanges": "sqrt",
    "TotalOfSpecialRequests": "sqrt",
    "Children": "sqrt",
    "Adults": "none",
    "TotalNights": "log1p",
    "RequiredCarParkingSpaces": "none",
}

FEATURE_FUNCS = {"log1p": np.log1p, "sqrt": np.sqrt}

# (forward, inverse) pair for the target.
TARGET_FUNCS = {
    "none": (lambda y: y, lambda p: p),
    "sqrt": (np.sqrt, lambda p: np.square(np.clip(p, 0, None))),
    "log1p": (np.log1p, np.expm1),
}


# ============================================================
# 2. LOAD AND PREPARE
# ============================================================

def load_data(variant, experiment):
    """Return (train, val) read from the saved .pkl files."""
    # TODO: your Task 1 code
    train=pd.read_pickle(OUT_DIR / f"{variant}_{experiment}.pkl")
    val=pd.read_pickle(OUT_DIR / f"{variant}_validation_original.pkl")
    return train,val
    # CHECK: train, val = load_data("base", "keep_all"); print(train.shape, val.shape)


def filter_train(train):
    """Keep only training rows with ADR > 0 and print how many were removed."""
    # TODO: your Task 2 code
    filteredtrain=train.loc[train["ADR"]>0]
    print((~(train["ADR"]>0)).sum())
    return filteredtrain
    # CHECK: prints 856 for the "base" / "keep_all" training table


def split_xy(df):
    """Return X, y, weights."""
    # TODO: your Task 3 code
    y=df["ADR"].astype(float)
    x=df.drop(columns=LEAKY+NON_FEATURES,errors="ignore")
    weights=df["SampleWeights"] if "sampleWeights" in df.columns else None
    return x,y,weights

    #   extra   = turn every non-numeric column of X into plain text with .astype(str)
    #             (loop over X.columns, check pd.api.types.is_numeric_dtype)
    for col in x.columns:
      if not pd.api.types.is_numeric_dtype(x[col]):
        x[col]=x[col].astype(str)
    # CHECK: "ADR" not in X.columns, len(X) == len(y)


# ============================================================
# 3. DECIDE WHICH TRANSFORM EACH COLUMN GETS
# ============================================================

def column_roles(X_train):
    """Return (chosen, binary, categorical)."""
    # TODO:
    #   numeric     = names of numeric columns            (select_dtypes)
    numeric =X_train.select_dtypes(include="number").columns.tolist()
    #   categorical = names of the other columns           (list comprehension)
    categorical=[col for col in X_train.columns if col not in numeric]
    #   binary      = numeric columns whose distinct values are a subset of {0, 1}
    binary=[c for c in numeric if set(X_train[c].dropna().unique()) <= {0, 1}]
    #   continuous  = numeric columns that are not binary
    continous=[c for c in numeric if c not in binary]
    #   chosen      = dict {column: "log1p" / "sqrt" / "none"}
    #                 taken from FEATURE_TRANSFORMS, or "none" if the column is not listed
    #                 (skip the automatic guessing for now)
    chosen={}
    for col in continous:
      if col in FEATURE_TRANSFORMS:
        chosen[col]=FEATURE_TRANSFORMS[col]
      else:
        chosen[col]="none"
    return chosen, binary, categorical

    # CHECK: print the three results; "Adults" should be "none", "LeadTime" "sqrt"


def transform_report(X_train, chosen):
    """Return a table: Column, Transform, Skew before, Skew after."""
    # TODO:
    #   loop over `chosen`; skew = series.skew()
    #   "after" = FEATURE_FUNCS[t](series) unless t == "none"
    #   collect one dict per column in a list, then pd.DataFrame(list)
    rows = []
    for c, t in chosen.items():
        s = X_train[c]
        after = FEATURE_FUNCS[t](s) if t != "none" else s
        rows.append({
            "Column": c,
            "Transform": t,
            "Skew before": round(s.skew(), 2),
            "Skew after": round(after.skew(), 2),
        })
    return pd.DataFrame(rows)
    # CHECK: "Skew after" is closer to 0 than "Skew before" for most rows


# ============================================================
# 4. PIPELINE
# ============================================================

def build_pipeline(X_train, model,use_feature_transforms=True):
    """Return a Pipeline: preprocessing step called "prep", then the model called "model"."""
    # TODO:
    chosen, binary, categorical = column_roles(X_train)
    #   groups = {"log1p": [], "sqrt": [], "none": []}   -> fill from `chosen`
    #   transformers = []   (each entry is (name, tool, columns))

    #     for "log1p" and "sqrt": Pipeline([FunctionTransformer(func, feature_names_out="one-to-one"),
    #                                       StandardScaler()])
    #     for "none": StandardScaler()
    #     for binary columns: "passthrough"
    #     for categorical: OneHotEncoder(drop="first", handle_unknown="infrequent_if_exist",
    #                                    min_frequency=MIN_CATEGORY_COUNT)
    #   skip any entry whose column list is empty
    #   return Pipeline([("prep", ColumnTransformer(transformers)), ("model", model)])
    # CHECK: pipe = build_pipeline(X_tr, LinearRegression()); print(pipe)
    groups = {"log1p": [], "sqrt": [], "none": []}
    for col, t in chosen.items():
        groups[t if use_feature_transforms else "none"].append(col)
    #"LeadTime": "sqrt" it runs groups["sqrt"].append("LeadTime")
    #{"log1p": ["StaysInWeekNights", ...], "sqrt": ["LeadTime", ...], "none": ["Adults", ...]}
    transformers = []

    # log1p / sqrt, then standardize (both steps are fitted on training data only).
    for t in ("log1p", "sqrt"):
        if groups[t]:
            transformers.append((
                t,
                Pipeline([
                    ("fn", FunctionTransformer(FEATURE_FUNCS[t], feature_names_out="one-to-one")),
                    ("scale", StandardScaler()),
                ]),
                groups[t],
            ))

    # Continuous columns left as they are, only standardized.
    if groups["none"]:
        transformers.append(("plain", StandardScaler(), groups["none"]))

    # 0/1 flags are left untouched so their coefficient stays easy to read.
    if binary:
        transformers.append(("flag", "passthrough", binary))

    # Categories: drop one level per column to avoid the dummy-variable trap.
    if categorical:
        transformers.append((
            "cat",
            OneHotEncoder(
                drop="first",
                handle_unknown="infrequent_if_exist",
                min_frequency=MIN_CATEGORY_COUNT,
            ),
            categorical,
        ))

    return Pipeline([
        ("prep", ColumnTransformer(transformers)),
        ("model", model),
    ])

# ============================================================
# 5. TRAIN AND EVALUATE
# ============================================================

def evaluate(y_true, pred):
    """Return a dict with RMSE, MAE and R2."""
    # TODO: your Task 5 code
    mae = mean_absolute_error(y_true, pred)
    rmse = np.sqrt(mean_squared_error(y_true, pred))
    r2 = r2_score(y_true, pred)
    return {"RMSE": rmse, "MAE": mae, "R2": r2}
    # CHECK: evaluate(y_va, baseline) has an R2 close to 0


def fit_and_evaluate(X_tr, y_tr, w_tr, X_va, y_va, model,use_feature_transforms=True):

    """Fit on training data, predict validation, return (pipe, metrics) in real ADR units."""
    # TODO:
    forward, inverse = TARGET_FUNCS[TARGET_TRANSFORM]
    pipe = build_pipeline(X_tr, model,use_feature_transforms)
    #   fit on forward(y_tr)  (pass weights as model__sample_weight only if w_tr is not None)

    pipe.fit(X_tr,forward(y_tr),model__sample_weight=w_tr)
    pred = np.clip(inverse(pipe.predict(X_va)),0,None) #, then clip at 0 cause log doesnt clip
    return pipe, evaluate(y_va, pred)
  
    # CHECK: metrics beat the "predict the mean" baseline


def top_coefficients(pipe, n=20):
    """Return the n coefficients with the largest absolute value."""
    # TODO:
    names = pipe.named_steps["prep"].get_feature_names_out()
    coefs = pipe.named_steps["model"].coef_
    #   build a DataFrame, sort by absolute value, keep the top n
    out =pd.DataFrame({"feature":names ,"coefficient":coefs})
    out["abs"] = out["coefficient"].abs()
    return out.sort_values("abs", ascending=False).head(n).drop(columns="abs")
    # CHECK: names like "sqrt__LeadTime" appear in the table

if __name__ =="__main__":
    print("main cell started")
    train, val = load_data("base", "keep_all")
    train = filter_train(train)
    X_tr, y_tr, w_tr = split_xy(train)
    X_va, y_va, _ = split_xy(val)

# Remove training rows whose inputs also appear in validation
    tr_dup = X_tr.merge(X_va.drop_duplicates().assign(_dup=True),
                    how="left", on=list(X_tr.columns))["_dup"].eq(True).to_numpy()
    X_tr, y_tr = X_tr[~tr_dup], y_tr[~tr_dup]
    w_tr = w_tr[~tr_dup] if w_tr is not None else None
    print("Training rows removed:", tr_dup.sum())

# Check: this should print 0
    print("Overlap left:", len(X_va.merge(X_tr.drop_duplicates(), how="inner")))

    baseline = np.full(len(y_va), y_tr.mean())

    pipe_no, metrics_no = fit_and_evaluate(
        X_tr, y_tr, w_tr, X_va, y_va, LinearRegression(), use_feature_transforms=False)
    pipe_yes, metrics_yes = fit_and_evaluate(
        X_tr, y_tr, w_tr, X_va, y_va, LinearRegression(), use_feature_transforms=True)

    results = pd.DataFrame([
        {"Model": "Baseline (predict the mean)", **evaluate(y_va, baseline)},
        {"Model": "Linear regression, no feature transforms", **metrics_no},
        {"Model": "Linear regression, log/sqrt transforms", **metrics_yes},
    ])
    #display(results.round(3))
    print(results.round(3).to_string(index=False))
    