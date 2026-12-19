from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.model_selection import GroupKFold


OUT_DIR = Path(r"C:\Users\user\ML\MLprojectTeam2\data\cleaned")

VARIANT = "combined_best_features"
EXPERIMENT = "keep_all"

TARGET_TRANSFORM = "sqrt"            # "none" | "sqrt" | "log1p"
MIN_CATEGORY_COUNT = 100

NON_FEATURES = ["ADR", "RowID", "GroupID", "SampleWeight"]
LEAKY = ["ReservationStatus", "ReservationStatusDate"]
#defualt tuning settings
DEFAULTS={"alpha":None, "min_count":MIN_CATEGORY_COUNT, "target":"sqrt","use_ft":True,"pca":None}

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
#function transforms before and after the model
FEATURE_FUNCS = {"log1p": np.log1p, "sqrt": np.sqrt}
TARGET_FUNCS = {
    "none": (lambda y: y, lambda p: p),
    "sqrt": (np.sqrt, lambda p: np.square(np.clip(p, 0, None))),
    "log1p": (np.log1p, np.expm1),
}


def load_data(variant, experiment):
    train=pd.read_pickle(OUT_DIR / f"{variant}_{experiment}.pkl")
    val=pd.read_pickle(OUT_DIR / f"{variant}_validation_original.pkl")
    return train,val



def filter_train(train):
    filteredtrain=train.loc[train["ADR"]>0]
    print((~(train["ADR"]>0)).sum())
    return filteredtrain



def split_xy(df):
    y=df["ADR"].astype(float)
    x=df.drop(columns=LEAKY+NON_FEATURES,errors="ignore")
    weights=df["SampleWeights"] if "sampleWeights" in df.columns else None
    for col in x.columns:#turn all non-numeric columns into strings, so they can be one-hot encoded
      if not pd.api.types.is_numeric_dtype(x[col]):
        x[col]=x[col].astype(str)
    return x,y,weights

  

def prepare_data(Variant=VARIANT, Experiment=EXPERIMENT):
    train,val=load_data(Variant, Experiment)
    if "GroupID" not in train.columns:
        raise ValueError("GroupID is missing: use the keep_all experiment for tuning.")
    
    train=filter_train(train)
    X_tr, y_tr, w_tr = split_xy(train)
    X_va, y_va, _ = split_xy(val)
    groupNUMS=train["GroupID"].to_numpy()
    #make sure that no training row is identical to a validation row, to avoid data leakage
    dup = (X_tr.merge(X_va.drop_duplicates().assign(_dup=True),# we remove from validation
                      how="left", on=list(X_tr.columns))["_dup"]
           .eq(True).to_numpy())
     #adding a dup column to vali to compare it with train so we rempve them and no leakage happens
    keep = ~dup
    print(f"Training rows removed (identical to a validation row): {int(dup.sum())}")

    X_tr, y_tr = X_tr[keep], y_tr[keep]
    w_tr = w_tr[keep] if w_tr is not None else None
    return X_tr, y_tr, w_tr,groupNUMS[keep], X_va, y_va

def column_roles(X_train):
    numeric =X_train.select_dtypes(include="number").columns.tolist()
    categorical=[col for col in X_train.columns if col not in numeric]
    binary=[c for c in numeric if set(X_train[c].dropna().unique()) <= {0, 1}]
    continous=[c for c in numeric if c not in binary]
    chosen={}
    for col in continous:
      if col in FEATURE_TRANSFORMS:
        chosen[col]=FEATURE_TRANSFORMS[col]
      else:
        chosen[col]="none"
    return chosen, binary, categorical

def make_model(alpha):
    return LinearRegression() if alpha is None else Ridge(alpha=alpha)


def build_pipeline(X_train, model,s):

    chosen, binary, categorical = column_roles(X_train)
    groups = {"log1p": [], "sqrt": [], "none": []}
    for col, t in chosen.items():
        groups[t if s["use_ft"] else "none"].append(col)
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
    prep = ColumnTransformer(transformers, sparse_threshold=0 if s["pca"] else 0.3)

    steps = [("prep", prep)]
    if s["pca"]:
        steps.append(("pca", PCA(n_components=s["pca"], random_state=42)))                                       #num of components to keep or perectent of varients
    steps.append(("model", model))
    return Pipeline(steps)

def evaluate(y_true, pred):
    mae = mean_absolute_error(y_true, pred)
    rmse = np.sqrt(mean_squared_error(y_true, pred))
    r2 = r2_score(y_true, pred)
    return {"RMSE": rmse, "MAE": mae, "R2": r2}
  


def fit_and_evaluate(X_tr, y_tr, w_tr, X_va, y_va, model,s):
    forward, inverse = TARGET_FUNCS[s["target"]]
    pipe = build_pipeline(X_tr, model,s)
    #   fit on forward(y_tr)  (e.g. sqrt(y_tr) if TARGET_TRANSFORM=="sqrt"), then predict, then inverse (e.g. square the predictions)
    pipe.fit(X_tr,forward(y_tr),model__sample_weight=w_tr)
    pred = np.clip(inverse(pipe.predict(X_va)),0,None) #, then clip at 0 cause log doesnt clip
    return pipe, evaluate(y_va, pred)

#spliting , cross validation and running the tunes
def make_splits(X_tr, y_tr, groups, n_splits=5):#groups group id for everu training row
    splits =list(GroupKFold(n_splits=n_splits).split(X_tr, y_tr,groups))
    for i, (tr_i, va_i) in enumerate(splits, 1):#loops over splits
        if set(groups[tr_i]) & set(groups[va_i]): #id is in both training and validation
            raise ValueError(f"Group overlap detected in fold {i}")
        print(f"Fold {i}: train={len(tr_i)}, held-out={len(va_i)}")
    return splits

def cv_config(name, s, X, y, w, splits):
    maes, rmses, r2s = [], [], []
    for tr_i, va_i in splits:
        w_fold = w.iloc[tr_i] if w is not None else None # if sample weights exist
        _, m = fit_and_evaluate(X.iloc[tr_i], y.iloc[tr_i], w_fold, #by poistion
                                X.iloc[va_i], y.iloc[va_i], make_model(s["alpha"]), s)
        maes.append(m["MAE"]); rmses.append(m["RMSE"]); r2s.append(m["R2"])
    return {"Configuration": name, **s,
            "CV_MAE": np.mean(maes), "CV_MAE_STD": np.std(maes),
            "CV_RMSE": np.mean(rmses), "CV_R2": np.mean(r2s)}


def run_tuning(title, configurations, base, csv_name):
    """configurations: {name: {settings that change}}. base: the settings everything else uses."""
    print("\n" + "=" * 70)
    print(title)
    print("Base settings:", base)
    print("=" * 70)

    X, y, w, groups, _, _ = prepare_data()
    splits = make_splits(X, y, groups)#folds

    rows = []
    for name, changes in configurations.items():
        s = {**base, **changes}#merges the base setting s and the current changes for each configration
        row = cv_config(name, s, X, y, w, splits)
        rows.append(row)
        print(f"{name}: CV MAE={row['CV_MAE']:.4f} (std {row['CV_MAE_STD']:.4f})")

    results = pd.DataFrame(rows).sort_values("CV_MAE").reset_index(drop=True)
    results.to_csv(OUT_DIR / csv_name, index=False)

    print("\n" + results.round(4).to_string(index=False))
    print("\nBEST:", results.loc[0, "Configuration"], f"(CV MAE {results.loc[0, 'CV_MAE']:.4f})")
    print("Saved to:", OUT_DIR / csv_name)
    return results


def best_settings(csv_name):
    path = OUT_DIR / csv_name
    if not path.exists():
        print(f"{csv_name} not found, using default settings.")
        return dict(DEFAULTS)
    row = pd.read_csv(path).iloc[0]# reads top spot cause it is the best one
    return {
        "alpha": None if pd.isna(row["alpha"]) else float(row["alpha"]),
        "min_count": int(row["min_count"]),
        "target": str(row["target"]),
        "use_ft": str(row["use_ft"]).lower() == "true",
        "pca": None if pd.isna(row["pca"]) else float(row["pca"]),
    }





