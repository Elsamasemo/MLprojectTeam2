
import io
import json
import threading
import time
import uuid
from pathlib import Path
import re
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from math import prod
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit, KFold, RandomizedSearchCV,
                                     ShuffleSplit, cross_validate)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

app = FastAPI(title="InnSight - Hotel Analytics")
from classification_api import router as classification_router
app.include_router(classification_router)
from regression_api import router as regression_router
app.include_router(regression_router)
from xgb_api import router as xgb_router
app.include_router(xgb_router)
from cat_api import router as cat_router
app.include_router(cat_router)
from clustering_api import router as clustering_router
app.include_router(clustering_router)
HERE = Path(__file__).parent
EDA_DIR = Path(r"C:\Users\malak\Downloads\Ml proj\MLprojectTeam2\Regression\eda_output")
DATA_DIR = Path(r"C:\Users\malak\Downloads\Ml proj\MLprojectTeam2\data\cleaned")   # *_train.csv / *_test.csv variants
RAW_FILE = Path(r"C:\Users\malak\Downloads\Ml proj\MLprojectTeam2\data\H2.csv")  # optional: Path(r"C:\...\H2.csv") to show "before" in Dataset Explorer
RUNS, MODELS_DIR = HERE / "runs", HERE / "models"
RUNS.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


def _xgb(**p):
    from xgboost import XGBRegressor
    return XGBRegressor(**p)


# name -> (factory, default params, needs scaling)
REG = {
    "XGBoost": (_xgb, dict(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8,
                           colsample_bytree=0.8, random_state=42), False),
    "Random Forest": (RandomForestRegressor, dict(n_estimators=200, min_samples_leaf=1,
                                                  n_jobs=-1, random_state=42), False),
    "Linear Regression": (LinearRegression, {}, True),
    "Decision Tree": (DecisionTreeRegressor, dict(max_depth=12, min_samples_leaf=5, random_state=42), False),
    "KNN": (KNeighborsRegressor, dict(n_neighbors=7, weights="distance", n_jobs=-1), True),
    "SVR": (SVR, dict(kernel="rbf", C=10, epsilon=0.1), True),
    "MLP": (MLPRegressor, dict(hidden_layer_sizes=[64, 32], max_iter=300, early_stopping=True,
                               random_state=42), True),
}


# Search spaces for tuning (RandomizedSearchCV, scoring = neg RMSE on CV folds of the training part)
SPACES = {
    "XGBoost": dict(n_estimators=[200, 400, 800], learning_rate=[0.02, 0.05, 0.1], max_depth=[4, 6, 8, 10],
                    min_child_weight=[1, 3, 5], subsample=[0.7, 0.85, 1.0], colsample_bytree=[0.6, 0.8, 1.0],
                    reg_lambda=[0.5, 1, 3]),
    "Random Forest": dict(n_estimators=[100, 200, 400], max_depth=[None, 10, 20, 30],
                          min_samples_leaf=[1, 2, 5], max_features=[0.3, 0.5, 0.8, 1.0]),
    "Linear Regression": dict(fit_intercept=[True, False]),
    "Decision Tree": dict(max_depth=[6, 8, 12, 16, 24], min_samples_leaf=[1, 3, 5, 10, 20], min_samples_split=[2, 10, 30]),
    "KNN": dict(n_neighbors=[3, 5, 7, 11, 15, 25], weights=["uniform", "distance"], p=[1, 2]),
    "SVR": dict(C=[1, 10, 100], epsilon=[0.01, 0.1, 1.0], gamma=["scale", "auto"]),
    "MLP": dict(hidden_layer_sizes=[(64,), (64, 32), (128, 64), (128, 64, 32)], alpha=[1e-5, 1e-4, 1e-3],
                learning_rate_init=[1e-3, 3e-3]),
}


# ---------- helpers ----------
def _load(src):
    df = pd.read_csv(src)
    df.columns = [c.strip() for c in df.columns]
    return df.apply(lambda s: s.astype(int) if s.dtype == bool else s)


def _target(df, required=True):
    for c in df.columns:
        if c.lower() == "adr":
            return c
    if required:
        raise HTTPException(400, "No ADR column found")


def _paths(v):
    if not v or Path(v).name != v or v in {".", ".."}:
        raise HTTPException(400, "Invalid dataset variant")

    tr = DATA_DIR / f"{v}_train.csv"
    te = DATA_DIR / f"{v}_test.csv"

    if not tr.exists():
        raise HTTPException(404, f"{tr.name} not found in DATA_DIR")

    return tr, te


def _f(x):
    return round(float(x), 3) if pd.notna(x) else None


def _summary(df):
    cols = []
    for c in df.columns:
        s = df[c]
        d = dict(name=c, dtype=str(s.dtype), nulls=int(s.isna().sum()), unique=int(s.nunique()))
        if pd.api.types.is_numeric_dtype(s):
            d.update(min=_f(s.min()), mean=_f(s.mean()), max=_f(s.max()))
        cols.append(d)
    return dict(rows=len(df), cols=len(df.columns), duplicates=int(df.duplicated().sum()),
                columns=cols, head=json.loads(df.head(8).to_json(orient="records")))


def _pipe(X, name, params):
    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    steps = [("imp", SimpleImputer(strategy="median"))]
    if REG[name][2]:
        steps.append(("sc", StandardScaler()))
    pre = ColumnTransformer([
        ("num", Pipeline(steps), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat)])
    p = dict(params)
    if "hidden_layer_sizes" in p:
        p["hidden_layer_sizes"] = tuple(p["hidden_layer_sizes"])
    return Pipeline([("pre", pre), ("model", REG[name][0](**p))])


def _metrics(y, p):
    mse = mean_squared_error(y, p)
    return dict(MAE=mean_absolute_error(y, p), MSE=mse, RMSE=mse ** 0.5, R2=r2_score(y, p))


def _importance(pipe):
    m, names = pipe.named_steps["model"], pipe.named_steps["pre"].get_feature_names_out()
    v = getattr(m, "feature_importances_", None)
    if v is None and hasattr(m, "coef_"):
        v = np.abs(np.ravel(m.coef_))
    if v is None:
        return []
    idx = np.argsort(v)[::-1][:15]
    return [[str(names[i]).split("__", 1)[-1], float(v[i])] for i in idx]


def _schema(X):
    out = []
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]):
            out.append(dict(name=c, default=_f(X[c].median()), options=None))
        else:
            vc = X[c].dropna().astype(str).value_counts()
            out.append(dict(name=c, default=vc.index[0], options=vc.index[:50].tolist()))
    return out


def _run(rid):
    p = RUNS / f"{rid}.json"
    if not p.exists():
        raise HTTPException(404, "Run not found")
    return json.loads(p.read_text())


def _bundle(rid):
    p = MODELS_DIR / f"{rid}.joblib"
    if not p.exists():
        raise HTTPException(404, "Saved model not found")
    return joblib.load(p)


# ---------- basic ----------
@app.get("/")
def index():
    return FileResponse(HERE / "index.html")

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "project": "InnSight",
        "dataset": "City Hotel (H2)"
    }


@app.get("/api/variants")
def variants():
    if not DATA_DIR.exists():
        return {"variants": []}
    return {"variants": sorted(p.name.replace("_train.csv", "") for p in DATA_DIR.glob("*_train.csv"))}


@app.get("/api/models")
def models():
    return {k: v[1] for k, v in REG.items()}


# ---------- dataset explorer ----------
@app.get("/api/dataset")
def dataset(variant: str, part: str = "train"):
    tr, te = _paths(variant)
    path = tr if part == "train" else te
    if not path.exists():
        raise HTTPException(404, f"{path.name} not found")
    return _summary(_load(path))


@app.get("/api/raw")
def raw():
    if not RAW_FILE or not Path(RAW_FILE).exists():
        raise HTTPException(404, "RAW_FILE not set")
    return _summary(_load(RAW_FILE))

def _is_id(name, s, n):
    if re.search(r"(^|_)id$", name, re.I) or re.search(r"[a-z0-9]ID$|[a-z]Id$", name):
        return True
    return pd.api.types.is_integer_dtype(s) and n > 50 and s.nunique() > 0.9 * n


@app.get("/api/dataset/columns")
def dataset_columns(variant: str ="", part: str = "train"):
    if part not in ("train", "test", "all","raw"):
        raise HTTPException(400, "Part must be 'train' or 'test'")

    df = _part(variant, part)

    columns = []

    for col in df.columns:
        s = df[col]

        info = {
            "name": col,
            "dtype": str(s.dtype),
            "type": (
                "numeric"
                if pd.api.types.is_numeric_dtype(s)
                else "categorical"
            ),
            "missing": int(s.isna().sum()),
            "unique": int(s.nunique()),
            "is_id": _is_id(col, s, len(df))
        }

        if pd.api.types.is_numeric_dtype(s):
            info.update({
                "min": _f(s.min()),
                "max": _f(s.max())
            })
        else:
            values = s.dropna().astype(str).value_counts()

            info["values"] = [
                {
                    "value": str(value),
                    "count": int(count)
                }
                for value, count in values.items()
            ]

        columns.append(info)

    return {
        "variant": variant,
        "part": part,
        "rows": len(df),
        "columns": columns
    }



@app.get("/api/dataset/rows")
def dataset_rows(
    variant: str ="",
    part: str = "train",
    page: int = 1,
    page_size: int = 100,
    search: str = "",
    sort_by: str = "",
    sort_dir: str = "asc",
    filters: str = "{}"
):
    if part not in ("train", "test","all","raw"):
        raise HTTPException(400, "Part must be 'train' or 'test'")

    if page < 1:
        raise HTTPException(400, "Page must be at least 1")

    allowed_sizes = (25, 50, 100, 250, 500)
    if page_size not in allowed_sizes:
        raise HTTPException(
            400,
            f"Page size must be one of {allowed_sizes}"
        )

    df = _part(variant, part)

    total_before_filter = len(df)

    # Global search across all columns
    if search.strip():
        mask = df.astype(str).apply(
            lambda col: col.str.contains(
                search.strip(),
                case=False,
                na=False,
                regex=False
            )
        ).any(axis=1)

        df = df[mask]

    # Column filters
    try:
        filter_data = json.loads(filters or "{}")
    except json.JSONDecodeError:
        raise HTTPException(400, "Invalid filters JSON")

    if not isinstance(filter_data, dict):
        raise HTTPException(400, "Filters must be a JSON object")

    for column, condition in filter_data.items():

        if column not in df.columns:
            raise HTTPException(400, f"Unknown filter column: {column}")

        if not isinstance(condition, dict):
            raise HTTPException(400, f"Invalid filter for {column}")

        series = df[column]

        # Numeric range filter
        if "min" in condition or "max" in condition:
            if not pd.api.types.is_numeric_dtype(series):
                raise HTTPException(400, f"{column} is not a numeric column")
            keep = pd.Series(True, index=df.index)
            if condition.get("min") is not None:
                keep &= df[column] >= float(condition["min"])
            if condition.get("max") is not None:
                keep &= df[column] <= float(condition["max"])
            if condition.get("include_missing", False):
                keep |= df[column].isna()
            df = df[keep]

        # Categorical value filter
        if "values" in condition:
            values = condition["values"]

            if not isinstance(values, list):
                raise HTTPException(
                    400,
                    f"Values for {column} must be a list"
                )

            selected = df[column].astype(str).isin(
                [str(v) for v in values]
            )

            if condition.get("include_missing", False):
                selected |= df[column].isna()

            df = df[selected]

        # Missing-values-only filter
        elif condition.get("missing_only", False):
            df = df[df[column].isna()]

    filtered_total = len(df)

    # Sorting
    if sort_by:
        if sort_by not in df.columns:
            raise HTTPException(400, "Unknown sorting column")

        if sort_dir not in ("asc", "desc"):
            raise HTTPException(
                400,
                "sort_dir must be 'asc' or 'desc'"
            )

        df = df.sort_values(
            by=sort_by,
            ascending=(sort_dir == "asc"),
            na_position="last"
        )

    # Pagination
    total_pages = max(
        1,
        (filtered_total + page_size - 1) // page_size
    )

    page = min(page, total_pages)

    start = (page - 1) * page_size
    end = start + page_size

    rows = json.loads(
        df.iloc[start:end].to_json(orient="records")
    )

    return {
        "variant": variant,
        "part": part,
        "columns": df.columns.tolist(),
        "rows": rows,
        "total_rows": total_before_filter,
        "filtered_rows": filtered_total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "start_row": start + 1 if filtered_total else 0,
        "end_row": min(end, filtered_total)
    }


@app.get("/api/dataset/download")
def download_dataset(variant: str, part: str = "train"):
    if part not in ("train", "test"):
        raise HTTPException(400, "Part must be 'train' or 'test'")

    df = _part(variant, part)

    content = df.to_csv(index=False).encode("utf-8-sig")

    filename = f"{variant}_{part}.csv"

    return Response(
        content=content,
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"'
        }
    )

@app.get("/api/dataset/statistics")
def dataset_statistics(variant: str, part: str = "train"):
    if part not in ("train", "test"):
        raise HTTPException(400, "Part must be 'train' or 'test'")

    df = _part(variant, part)

    numeric = df.select_dtypes(include="number")
    categorical = df.select_dtypes(exclude="number")

    numeric_stats = []

    for col in numeric.columns:
        s = numeric[col]

        numeric_stats.append({
            "column": col,
            "count": int(s.count()),
            "missing": int(s.isna().sum()),
            "mean": _f(s.mean()),
            "std": _f(s.std()),
            "min": _f(s.min()),
            "q25": _f(s.quantile(.25)),
            "median": _f(s.median()),
            "q75": _f(s.quantile(.75)),
            "max": _f(s.max()),
            "unique": int(s.nunique()),
            "zeros": int((s == 0).sum())
        })

    categorical_stats = []

    for col in categorical.columns:
        s = df[col]
        counts = s.value_counts(dropna=False).head(20)

        categorical_stats.append({
            "column": col,
            "count": int(s.count()),
            "missing": int(s.isna().sum()),
            "unique": int(s.nunique()),
            "top_values": [
                {
                    "value": str(value),
                    "count": int(count),
                    "percentage": round(count / max(len(df), 1) * 100, 2)
                }
                for value, count in counts.items()
            ]
        })

    return {
        "variant": variant,
        "part": part,
        "rows": len(df),
        "columns": len(df.columns),
        "numeric_columns": numeric_stats,
        "categorical_columns": categorical_stats
    }

@app.get("/api/dataset/quality")
def dataset_quality(variant: str, part: str = "train"):
    if part not in ("train", "test"):
        raise HTTPException(400, "Part must be 'train' or 'test'")

    df = _part(variant, part)

    placeholder_values = {
        "", "?", "NA", "N/A", "NULL", "None",
        "nan", "Unknown", "unknown"
    }

    missing = []
    placeholders = []

    for col in df.columns:
        s = df[col]

        null_count = int(s.isna().sum())

        placeholder_count = 0

        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            placeholder_count = int(
                s.astype("string").str.strip().isin(placeholder_values).sum()
            )

        if null_count:
            missing.append({
                "column": col,
                "count": null_count,
                "percentage": round(null_count / len(df) * 100, 2)
            })

        if placeholder_count:
            placeholders.append({
                "column": col,
                "count": placeholder_count,
                "percentage": round(
                    placeholder_count / len(df) * 100, 2
                )
            })

    adr = _target(df, required=False)

    zero_adr = (
        int((df[adr] == 0).sum())
        if adr and pd.api.types.is_numeric_dtype(df[adr])
        else None
    )

    group_info = None

    if "GroupID" in df.columns:
        group_counts = df["GroupID"].value_counts()

        group_info = {
            "unique_groups": int(df["GroupID"].nunique()),
            "repeated_groups": int((group_counts > 1).sum()),
            "rows_in_repeated_groups": int(
                group_counts[group_counts > 1].sum()
            )
        }

    return {
        "variant": variant,
        "part": part,
        "rows": len(df),
        "missing_cells": int(df.isna().sum().sum()),
        "missing_by_column": missing,
        "placeholders_by_column": placeholders,
        "duplicate_rows": int(df.duplicated().sum()),
        "zero_adr_rows": zero_adr,
        "group_information": group_info
    }

@app.get("/api/eda/files")
def eda_files():
    print("EDA_DIR:", EDA_DIR)
    print("EDA_DIR exists:", EDA_DIR.exists())
    print(
        "EDA files:",
        [str(path) for path in EDA_DIR.rglob("*") if path.is_file()]
        if EDA_DIR.exists()
        else "Folder does not exist"
    )
    if not EDA_DIR.exists():
        return {"available": False, "files": []}

    files = []

    for path in sorted(EDA_DIR.rglob("*")):
        if path.is_file() and path.suffix.lower() in (".png", ".csv"):
            files.append({
                "name": path.name,
                "category": path.parent.name,
                "type": path.suffix.lower().replace(".", ""),
                "path": path.relative_to(EDA_DIR).as_posix()
            })

    return {
        "available": True,
        "files": files
    }


@app.get("/api/eda/file/{asset_path:path}")
def eda_file(asset_path: str):
    path = (EDA_DIR / asset_path).resolve()

    if not path.is_relative_to(EDA_DIR.resolve()):
        raise HTTPException(403, "Invalid EDA file path")

    if not path.is_file():
        raise HTTPException(404, "EDA file not found")

    if path.suffix.lower() not in (".png", ".csv"):
        raise HTTPException(400, "Unsupported EDA file type")

    return FileResponse(path)

# ---------- training ----------
def _split(tr, group, val_path, frac=0.18, seed=42):
    """Validation set = <variant>_val.csv if present, else a seeded hold-out of train
    (18% of an 85% train is about 15% overall). Group-aware when a group column is given."""
    if val_path.exists():
        return tr, _load(val_path)
    if group and group in tr.columns:
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed).split(tr, groups=tr[group]))
    else:
        a, b = next(ShuffleSplit(n_splits=1, test_size=frac, random_state=seed).split(tr))
    return tr.iloc[a], tr.iloc[b]


def _dump(rec):
    enc = lambda o: o.item() if hasattr(o, "item") else str(o)
    (RUNS / f"{rec['id']}.json").write_text(json.dumps(rec, indent=1, default=enc))


def _train(variant, model, strategy, run_type, params, drop, group, cv, n_iter, notes, test_file):
    if model not in REG:
        raise HTTPException(400, "Unknown model")
    tr_p, te_p = _paths(variant)
    val_p = DATA_DIR / f"{variant}_val.csv"
    group = group.strip()
    try:
        tr = _load(tr_p)
        t = _target(tr)
        val = up = None
        if strategy == "all":          # train on every provided file, evaluate on the uploaded CSV
            if test_file is None:
                raise HTTPException(400, "Upload a test CSV for this strategy")
            tr = pd.concat([tr] + [_load(p) for p in (val_p, te_p) if p.exists()], ignore_index=True)
            up = _load(test_file)
        else:                          # train part + validation part; test file stays untouched
            tr, val = _split(tr, group, val_p)
        dropped = [c.strip() for c in drop.split(",") if c.strip()]
        feats = [c for c in tr.columns if c not in [t, group, *dropped]]
        for name, d in (("validation", val), ("uploaded", up)):
            if d is not None and [c for c in feats if c not in d.columns]:
                raise HTTPException(400, f"{name} data is missing columns: {[c for c in feats if c not in d.columns][:8]}")
        X, y = tr[feats], tr[t]
        groups = tr[group] if group and group in tr.columns else None
        folds = max(cv, 3) if run_type == "tuned" else (cv if cv >= 2 else 0)
        cvobj = None
        if folds:
            cvobj = GroupKFold(folds) if groups is not None else KFold(folds, shuffle=True, random_state=42)
        prm = dict(REG[model][1])
        if run_type in ("custom", "tuned"):
            prm.update(json.loads(params or "{}"))
        pipe, tuning, cvres = _pipe(X, model, prm), None, None
        t0 = time.time()
        if run_type == "tuned":
            space = SPACES[model]
            n = min(n_iter, prod(len(v) for v in space.values()))
            s = RandomizedSearchCV(pipe, {f"model__{k}": v for k, v in space.items()}, n_iter=n, cv=cvobj,
                                   scoring="neg_root_mean_squared_error", random_state=42)
            s.fit(X, y, groups=groups)
            pipe = s.best_estimator_
            prm.update({k[7:]: v for k, v in s.best_params_.items()})
            tuning = dict(search_space=space, n_iter=n, metric="neg RMSE (CV)")
            cvres = dict(MAE=None, RMSE=-s.best_score_, R2=None)
        else:
            if cvobj:
                r = cross_validate(_pipe(X, model, prm), X, y, cv=cvobj, groups=groups, scoring=dict(
                    MAE="neg_mean_absolute_error", RMSE="neg_root_mean_squared_error", R2="r2"))
                cvres = dict(MAE=-r["test_MAE"].mean(), RMSE=-r["test_RMSE"].mean(), R2=r["test_R2"].mean())
            pipe.fit(X, y)
        fit_s = round(time.time() - t0, 1)
        ev = val if val is not None else up
        pred = pipe.predict(ev[feats])
        tcol = _target(ev, required=False)
        mets = _metrics(ev[tcol], pred) if tcol else None
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, f"{type(e).__name__}: {e}")

    rid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    out = ev.copy()
    out["ADR_pred"] = pred
    out.to_csv(RUNS / f"{rid}_pred.csv", index=False)
    joblib.dump(dict(pipe=pipe, features=feats, schema=_schema(X)), MODELS_DIR / f"{rid}.joblib")
    rec = dict(id=rid, time=time.strftime("%Y-%m-%d %H:%M"), variant=variant, model=model, strategy=strategy,
               run_type=run_type, params=prm, dropped=dropped, group=group, cv_folds=folds, cv=cvres,
               val=mets if val is not None else None, uploaded=mets if up is not None else None,
               final_test=None, tuning=tuning, fit_seconds=fit_s, n_train=len(tr),
               n_val=len(ev), n_features=len(feats), notes=notes, importance=_importance(pipe))
    _dump(rec)
    return json.loads((RUNS / f"{rid}.json").read_text())


JOBS = {}


@app.post("/api/train")
def train(variant: str = Form(...), model: str = Form(...), strategy: str = Form("split"),
          run_type: str = Form("baseline"), params: str = Form("{}"), drop: str = Form(""),
          group: str = Form(""), cv: int = Form(5), n_iter: int = Form(20), notes: str = Form(""),
          test_file: UploadFile | None = File(None)):
    """Starts training in a background thread and returns a job id to poll."""
    data = io.BytesIO(test_file.file.read()) if test_file else None
    jid = uuid.uuid4().hex[:8]
    JOBS[jid] = dict(status="running", t0=time.time(), label=f"{run_type} {model} on {variant}")

    def work():
        try:
            JOBS[jid]["result"] = _train(variant, model, strategy, run_type, params, drop, group, cv, n_iter, notes, data)
            JOBS[jid]["status"] = "done"
        except HTTPException as e:
            JOBS[jid].update(status="error", error=str(e.detail))
        except Exception as e:
            JOBS[jid].update(status="error", error=f"{type(e).__name__}: {e}")

    threading.Thread(target=work, daemon=True).start()
    return {"job": jid}


@app.get("/api/jobs/{jid}")
def job(jid: str):
    j = JOBS.get(jid)
    if not j:
        raise HTTPException(404, "Unknown job")
    return {**j, "elapsed": round(time.time() - j["t0"], 1)}


@app.post("/api/runs/{rid}/final_test")
def final_test(rid: str):
    """One-shot evaluation on the held-out test file. Locked after the first call."""
    rec = _run(rid)
    if rec.get("final_test"):
        raise HTTPException(400, "Final test already evaluated for this run (locked).")
    if rec["strategy"] != "split":
        raise HTTPException(400, "Final test applies to the existing-split strategy only.")
    _, te_p = _paths(rec["variant"])
    if not te_p.exists():
        raise HTTPException(404, f"{te_p.name} not found")
    b, te = _bundle(rid), _load(te_p)
    rec["final_test"] = {**_metrics(te[_target(te)], b["pipe"].predict(te[b["features"]])),
                         "evaluated_at": time.strftime("%Y-%m-%d %H:%M")}
    _dump(rec)
    return rec


# ---------- experiments ----------
@app.get("/api/runs")
def runs():
    recs = [json.loads(p.read_text()) for p in RUNS.glob("*.json")]
    return sorted(recs, key=lambda r: r["id"], reverse=True)


@app.delete("/api/runs/{rid}")
def delete_run(rid: str):
    for p in (RUNS / f"{rid}.json", RUNS / f"{rid}_pred.csv", MODELS_DIR / f"{rid}.joblib"):
        p.unlink(missing_ok=True)
    return {"deleted": rid}


@app.get("/api/runs/{rid}/predictions")
def run_predictions(rid: str):
    p = RUNS / f"{rid}_pred.csv"
    if not p.exists():
        raise HTTPException(404, "No predictions file")
    return FileResponse(p, filename=f"{rid}_predictions.csv")


@app.get("/api/runs/{rid}/schema")
def run_schema(rid: str):
    return _bundle(rid)["schema"]


# ---------- predictions ----------
class PredictReq(BaseModel):
    run_id: str
    row: dict


@app.post("/api/predict")
def predict(req: PredictReq):
    b = _bundle(req.run_id)
    df = pd.DataFrame([{c: req.row.get(c) for c in b["features"]}])
    try:
        return {"prediction": float(b["pipe"].predict(df)[0])}
    except Exception as e:
        raise HTTPException(400, str(e))


@app.post("/api/predict_csv")
def predict_csv(run_id: str = Form(...), file: UploadFile = File(...)):
    b = _bundle(run_id)
    df = _load(file.file)
    missing = [c for c in b["features"] if c not in df.columns]
    if missing:
        raise HTTPException(400, f"CSV is missing columns: {missing[:8]}")
    df["ADR_pred"] = b["pipe"].predict(df[b["features"]])
    return Response(df.to_csv(index=False), media_type="text/csv")


# ---------- diagnostics, selection, export, presets, column plots ----------
@app.get("/api/runs/{rid}/diagnostics")
def diagnostics(rid: str):
    p = RUNS / f"{rid}_pred.csv"
    if not p.exists():
        raise HTTPException(404, "No predictions file")
    df = pd.read_csv(p)
    t = _target(df, required=False)
    if not t:
        raise HTTPException(400, "This run's evaluation data has no actual ADR")
    e = df["ADR_pred"] - df[t]
    s = df.sample(min(len(df), 1500), random_state=0)
    h, edges = np.histogram(e.clip(e.quantile(.01), e.quantile(.99)), bins=30)
    by = e.abs().groupby(pd.qcut(df[t], 8, duplicates="drop"), observed=True).mean()
    return dict(scatter=s[[t, "ADR_pred"]].round(2).values.tolist(),
                hist=dict(labels=[f"{x:.0f}" for x in edges[:-1]], counts=h.tolist()),
                by=dict(labels=[f"{i.left:.0f}-{i.right:.0f}" for i in by.index], values=by.round(2).tolist()))


SELECTED = HERE / "selected.json"


class SelReq(BaseModel):
    criterion: str = ""


@app.post("/api/runs/{rid}/select")
def select_run(rid: str, req: SelReq):
    _run(rid)
    SELECTED.write_text(json.dumps(dict(id=rid, criterion=req.criterion, time=time.strftime("%Y-%m-%d %H:%M"))))
    return {"selected": rid}


@app.get("/api/selected")
def selected():
    if not SELECTED.exists():
        raise HTTPException(404, "No model selected")
    s = json.loads(SELECTED.read_text())
    try:
        s["run"] = _run(s["id"])
    except HTTPException:
        raise HTTPException(404, "Selected run was deleted")
    return s


@app.get("/api/export")
def export():
    rows = []
    for r in runs():
        v, c, f = r.get("val") or {}, r.get("cv") or {}, r.get("final_test") or {}
        rows.append(dict(id=r["id"], time=r["time"], variant=r["variant"], model=r["model"], run_type=r.get("run_type"),
                         strategy=r["strategy"], val_MAE=v.get("MAE"), val_RMSE=v.get("RMSE"), val_R2=v.get("R2"),
                         cv_RMSE=c.get("RMSE"), final_test_RMSE=f.get("RMSE"), final_test_R2=f.get("R2"),
                         fit_seconds=r["fit_seconds"], params=json.dumps(r["params"]), notes=r["notes"]))
    return Response(pd.DataFrame(rows).to_csv(index=False), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=experiments.csv"})


PRESETS = HERE / "presets.json"


class PresetReq(BaseModel):
    name: str
    model: str
    params: dict


@app.get("/api/presets")
def presets():
    return json.loads(PRESETS.read_text()) if PRESETS.exists() else {}


@app.post("/api/presets")
def save_preset(req: PresetReq):
    d = presets()
    d[req.name] = dict(model=req.model, params=req.params)
    PRESETS.write_text(json.dumps(d, indent=1))
    return d


@app.get("/api/column")
def column(variant: str, part: str, col: str):
    tr, te = _paths(variant)
    path = tr if part == "train" else te
    if not path.exists():
        raise HTTPException(404, f"{path.name} not found")
    s = _load(path).get(col)
    if s is None:
        raise HTTPException(404, "Unknown column")
    if pd.api.types.is_numeric_dtype(s) and s.nunique() > 12:
        h, e = np.histogram(s.dropna(), bins=30)
        return dict(kind="num", labels=[f"{x:.4g}" for x in e[:-1]], counts=h.tolist())
    vc = s.astype(str).value_counts().head(20)
    return dict(kind="cat", labels=vc.index.tolist(), counts=vc.tolist())


# ---------- data statistics and chart builder ----------
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]


def _part(variant, part):
    if part == "raw":
        if not RAW_FILE or not Path(RAW_FILE).exists():
            raise HTTPException(404, "Set RAW_FILE in main.py")
        return _load(RAW_FILE)
    tr, te = _paths(variant)
    if part == "all":
        val = DATA_DIR / f"{variant}_val.csv"
        return pd.concat([_load(p) for p in (tr, val, te) if p.exists()], ignore_index=True)
    p = tr if part == "train" else te
    if not p.exists():
        raise HTTPException(404, f"{p.name} not found")
    return _load(p)

def _numcol(df, c):
    if not c or c not in df.columns:
        raise HTTPException(400, f"Pick a column (got '{c}')")
    if not pd.api.types.is_numeric_dtype(df[c]):
        raise HTTPException(400, f"'{c}' is not numeric; choose a numeric column for this chart")
    return df[c]


def _lab(i):
    return f"{i.left:.4g} to {i.right:.4g}" if isinstance(i, pd.Interval) else str(i)


def _groups(df, x, top):
    """Group key for column x: quantile bins for high-cardinality numerics, else the top-N most frequent values."""
    if not x or x not in df.columns:
        raise HTTPException(400, "Pick an X column for this chart")
    s = df[x]
    if pd.api.types.is_numeric_dtype(s) and s.nunique() > top:
        return pd.qcut(s, top, duplicates="drop"), None
    k = s.astype(str)
    return k, k.isin(k.value_counts().head(top).index)


def _natural(r):
    idx = list(r.index)
    if idx and all(isinstance(i, str) for i in idx):
        if set(idx) <= set(MONTHS):
            return r.reindex(sorted(idx, key=MONTHS.index))
        try:
            return r.reindex(sorted(idx, key=float))
        except ValueError:
            return r.sort_index()
    return r


@app.get("/api/overview")
def overview(variant: str, part: str = "train"):
    df = _part(variant, part)
    t = _target(df, required=False)
    num = df.select_dtypes("number")
    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    sk = num.skew().dropna()
    sk = sk.reindex(sk.abs().sort_values(ascending=False).index).head(8)
    out = dict(rows=len(df), cols=df.shape[1], numeric=num.shape[1], categorical=df.shape[1] - num.shape[1],
               missing_cells=int(miss.sum()), duplicates=int(df.duplicated().sum()),
               missing={c: int(v) for c, v in miss.head(8).items()},
               skew={c: round(float(v), 2) for c, v in sk.items()}, corr={}, target=None)
    ins = [f"{len(df):,} rows and {df.shape[1]} columns ({out['numeric']} numeric, {out['categorical']} categorical)."]
    ins.append(f"{out['missing_cells']:,} missing cells; the most in '{miss.index[0]}' ({int(miss.iloc[0]):,})." if miss.size
               else "No missing values.")
    ins.append(f"{out['duplicates']:,} fully duplicated rows ({out['duplicates'] / max(len(df), 1):.1%}).")
    if t and t in num.columns:
        s = df[t]
        out["target"] = dict(name=t, mean=_f(s.mean()), median=_f(s.median()), std=_f(s.std()), min=_f(s.min()),
                             max=_f(s.max()), skew=_f(s.skew()), zeros=int((s == 0).sum()))
        ins.append(f"{t} averages {s.mean():.1f} (median {s.median():.1f}, std {s.std():.1f}), ranging from "
                   f"{s.min():.1f} to {s.max():.1f}; {int((s == 0).sum()):,} rows are exactly 0.")
        cor = num.drop(columns=[t]).corrwith(s).dropna()
        cor = cor.reindex(cor.abs().sort_values(ascending=False).index).head(10)
        out["corr"] = cor.round(3).to_dict()
        if out["corr"]:
            ins.append(f"Strongest linear links to {t}: " + ", ".join(
                f"{c} ({v:+.2f})" for c, v in list(out["corr"].items())[:3]) + ".")
    if out["skew"]:
        ins.append("Most skewed numeric columns: " + ", ".join(
            f"{c} ({v:+.1f})" for c, v in list(out["skew"].items())[:3]) + ".")
    out["insights"] = ins
    return out


@app.get("/api/chart")
def chart(variant: str, type: str, x: str = "", y: str = "", part: str = "train", agg: str = "mean",
          top: int = 15, cols: str = ""):
    df = _part(variant, part)
    top = max(2, min(top, 60))
    if type == "hist":
        s = _numcol(df, x).dropna()
        h, e = np.histogram(s, bins=top)
        q1, q3 = s.quantile([.25, .75])
        iqr = q3 - q1
        outl = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        sk = float(s.skew())
        return dict(type=type, title=f"Distribution of {x}", xlabel=x, ylabel="rows",
                    labels=[f"{v:.4g}" for v in e[:-1]], values=h.tolist(), summary=[
            f"{len(s):,} non-missing values ({int(df[x].isna().sum()):,} missing).",
            f"Mean {s.mean():.2f}, median {s.median():.2f}, std {s.std():.2f}; range {s.min():.4g} to {s.max():.4g}.",
            f"Skewness {sk:+.2f}: the longer tail is on the {'right' if sk > 0 else 'left'}.",
            f"The fullest bin starts at {e[int(h.argmax())]:.4g} and holds {h.max():,} rows ({h.max() / len(s):.1%}).",
            f"{outl:,} values ({outl / len(s):.1%}) fall outside the 1.5xIQR fences."])
    if type == "count":
        if not x or x not in df.columns:
            raise HTTPException(400, "Pick an X column")
        vc = df[x].astype(str).value_counts(dropna=False)
        v = vc.head(top)
        return dict(type="bar", title=f"Most frequent values of {x}", xlabel=x, ylabel="rows",
                    labels=v.index.tolist(), values=v.tolist(), summary=[
            f"{df[x].nunique():,} distinct values; showing the {len(v)} most frequent.",
            f"'{v.index[0]}' is the most common with {v.iloc[0]:,} rows ({v.iloc[0] / len(df):.1%}).",
            f"The shown values cover {v.sum() / len(df):.1%} of all rows.",
            f"{int(df[x].isna().sum()):,} missing values."])
    if type in ("bar", "line"):
        _numcol(df, y)
        k, mask = _groups(df, x, top)
        d, k = (df, k) if mask is None else (df[mask], k[mask])
        r = d[y].groupby(k, observed=True).agg(agg).dropna()
        r = r.sort_values(ascending=False) if type == "bar" else _natural(r)
        lbl = [_lab(i) for i in r.index]
        hi, lo = r.idxmax(), r.idxmin()
        sm = [f"{agg.capitalize()} of {y} for each {'bin of ' if mask is None else ''}{x}; {len(r)} groups shown"
              + ("." if mask is None else f", covering {mask.mean():.1%} of rows."),
              f"Highest: {_lab(hi)} ({r[hi]:.2f}); lowest: {_lab(lo)} ({r[lo]:.2f}); spread {r.max() - r.min():.2f}.",
              f"Overall {agg} of {y} is {getattr(df[y], agg)():.2f}."]
        if type == "line" and len(r) > 1:
            sm.append(f"From the first group to the last, {y} changes by {r.iloc[-1] - r.iloc[0]:+.2f}.")
        return dict(type=type, title=f"{agg.capitalize()} {y} by {x}", xlabel=x, ylabel=f"{agg} {y}",
                    labels=lbl, values=[float(v) for v in r], summary=sm)
    if type == "box":
        _numcol(df, y)
        if x and x in df.columns and x != y:
            k, mask = _groups(df, x, top)
            d, k = (df, k) if mask is None else (df[mask], k[mask])
        else:
            d, k = df, pd.Series("all", index=df.index)
        gs = []
        for name, s in d[y].groupby(k, observed=True):
            s = s.dropna()
            if len(s) < 2:
                continue
            q1, med, q3 = s.quantile([.25, .5, .75])
            iqr = q3 - q1
            gs.append(dict(label=_lab(name), n=len(s), q1=float(q1), med=float(med), q3=float(q3),
                           lo=float(s[s >= q1 - 1.5 * iqr].min()), hi=float(s[s <= q3 + 1.5 * iqr].max())))
        if not gs:
            raise HTTPException(400, "Not enough data to draw a box plot")
        gs.sort(key=lambda b: -b["med"])
        return dict(type=type, title=f"{y} by {x or 'all rows'}", xlabel=x or "", ylabel=y, groups=gs, summary=[
            f"{len(gs)} groups; whiskers use the 1.5xIQR rule, the box is Q1 to Q3.",
            f"Highest median: {gs[0]['label']} ({gs[0]['med']:.2f}); lowest: {gs[-1]['label']} ({gs[-1]['med']:.2f}).",
            f"Widest box (IQR): {max(gs, key=lambda b: b['q3'] - b['q1'])['label']}."])
    if type == "scatter":
        if x == y:
            raise HTTPException(400, "Choose two different columns")
        d = pd.concat([_numcol(df, x), _numcol(df, y)], axis=1).dropna()
        d.columns = ["x", "y"]
        sl, ic = np.polyfit(d.x, d.y, 1)
        pts = d.sample(min(len(d), 1500), random_state=0).round(3).values.tolist()
        r = d.x.corr(d.y)
        return dict(type=type, title=f"{y} vs {x}", xlabel=x, ylabel=y, points=pts,
                    fit=[float(sl * d.x.min() + ic), float(sl * d.x.max() + ic)],
                    fitx=[float(d.x.min()), float(d.x.max())], summary=[
            f"{len(d):,} rows with both values; {len(pts):,} points drawn.",
            f"Pearson r = {r:+.3f}, Spearman rho = {d.x.corr(d.y, method='spearman'):+.3f}.",
            f"Linear fit: each +1 in {x} goes with {sl:+.3f} in {y} (R2 = {r * r:.3f})."])
    if type == "heatmap":
        names = [c for c in cols.split(",") if c]
        if len(names) < 2:
            raise HTTPException(400, "Select at least two numeric columns")
        c = pd.concat([_numcol(df, n) for n in names], axis=1).corr()
        pairs = sorted(((c.iloc[i, j], names[i], names[j]) for i in range(len(names)) for j in range(i)),
                       key=lambda p: -abs(p[0]))[:3]
        return dict(type=type, title="Correlation (Pearson)", labels=names, matrix=c.round(2).fillna(0).values.tolist(),
                    summary=["Strongest pairs: " + "; ".join(f"{a} and {b} ({v:+.2f})" for v, a, b in pairs) + ".",
                             "Blue cells are positive, red negative; stronger color means a stronger linear relationship."])
    raise HTTPException(400, "Unknown chart type")
