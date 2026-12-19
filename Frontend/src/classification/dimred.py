# Tests whether fewer columns can do the same job
# PCA = keeps the most variance, without looking at the answers
# LDA = uses the answers to separate canceled from not canceled
# Result: both were slightly worse, so we kept the original columns

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from src.classification.config import ARTIFACT_DIR, FEATURES, OUT_DIR, SEED
from src.classification.data import prepare_data, to_xy
from src.classification.experiment import run_cv
from src.classification.models import logistic_regression, random_forest
from src.classification.preprocess import build_preprocessor, make_pipeline

VARIANCE_TO_KEEP = 0.95


def best_params(spec):
    path = OUT_DIR / f"results_{spec.KEY}.csv"
    if not path.exists():
        return {}
    t = pd.read_csv(path).sort_values("cv_f1", ascending=False)
    return json.loads(t.iloc[0]["params"])


# How many components keep 95% of the variance? 24 out of 83
def pca_variance(X):
    # Scale first, or PCA will follow the biggest numbers
    Z = build_preprocessor(scale=True).fit_transform(X)
    pca = PCA(random_state=SEED).fit(Z)
    cum = np.cumsum(pca.explained_variance_ratio_)
    n_keep = int(np.searchsorted(cum, VARIANCE_TO_KEEP) + 1)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(cum) + 1), cum, marker=".")
    ax.axhline(VARIANCE_TO_KEEP, color="red", ls="--", lw=1)
    ax.axvline(n_keep, color="red", ls="--", lw=1)
    ax.set_xlabel("number of principal components")
    ax.set_ylabel("cumulative explained variance")
    ax.set_title(f"PCA: {n_keep} of {Z.shape[1]} components keep "
                 f"{VARIANCE_TO_KEEP:.0%} of the variance")
    ax.grid(alpha=.3)
    fig.tight_layout()
    (OUT_DIR / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "figures" / "pca_explained_variance.png", dpi=130)
    plt.close(fig)

    pd.DataFrame({"component": range(1, len(cum) + 1),
                  "explained_variance_ratio": pca.explained_variance_ratio_,
                  "cumulative": cum}).to_csv(OUT_DIR / "pca_explained_variance.csv", index=False)
    print(f"PCA input width {Z.shape[1]} -> keep {n_keep} components ({VARIANCE_TO_KEEP:.0%} variance)")
    return n_keep


def run_dimred():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train, _test, _ = prepare_data(verbose=False)
    X, y = to_xy(train)
    n_keep = pca_variance(X)

    rows = []

    # PCA and LDA go inside the pipeline, so there is no leakage
    def record(spec, representation, extra_steps):
        params = best_params(spec)
        pipe = make_pipeline(spec.make_model(**params), scale=True, extra_steps=extra_steps)
        s = run_cv(pipe, X, y)
        rows.append({"model": spec.NAME, "representation": representation,
                     "params": json.dumps(params), **s})
        print(f"  {spec.NAME:20s} {representation:22s} F1={s['cv_f1']:.4f} "
              f"ROC-AUC={s['cv_roc_auc']:.4f} ({s['fit_time_s']:.1f}s/fold)")

    pca_step = [("pca", PCA(n_components=n_keep, random_state=SEED))]
    # LDA gives at most (classes - 1) columns: 2 - 1 = 1
    lda_step = [("lda", LinearDiscriminantAnalysis(n_components=1))]

    print("\n=== Original vs PCA (two models) and vs LDA (Logistic Regression) ===")
    for spec in (logistic_regression, random_forest):
        record(spec, "original", None)
        record(spec, f"PCA ({n_keep} comps)", pca_step)
    record(logistic_regression, "LDA (1 comp)", lda_step)

    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "pca_lda_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    labels = [f"{r.model}\n{r.representation}" for r in table.itertuples()]
    ax.barh(labels, table["cv_f1"], color="#4f81bd")
    for i, v in enumerate(table["cv_f1"]):
        ax.text(v + 0.003, i, f"{v:.3f}", va="center")
    ax.set_xlabel("5-fold CV F1")
    ax.set_xlim(0, max(table["cv_f1"]) * 1.15)
    ax.set_title("Original vs PCA vs LDA features")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figures" / "pca_lda_comparison.png", dpi=130)
    plt.close(fig)
    print("saved pca_lda_comparison.csv and figures/pca_lda_comparison.png")

    save_dimred_pipelines(X, y, n_keep)
    return table


def save_dimred_pipelines(X, y, n_keep):
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("lr_pca", logistic_regression, [("pca", PCA(n_components=n_keep, random_state=SEED))]),
        ("rf_pca", random_forest, [("pca", PCA(n_components=n_keep, random_state=SEED))]),
        ("lr_lda", logistic_regression, [("lda", LinearDiscriminantAnalysis(n_components=1))]),
    ]
    for name, spec, extra in jobs:
        params = best_params(spec)
        pipe = make_pipeline(spec.make_model(**params), scale=True, extra_steps=extra)
        pipe.fit(X, y)
        bundle = {"pipeline": pipe, "model_name": spec.NAME, "params": params,
                  "features": FEATURES, "reduction": extra[0][0], "n_components": extra[0][1].n_components}
        path = ARTIFACT_DIR / f"{name}.joblib"
        joblib.dump(bundle, path)
        print(f"saved {path.name}")
