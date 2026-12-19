
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from src.classification.config import (ARTIFACT_DIR, DECISION_THRESHOLD, FEATURES,
                                       OUT_DIR, TARGET)
from src.classification.data import prepare_data, to_xy
from src.classification.experiment import SELECTION_METRIC
from src.classification.models import ALL_MODELS
from src.classification.preprocess import make_pipeline

FIG_DIR = OUT_DIR / "figures"
MODEL_FILE = ARTIFACT_DIR / "cancel_model.joblib"
SUMMARY_FILE = OUT_DIR / "selected_model.json"


# Reads the CV results CSV of each model (made earlier by the "train" command)
# and stacks them into one 12-row table (3 models × 4 configs).
def load_comparison():
    tables = []
    for spec in ALL_MODELS.values():
        path = OUT_DIR / f"results_{spec.KEY}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path.name} missing - run: "
                                    f"python -m src.classification train --model {spec.KEY}")
        tables.append(pd.read_csv(path))
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(OUT_DIR / "model_comparison.csv", index=False)
    return table

# Grouped bar chart: for each model, 4 bars (baseline, tuned_1, tuned_2, tuned_3)
# showing CV F1. Shows visually how much tuning helped.
def plot_comparison(table):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pivot = table.pivot(index="model", columns="config", values="cv_f1")
    pivot = pivot[["baseline", "tuned_1", "tuned_2", "tuned_3"]]
    ax = pivot.plot.bar(figsize=(8, 4.2), rot=0, width=0.8)
    ax.set_ylabel("5-fold CV F1")
    ax.set_ylim(pivot.min().min() - 0.05, pivot.max().max() + 0.03)
    ax.set_title("Baseline vs 3 tuned configurations per model")
    ax.legend(title="config", ncol=4, fontsize=8)
    ax.grid(axis="y", alpha=.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "model_comparison_f1.png", dpi=130)
    plt.close()


#returns all 6 test metrics.
# Accuracy, precision, recall and F1 need a yes/no prediction (threshold 0.5);
def test_metrics(y, proba):
    pred = (proba >= DECISION_THRESHOLD).astype(int)
    return {"test_accuracy": accuracy_score(y, pred),
            "test_precision": precision_score(y, pred),
            "test_recall": recall_score(y, pred),
            "test_f1": f1_score(y, pred),
            "test_roc_auc": roc_auc_score(y, proba),
            "test_pr_auc": average_precision_score(y, proba)}

# Confusion matrix
def plot_confusion(y, proba, name):
    pred = (proba >= DECISION_THRESHOLD).astype(int)
    cm = confusion_matrix(y, pred)
    fig, ax = plt.subplots(figsize=(4.8, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}\n({v / cm[i].sum():.1%})", ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["pred kept", "pred cancelled"])
    ax.set_yticks([0, 1], ["true kept", "true cancelled"])
    ax.set_title(f"{name}: test confusion matrix")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "test_confusion_matrix.png", dpi=130)
    plt.close(fig)
    pd.DataFrame(cm, index=["true_0", "true_1"], columns=["pred_0", "pred_1"]) \
        .to_csv(OUT_DIR / "test_confusion_matrix.csv")
    return cm

# Two side-by-side plots for all 3 models on the test set:
# left = ROC curve (diagonal = random guess), right = precision-recall curve
# (dashed line = cancellation rate = no-skill level).
def plot_curves(y, probas):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
        prec, rec, _ = precision_recall_curve(y, p)
        axes[1].plot(rec, prec, label=f"{name} (AP {average_precision_score(y, p):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC (test)")
    axes[1].axhline(y.mean(), color="k", ls="--", lw=1)
    axes[1].set(xlabel="recall", ylabel="precision", title="Precision-Recall (test)")
    for a in axes:
        a.legend(fontsize=8)
        a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "test_roc_pr_curves.png", dpi=130)
    plt.close(fig)


# Runs the whole final stage in 5 steps (marked below).
def run_final():
    # --- Step 1: load and plot all CV results ---
    table = load_comparison()
    plot_comparison(table)

    # --- Step 2: pick the best config per model, and the overall winner ---
    # Sort by CV F1, keep the top row of each model → 3 rows. The first row is
    # the winner. This is decided on CV ONLY, never on the test set.
    best_rows = (table.sort_values(f"cv_{SELECTION_METRIC}", ascending=False)
                      .groupby("model", sort=False).head(1).reset_index(drop=True))
    winner = best_rows.iloc[0]
    print("\n=== Best configuration per model (5-fold CV on train) ===")
    print(best_rows[["model", "config", "cv_f1", "cv_roc_auc", "cv_pr_auc", "params"]]
          .round(4).to_string(index=False))
    print(f"\nSELECTED (highest CV {SELECTION_METRIC}): {winner['model']} / {winner['config']}")

    # --- Step 3: load the data ---
    # Same split as training. clean_params = values learned from train
    # (e.g. most frequent MarketSegment), needed later for prediction.
    train, test, clean_params = prepare_data(verbose=False)
    X_tr, y_tr = to_xy(train)
    X_te, y_te = to_xy(test)

    # --- Step 4: retrain each model's best config on all train, evaluate on test once ---
    specs = {s.NAME: s for s in ALL_MODELS.values()}
    test_rows, probas, fitted = [], {}, {}
    for row in best_rows.itertuples():
        spec = specs[row.model]
        params = json.loads(row.params)
        pipe = make_pipeline(spec.make_model(**params), scale=spec.SCALE)
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        p = pipe.predict_proba(X_te)[:, 1]
        probas[row.model], fitted[row.model] = p, pipe
        test_rows.append({"model": row.model, "config": row.config,
                          "selected": row.model == winner["model"],
                          "cv_f1": row.cv_f1, **test_metrics(y_te, p),
                          "train_time_s": fit_s})
    test_table = pd.DataFrame(test_rows)
    test_table.to_csv(OUT_DIR / "test_results.csv", index=False)
    print("\n=== Final TEST set (each model's best config, refit on all train) ===")
    print(test_table.drop(columns="train_time_s").round(4).to_string(index=False))

    cm = plot_confusion(y_te, probas[winner["model"]], winner["model"])
    plot_curves(y_te, probas)
    print("\nconfusion matrix of the selected model (rows=true, cols=pred):\n", cm)

    # --- Step 5: save the winning model + a readable summary ---
    # The bundle holds everything predict.py needs: the trained pipeline AND the
    # cleaning params, so new bookings are cleaned exactly like the training data.
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    win_test = test_table[test_table.selected].iloc[0].to_dict()
    bundle = {
        "pipeline": fitted[winner["model"]],
        "cleaning_params": clean_params,
        "features": FEATURES,
        "threshold": DECISION_THRESHOLD,
        "model_name": winner["model"],
        "config": winner["config"],
        "params": json.loads(winner["params"]),
    }
    joblib.dump(bundle, MODEL_FILE)
    summary = {k: v for k, v in bundle.items() if k != "pipeline"}
    summary.update({"target": TARGET, "selection_metric": f"cv_{SELECTION_METRIC}",
                    "cv_f1": float(winner["cv_f1"]),
                    "test": {k: float(v) for k, v in win_test.items() if k.startswith("test_")}})
    SUMMARY_FILE.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\nsaved model  -> {MODEL_FILE}")
    print(f"saved summary -> {SUMMARY_FILE}")