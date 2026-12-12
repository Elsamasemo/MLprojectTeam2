"""Save the FINAL tuned linear regression for the GUI.

Put this file next to LinearRegressionBaseline.py and run:  python export_linear.py
"""
import sys

import joblib
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge   # noqa: F401  (use whichever you need)

sys.path.append(r"C:\Users\user\ML\MLprojectTeam2\Frontend\server")   # <- 1) path to YOUR server folder
from model_export import MODELS_DIR, save_bundle

import LinearRegressionBaseline as lr      # your own functions: load_data, filter_train, split_xy, build_pipeline

# ============================================================
# 2) Settings of the best configuration (from your tuning table)
# ============================================================
VARIANT = "base"     # <- the data variant this best row was run on
EXPERIMENT = "keep_all"
MODEL = Ridge(alpha=1.0)               # alpha = 1.0
MIN_COUNT = 10                         # min_count = 10
TARGET = "log1p"                       # target = log1p
USE_FEATURE_TRANSFORMS = True          # use_ft = True   (pca: none -> no PCA step)
# ============================================================

# --- same data preparation as the __main__ block of LinearRegressionBaseline.py ---
train, val = lr.load_data(VARIANT, EXPERIMENT)
train = lr.filter_train(train)
X_tr, y_tr, w_tr = lr.split_xy(train)
X_va, y_va, _ = lr.split_xy(val)

dup = X_tr.merge(X_va.drop_duplicates().assign(_dup=True),
                 how="left", on=list(X_tr.columns))["_dup"].eq(True).to_numpy()
X_tr, y_tr = X_tr[~dup], y_tr[~dup]
print("Training rows removed (overlap with validation):", dup.sum())

# --- build + save ---
lr.MIN_CATEGORY_COUNT = MIN_COUNT          # build_pipeline reads this module-level setting
pipe = lr.build_pipeline(X_tr, MODEL, USE_FEATURE_TRANSFORMS)
save_bundle(pipe, X_tr, y_tr, "linear", variant=VARIANT, target=TARGET)

# --- check: the saved model must reproduce your table ---
bundle = joblib.load(MODELS_DIR / "linear.joblib")
pred = np.clip(bundle["pipe"].predict(X_va[bundle["features"]]), 0, None)
print("Saved model on validation:", lr.evaluate(y_va, pred))
print("lr_final_evaluation.csv (tuned settings): RMSE 21.22 | MAE 13.94 | R2 0.704")


