"""Helpers for YOUR training scripts: save a model in the format the GUI expects.

sklearn Pipeline (linear regression):
    from model_export import save_bundle
    save_bundle(pipe, X_tr, y_tr, "linear", variant="combined_best_features")   # -> models/linear.joblib

Hand-written pipeline (the neural network): see nn_bundle.py -> save_nn_bundle().
"""
#make job.lib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor

MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(exist_ok=True)


def _square(p):  # named (not lambda) so joblib can pickle it
    return np.square(np.clip(p, 0, None))


def make_schema(X):
    """Form fields: numbers get a number input, everything else a dropdown of its most common values."""
    schema = []
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]):
            schema.append(dict(name=c, default=float(X[c].median()), options=None))
        else:
            vc = X[c].astype(str).value_counts()
            schema.append(dict(name=c, default=vc.index[0], options=vc.index[:50].tolist()))
    return schema


def dump_bundle(model, features, schema, name, variant=""):
    path = MODELS_DIR / f"{name}.joblib"
    joblib.dump(dict(pipe=model, features=list(features), schema=schema, variant=variant), path)
    print(f"saved {path}")


def save_bundle(pipe, X_tr, y_tr, name, variant="", target="sqrt", sqrt_target=None):
    """target: "sqrt" | "log1p" | "none". predict() of the saved model always returns real ADR."""
    if sqrt_target is not None:            # old argument still works
        target = "sqrt" if sqrt_target else "none"
    funcs = {"sqrt": (np.sqrt, _square), "log1p": (np.log1p, np.expm1)}
    if target in funcs:
        f, inv = funcs[target]
        model = TransformedTargetRegressor(regressor=pipe, func=f, inverse_func=inv)
    elif target == "none":
        model = pipe
    else:
        raise ValueError("target must be 'sqrt', 'log1p' or 'none'")
    model.fit(X_tr, y_tr)
    dump_bundle(model, X_tr.columns, make_schema(X_tr), name, variant)
