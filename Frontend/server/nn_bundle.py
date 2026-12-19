"""Applies the fitted pieces captured by your own NN code (run_variant(..., state)) to new booking rows.

Nothing is re-implemented about training: your NeuralNetVarients.py fits everything and drops the
fitted objects into `state`; NNPredictor just replays your prediction steps on them.
See export_for_gui() at the bottom of NeuralNetVarients_patched.py.
"""
import numpy as np
import pandas as pd
#just saves

class NNPredictor:
    def __init__(self, state):
        self.s = state

    def predict(self, df):
        s = self.s
        X = df.reindex(columns=s["features"]).reset_index(drop=True)
        for c in s["text_cols"]:
            X[c] = X[c].astype(str)
        for c in s["numeric_cols"] + s["binary_cols"]:          # blank number -> training median
            X[c] = pd.to_numeric(X[c], errors="coerce").fillna(s["medians"][c])

        # same steps as prepare_features, using the already-fitted objects
        for c in s["log_cols"]:
            X[c] = np.log1p(X[c])
        for c in s["sqrt_cols"]:
            X[c] = np.sqrt(X[c])
        num = X[s["numeric_cols"]]
        if s["targetEncoded_cols"]:
            enc = pd.DataFrame(s["encoder"].transform(X[s["targetEncoded_cols"]]),
                               columns=s["targetEncoded_cols"], index=X.index)
            num = pd.concat([num, enc], axis=1)
        parts = []
        if num.shape[1] > 0:
            parts.append(s["scaler"].transform(num))
        if s["binary_cols"]:
            parts.append(X[s["binary_cols"]].to_numpy())
        if s["onehot_cols"]:
            dummies = pd.get_dummies(X[s["onehot_cols"]], dtype=float)
            parts.append(dummies.reindex(columns=s["dummies"], fill_value=0.0).to_numpy())
        M = np.hstack(parts)

        # same steps as train_and_predict / run_variant
        model, y_mean, y_std = s["price"]
        price_t = np.clip(model.predict(M) * y_std + y_mean, 0, None)
        kind = s["kind"]
        price = np.expm1(price_t) if kind == "log" else np.square(np.clip(price_t, 0, None)) if kind == "sqrt" else price_t
        if s["two_stage"]:
            zero_model = s["zero_model"]
            p_zero = zero_model.predict_proba(M)[:, list(zero_model.classes_).index(True)]
            pred = (1 - p_zero) * price
        else:
            pred = price
        if s["zero_rule"] is not None:
            pred = np.where(s["zero_rule"](X).to_numpy(), 0.0, pred)
        return pred
