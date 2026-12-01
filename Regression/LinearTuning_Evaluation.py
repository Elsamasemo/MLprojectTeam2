"""Final evaluation: fit on all training data, score the validation set.
Run this ONCE, after the tuning files. It compares the default model with the tuned one."""

import numpy as np
import pandas as pd

from LinearTuning_common import (DEFAULTS, OUT_DIR, best_settings, evaluate, fit_and_evaluate,
                       make_model, prepare_data)

# The last tuning file that exists wins (each one starts from the previous best).
CSV_ORDER = ["lr_tuning_4_pca.csv", "lr_tuning_3_target.csv",
             "lr_tuning_2_encoding.csv", "lr_tuning_1_alpha.csv"]

if __name__ == "__main__":
    source = next((n for n in CSV_ORDER if (OUT_DIR / n).exists()), None)
    if source is None:
        raise SystemExit("No tuning results found. Run the tuning files first.")

    tuned = best_settings(source)
    print("Tuned settings from", source, ":", tuned)

    X_tr, y_tr, w_tr, _, X_va, y_va = prepare_data()

    baseline = np.full(len(y_va), y_tr.mean())
    rows = [{"Model": "Baseline (predict the mean)", **evaluate(y_va, baseline)}]

    for label, s in [("Linear regression, default settings", dict(DEFAULTS)),
                     ("Linear regression, tuned settings", tuned)]:
        _, m = fit_and_evaluate(X_tr, y_tr, w_tr, X_va, y_va, make_model(s["alpha"]), s)
        rows.append({"Model": label, **m})

    results = pd.DataFrame(rows)
    print("\n" + results.round(3).to_string(index=False))
    results.to_csv(OUT_DIR / "lr_final_evaluation.csv", index=False)