import numpy as np
import pandas as pd
import json
import time
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler, TargetEncoder
from NeuralNetwork import load_variant, run_variant
from pathlib import Path
import cleaning
import NeuralNetworkConfig as config
import variants as V
DATA_DIR = cleaning.OUT_DIR

ResultsPath=Path("C:\\Users\\user\\ML\\MLprojectTeam2\\Regression\\NeuralNetworkVar")


def variants_to_skip():
    skip = set(config.ALWAYS_SKIP)
    if not config.TRANSFORMES:
        skip |= config.TRANSFORM_VARIANTS      # these need log/sqrt
    return skip

def main():
    
    mode = "on" if config.TRANSFORMES else "off"
    results_file = ResultsPath / f"nn_results_{mode}.csv"
    meta = json.load(open(DATA_DIR / "variant_options.json"))
    skip = variants_to_skip()

    # load earlier results so we can resume
    rows = []
    if results_file.exists() and not config.RERUN:
        rows = pd.read_csv(results_file).to_dict("records")
    #keep the names of the variants we've already tested
    already_done = {row["variant"] for row in rows}
    #get all the variant names, unless we only want to test specific one
    names = [n for n in meta if config.ONLY is None or n in config.ONLY]
    print(f"Transforms {mode.upper()} | hidden layers {config.NETWORK['hidden_layer_sizes']}")

    for i, name in enumerate(names, 1):
        label = f"[{i}/{len(names)}] {name}"
        # varient already tested
        if name in already_done:
            print(f"{label}: already done")
            continue
        #varient already skipped
        if name in skip:
            print(f"{label}: skipped")
            continue

        start = time.time()
        try:
            train, test = load_variant(DATA_DIR, name)
            result = run_variant(name, meta[name]["options"], train, test)
            row = {"variant": name, "group": meta[name]["test_group"], **result,
                   "seconds": round(time.time() - start, 1), "error": ""}
            print(f"{label}: RMSE {row['rmse']:.3f}  MAE {row['mae']:.3f}  R2 {row['r2']:.3f}")
         #If something goes wrong with this variant, catch the error
        except Exception as error:               # one bad variant shouldn't stop the run
            row = {"variant": name, "group": meta[name]["test_group"],
                   "error": f"{type(error).__name__}: {error}"}
            print(f"{label}: FAILED -> {row['error']}")

        rows.append(row)
        pd.DataFrame(rows).to_csv(results_file, index=False)   # save after every variant

    print_ranking(pd.DataFrame(rows))
    compare_transforms(ResultsPath)

def print_ranking(results):
    if "error" in results:
        results = results[results["error"].fillna("") == ""]
    if "base" not in set(results["variant"]):
        print("\nRun 'base' too, so the others can be compared with it.")
        return

    results = results.copy()
    base_rmse = results.loc[results["variant"] == "base", "rmse"].iloc[0]
    results["d_rmse"] = results["rmse"] - base_rmse     # negative = better than base
    results = results.sort_values("rmse")
    columns = ["variant", "group", "rmse", "d_rmse", "mae", "r2"]
    pd.set_option("display.width", 200)

    honest = results[results["group"] != config.SANITY_GROUP]
    print(f"\nBASE RMSE: {base_rmse:.3f}")
    print("\n=== Top 10 (lower RMSE is better) ===")
    print(honest[columns].head(10).round(3).to_string(index=False))

    print("\n=== Best variant in each test group ===")
    best = honest.loc[honest.groupby("group")["rmse"].idxmin()]
    print(best[columns].round(3).to_string(index=False))

    leaks = results[results["group"] == config.SANITY_GROUP]
    if len(leaks):
        print("\n=== Leakage checks (should look too good; never use them) ===")
        print(leaks[columns].round(3).to_string(index=False))


def compare_transforms(out_dir):
    """If you ran both TRANSFORMS=True and False, show them side by side."""
    on_file, off_file = out_dir / "nn_results_on.csv", out_dir / "nn_results_off.csv"
    if not (on_file.exists() and off_file.exists()):
        return
    on = pd.read_csv(on_file).set_index("variant")["rmse"].rename("rmse_on")
    off = pd.read_csv(off_file).set_index("variant")["rmse"].rename("rmse_off")
    both = pd.concat([on, off], axis=1).dropna()
    both["gain_from_transforms"] = both["rmse_off"] - both["rmse_on"]   # positive = transforms help
    print("\n=== Transforms ON vs OFF ===")
    print(both.sort_values("rmse_on").round(3).head(15).to_string())


if __name__ == "__main__":
    main()
