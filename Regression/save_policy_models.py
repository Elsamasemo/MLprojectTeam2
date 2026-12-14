
import argparse
import json
import time
from pathlib import Path

import catboost
from catboost import CatBoostRegressor

import model_store as store
from save_baseline_models import (
    CATBOOST_CATEGORICAL_TYPES, CATBOOST_PARAMS, MISSING_TOKEN, SEED,
    common_metadata, duplicate_weights, load_training_data,
    prepare_catboost_features,
)

DEFAULT_VARIANT = "combo_country10_segment_customer"
POLICY_VARIANT = {          # change a policy here if it was tuned on another variant
    "SymmetricTree": DEFAULT_VARIANT,
    "Depthwise": DEFAULT_VARIANT,
    "Lossguide": DEFAULT_VARIANT,
}
POLICIES = tuple(POLICY_VARIANT)


def read_trial(path):
    with open(path, encoding="utf-8") as f:
        r = json.load(f)
    policy = r.get("grow_policy") or r.get("growth_policy")
    if policy not in POLICIES:
        raise ValueError(f"{path}: unknown policy {policy!r}")
    # Old schema: best_parameters / mean_best_iteration / best_oof_mae
    # New tuner schema: best_params / best_value_mean_fold_mae
    params = r.get("best_parameters") or r.get("best_params")
    if not params:
        raise ValueError(f"{path}: no best parameters found")
    return {
        "policy": policy,
        "params": dict(params),
        "mean_best_iteration": float(r["mean_best_iteration"]),
        "cv_mae": r.get("best_oof_mae", r.get("best_value_mean_fold_mae")),
        "trial": r.get("best_trial_number"),
        "source": Path(path).name,
    }


def build_params(trial, iterations, threads):
    p = dict(trial["params"])
    p["grow_policy"] = trial["policy"]
    # bagging_temperature is only valid with the Bayesian bootstrap.
    if "bagging_temperature" in p:
        p.setdefault("bootstrap_type", "Bayesian")
    if "huber_delta" in p:
        p.pop("huber_delta")
    p.update({
        "loss_function": "MAE",
        "eval_metric": "MAE",
        "iterations": iterations,
        "random_seed": SEED,
        "thread_count": threads,
        "verbose": False,
        "allow_writing_files": False,
    })
    return p


def save_one(trial, variant, options, scale, threads, force):
    model_key = f"catboost_{trial['policy'].lower()}"
    if store.is_saved(model_key, variant) and not force:
        print(f"  {model_key}/{variant}: already saved (use --force to refit)")
        return
    X, y, _ = load_training_data(variant)
    categorical = X.select_dtypes(include=CATBOOST_CATEGORICAL_TYPES).columns.tolist()
    X_prepared = prepare_catboost_features(X, categorical)

    iterations = int(round(trial["mean_best_iteration"] * scale))
    params = build_params(trial, iterations, threads)
    print(f"  {model_key}/{variant}: {len(X.columns)} features, {iterations} iterations")

    started = time.perf_counter()
    model = CatBoostRegressor(**params)
    model.fit(
        X_prepared, y,
        cat_features=categorical,
        sample_weight=duplicate_weights(X_prepared),
        verbose=500,
    )
    folder = store.model_dir(model_key, variant)
    folder.mkdir(parents=True, exist_ok=True)
    model.save_model(str(folder / "model.cbm"))

    meta = common_metadata("catboost", variant, options.get(variant, {}), X, categorical, False)
    meta.update({
        "stage": trial["policy"].lower(),
        "grow_policy": trial["policy"],
        "model_file": "model.cbm",
        "objective": "MAE",
        "n_trees": iterations,
        "iteration_source": f"mean_best_iteration of the tuning CV x {scale}",
        "hyperparameters": params,
        "tuning_source": trial["source"],
        "tuning_trial_number": trial["trial"],
        "tuning_cv_mae": trial["cv_mae"],
        "missing_category_token": MISSING_TOKEN,
        "catboost_version": catboost.__version__,
    })
    store.write_metadata(folder, meta)
    print(f"  saved ({time.perf_counter() - started:.0f}s)")


DEFAULT_RESULTS = Path(__file__).resolve().parent / "catboost_tuning_results"


def discover(results_dir, options):
    """Find best_trial*.json / best_params.json under results_dir.
    Keeps the lowest-MAE file per policy. If a variant folder is in the path,
    that variant is used for the policy."""
    found = {}
    patterns = ("best_trial*.json", "best_params.json")
    for pattern in patterns:
        for path in results_dir.rglob(pattern):
            try:
                t = read_trial(path)
            except Exception as e:
                print(f"  skipped {path}: {e}")
                continue
            t["path"] = path
            t["variant"] = next(
                (part for part in path.parts if part in options), None
            )
            best = found.get(t["policy"])
            if best is None or t["cv_mae"] < best["cv_mae"]:
                found[t["policy"]] = t
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--variant-for", action="append", default=[],
                    metavar="POLICY=VARIANT")
    ap.add_argument("--iter-scale", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=-1)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    overrides = {}
    for item in args.variant_for:
        policy, _, variant = item.partition("=")
        if policy not in POLICIES or not variant:
            ap.error(f"bad --variant-for {item!r}")
        overrides[policy] = variant

    options = store.load_variant_options()
    print(f"Searching: {args.results_dir}")
    found = discover(args.results_dir, options)
    missing = [p for p in POLICIES if p not in found]
    if missing:
        raise SystemExit(f"No best-trial JSON found for: {missing}")

    for policy in POLICIES:
        t = found[policy]
        variant = overrides.get(policy) or t["variant"] or POLICY_VARIANT[policy]
        if variant not in options:
            raise SystemExit(f"Unknown variant {variant!r} for {policy}")
        print(f"\n{policy}: trial {t['trial']}, CV MAE {t['cv_mae']:.4f}\n"
              f"  file: {t['path']}\n  variant: {variant}")
        save_one(t, variant, options, args.iter_scale, args.threads, args.force)

    print(f"\nModels in store: {len(store.write_manifest())}")


if __name__ == "__main__":
    main()