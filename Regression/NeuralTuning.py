
import json 
import warnings

import numpy as np
import optuna
from sklearn.model_selection import GroupShuffleSplit#splits the data into training and validation sets while keeping rows from the same group together

import cleaning
import NeuralNetworkConfig as cfg
from NeuralNetwork import load_variant, run_variant

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)   # we print our own progress


TUNE_VARIANT = "combo_top10"        # the variant to tune on
N_TRIALS = 30                       # trials to run now  (adds to earlier ones if RESUME)
VALIDATION_SIZE = 0.2               # share of TRAIN rows used as validation
RESUME = True                       # True  = keep studies in a database file, so you can stop/continue
                                    # False = start fresh in memory every time
CONFIRM_SEEDS = (1, 2, 3)           # seeds for the final tuned-vs-current test check

HIDDEN_CHOICES = [(32,),(32,32), (64,), (64,64),(128,)]   
                                                          
ACTIVATIONS = ["relu", "tanh"]
BATCH_SIZES = [64, 128, 256, 512] #how many rows it predicts on before wait update
LEARNING_RATE_RANGE = (1e-5, 1e-2)  # searched on a log scale
ALPHA_RANGE = (1e-7, 1e-1)          


SEARCH_KEYS = ["hidden_layer_sizes", "activation", "learning_rate_init", "alpha", "batch_size"]


def hidden_to_text(sizes):          # (64, 32) -> "64-32"   (Optuna categories must be text)
    return "-".join(str(n) for n in sizes)


def text_to_hidden(text):           # "64-32" -> (64, 32)
    return tuple(int(n) for n in text.split("-"))


def params_from_trial(trial):
    """Ask Optuna for one set of hyperparameters."""
    hidden_text = trial.suggest_categorical(
        "hidden_layer_sizes", [hidden_to_text(h) for h in HIDDEN_CHOICES])# change tuples to string then ask optuna to pick one from them
    return {
        "hidden_layer_sizes": text_to_hidden(hidden_text),
        "activation": trial.suggest_categorical("activation", ACTIVATIONS),
        "learning_rate_init": trial.suggest_float("learning_rate_init", *LEARNING_RATE_RANGE, log=True),
        "alpha": trial.suggest_float("alpha", *ALPHA_RANGE, log=True),#* unpacks tuple ,log search (can multiple by tens expect change by a certain amount)
        "batch_size": trial.suggest_categorical("batch_size", BATCH_SIZES),
    }


def train_and_score(params, seed, name, opts, train, evaluate_on):
    """Train with these hyperparameters on `train`, score on `evaluate_on`."""
    cfg.NETWORK.update(params)            # nn_model reads cfg.NETWORK each time it trains and changes the settings with what optuna selected
    cfg.NETWORK["random_state"] = seed
    return run_variant(name, opts, train, evaluate_on)


def main(out_dir=None):
    out_dir = out_dir or cleaning.OUT_DIR
    meta = json.load(open(out_dir / "variant_options.json"))
    opts = meta[TUNE_VARIANT]["options"] #selects the preprocessing and other settings associated with the variant you're tuning
    train, test = load_variant(out_dir, TUNE_VARIANT)

    # ---- validation slice cut from TRAIN only (the test set is not touched during tuning)
    groups = train["GroupID"] if "GroupID" in train.columns else np.arange(len(train)) # if group id exist add it otherwise make a different group id for each row
    splitter = GroupShuffleSplit(n_splits=1, test_size=VALIDATION_SIZE, random_state=cfg.SEED)
    fit_rows, valid_rows = next(splitter.split(train, groups=groups))#indicies for fitting and tranning data
    train_part, valid_part = train.iloc[fit_rows], train.iloc[valid_rows]

    original_network = dict(cfg.NETWORK)               # restored at the end
    current = {k: original_network[k] for k in SEARCH_KEYS}

    # ---- what Optuna minimizes: validation RMSE of one trial
    def objective(trial):
        params = params_from_trial(trial)# choose combination of hyperparamters
        result = train_and_score(params, cfg.SEED, TUNE_VARIANT, opts, train_part, valid_part)
        trial.set_user_attr("val_mae", result["mae"])
        trial.set_user_attr("val_r2", result["r2"])
        return result["rmse"]

    def print_progress(study, trial):
        tag = " (your current settings)" if trial.number == 0 and trial.params else ""
        print(f"trial {trial.number:>3}: val RMSE {trial.value:.3f}  "
              f"best so far {study.best_value:.3f}{tag}")

    #  the study (stored in a file so you can resume later)
    mode = "on" if cfg.TRANSFORMES else "off" #feature transforms
    study_name = f"{TUNE_VARIANT}_transforms_{mode}"
    storage = f"sqlite:///{(out_dir / 'optuna_nn.db').as_posix()}" if RESUME else None
    study = optuna.create_study(
        study_name=study_name, storage=storage, load_if_exists=True,
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=cfg.SEED)) #minimuize rmse , TPE learns from previous studies

    if len(study.trials) == 0:          # first run: test the current settings first
        study.enqueue_trial({**current, "hidden_layer_sizes": hidden_to_text(current["hidden_layer_sizes"])})

    print(f"Tuning '{TUNE_VARIANT}': {len(train_part):,} fit rows, {len(valid_part):,} validation rows, "
          f"{N_TRIALS} new trials (study already has {len(study.trials)})")
    try:
        study.optimize(objective, n_trials=N_TRIALS, callbacks=[print_progress],
                       catch=(Exception,))      # a failed trial is logged, the search continues

        #  results
        best = study.best_params
        best["hidden_layer_sizes"] = text_to_hidden(best["hidden_layer_sizes"])
        print(f"\nBest validation RMSE: {study.best_value:.3f} (trial {study.best_trial.number})")
        study.trials_dataframe().sort_values("value").head(5).to_csv(out_dir / "optuna_top5.csv", index=False)
        study.trials_dataframe().to_csv(out_dir / "optuna_trials.csv", index=False)
        try:
            importances = optuna.importance.get_param_importances(study) #Asks Optuna to estimate how important each hyperparameter was in explaining differences in trial performance.
            print("Which settings mattered most:",
                  {k: round(v, 2) for k, v in importances.items()})
        except Exception:
            pass                            # needs a few finished trials; not essential

        # final check on TEST: tuned vs current, same seeds 
        print(f"\n=== Final check on the TEST set (seeds {CONFIRM_SEEDS}) ===")
        final = {}
        for label, params in (("current", current), ("tuned", best)):
            scores = [train_and_score(params, s, TUNE_VARIANT, opts, train, test)["rmse"]
                      for s in CONFIRM_SEEDS]
            final[label] = scores
            print(f"{label:>8}: RMSE mean {np.mean(scores):.3f}  (per seed: {[round(x, 3) for x in scores]})")
        gain = np.mean(final["current"]) - np.mean(final["tuned"])
        print(f"\nGain from tuning: {gain:+.3f} RMSE  (positive = tuned is better)")
        print("Only trust it if the tuned RMSE is lower in most seeds and the gap is "
              "bigger than the seed-to-seed spread.")

        print("\n=== Copy into nn_config.py -> NETWORK if you keep the tuned settings ===")
        for k in SEARCH_KEYS:
            print(f'    "{k}": {best[k]!r},')
    finally: #turn everyhting to its original state
        cfg.NETWORK.clear()
        cfg.NETWORK.update(original_network)


if __name__ == "__main__":
    main()