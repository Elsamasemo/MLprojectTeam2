from LinearTuning_common import best_settings, run_tuning
#basline , squr/log like the basline isnt here and no transformation also since it is already tested in the basline
BASE = best_settings("lr_tuning_2_encoding.csv")
BASE["use_ft"] = True   # keep the feature transforms the baseline already showed to help

CONFIGURATIONS = {
    "target_sqrt":  {"target": "sqrt"},
    "target_none":  {"target": "none"},
    "target_log1p": {"target": "log1p"},
}

if __name__ == "__main__":
    run_tuning("TUNING 3: target transform", CONFIGURATIONS, BASE, "lr_tuning_3_target.csv")