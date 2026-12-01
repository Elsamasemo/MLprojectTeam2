from LinearTuning_common import best_settings, run_tuning

BASE = best_settings("lr_tuning_1_alpha.csv")
#Minium count of category occurrences to keep it as a separate category. Lower values mean more categories are kept separate.
CONFIGURATIONS = {
    "min_count_10":   {"min_count": 10},
    "min_count_30":   {"min_count": 30},
    "min_count_100":  {"min_count": 100},
    "min_count_300":  {"min_count": 300},
    "min_count_1000": {"min_count": 1000},
}

if __name__ == "__main__":
    run_tuning("TUNING 2: category merging (min_count)", CONFIGURATIONS, BASE,
               "lr_tuning_2_encoding.csv")