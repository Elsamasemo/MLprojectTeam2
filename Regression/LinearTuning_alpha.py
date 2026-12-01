from LinearTuning_common import DEFAULTS, run_tuning

BASE = dict(DEFAULTS)
#regulraztion factor
CONFIGURATIONS = {
    "Linear":      {"alpha": None},
    "Ridge_a0.1":  {"alpha": 0.1},
    "Ridge_a1":    {"alpha": 1},
    "Ridge_a10":   {"alpha": 10},
    "Ridge_a100":  {"alpha": 100},
    "Ridge_a1000": {"alpha": 1000},
}

if __name__ == "__main__":
    run_tuning("TUNING 1: Ridge alpha", CONFIGURATIONS, BASE, "lr_tuning_1_alpha.csv")