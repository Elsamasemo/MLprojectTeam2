SEED=42;
TRANSFORMES=True;
ONLY=None; #keep all varients or test on a specific variant
RERUN=False; #save the varients (true)->redo all

NETWORK={ #tunable paramters
    "hidden_layer_sizes":(64,),
    "activation":"relu",
    "solver":"adam",
    "alpha":0.0001, #regulraztion term
    "batch_size":256,
    "learning_rate_init":0.001,
    "max_iter":200,
    "early_stopping":True,
    "validation_fraction":0.1,
    "n_iter_no_change":10,
    "random_state":SEED
}
LOG_COLS = ["StaysInWeekNights", "DaysInWaitingList", "PreviousBookingsNotCanceled"]
SQRT_COLS = ["LeadTime", "StaysInWeekendNights", "PreviousCancellations",
             "BookingChanges", "TotalOfSpecialRequests"]

# variant rules
LEADTIME_ALREADY_TRANSFORMED = {"lead_sqrt", "lead_log1p"}   # don't transform twice
TRANSFORM_VARIANTS = {"target_log", "lead_sqrt", "lead_log1p", "lead_log1p_added"}  # these only run when TRANSFORMS = True
ALWAYS_SKIP = {"agent_native_categorical"}   # tree-only, not for a neural network
SANITY_GROUP = "T15_sanity"                  # leakage checks, never ranked as best

TEXT_COLUMNS = {"Agent", "Country", "CompanyGroup", "ArrivalDOW", "Season"}  # read as text
NON_FEATURE_COLUMNS = ["RowID", "GroupID", "ADR"]   # never fed to the network