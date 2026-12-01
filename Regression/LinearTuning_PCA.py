from LinearTuning_common import best_settings, run_tuning

BASE = best_settings("lr_tuning_3_target.csv")

CONFIGURATIONS = {
    "no_pca":   {"pca": None},
    "pca_0.99": {"pca": 0.99},
    "pca_0.95": {"pca": 0.95},
    "pca_0.90": {"pca": 0.90},
}
#The percentage of variance to keep in pca 
#Wont use lda there is no classes it is a regression model
if __name__ == "__main__":
    run_tuning("TUNING 4: PCA", CONFIGURATIONS, BASE, "lr_tuning_4_pca.csv")