from src.classification.models import logistic_regression

ALL_MODELS = {
    logistic_regression.KEY: logistic_regression,   # Toqa
    # Sama adds random_forest and xgboost_model here
}
