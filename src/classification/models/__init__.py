from src.classification.models import logistic_regression, xgboost_model, random_forest

ALL_MODELS = {
    logistic_regression.KEY: logistic_regression,
    random_forest.KEY: random_forest,
    xgboost_model.KEY: xgboost_model,
}
