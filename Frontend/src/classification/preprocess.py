# Builds the pipeline: one object that prepares a booking and predicts
# Order: fill gaps -> scale or one-hot -> model

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.classification.config import (
    NUMERIC_FEATURES, CATEGORICAL_FEATURES, MIN_CATEGORY_COUNT,
)


def build_preprocessor(scale=True):

    # Fill gaps with the median, because outliers barely affect it
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    # Put all numbers on the same scale (0 = average)
    if scale:
        num_steps.append(("scale", StandardScaler()))

    # One-hot: a 0/1 column for each category, so we don't create a false order
    # Rare or new categories go into one "infrequent" column
    cat_steps = [
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=MIN_CATEGORY_COUNT,
                                 sparse_output=False)),
    ]
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUMERIC_FEATURES),
        ("cat", Pipeline(cat_steps), CATEGORICAL_FEATURES),
    ])


def make_pipeline(model, scale=True, extra_steps=None):

    steps = [("prep", build_preprocessor(scale=scale))]
    steps += list(extra_steps or [])
    steps.append(("model", model))
    return Pipeline(steps)
