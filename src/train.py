"""Model definitions, cross-validated tuning and training."""
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import MODEL_DIR, SEED


def _pipe(model, scale=False):
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def get_models():
    """Baseline + stronger models. Imputer/scaler live inside the pipeline so
    they are fitted on training folds only (no leakage)."""
    return {
        "Baseline (mean)": _pipe(DummyRegressor(strategy="mean")),
        "Linear Regression": _pipe(LinearRegression(), scale=True),
        "Ridge": _pipe(Ridge(random_state=SEED), scale=True),
        "Random Forest": _pipe(RandomForestRegressor(random_state=SEED, n_jobs=-1)),
        "HistGradientBoosting": _pipe(HistGradientBoostingRegressor(random_state=SEED)),
    }


def get_param_grids():
    return {
        "Ridge": {"model__alpha": [0.01, 0.1, 1, 10, 100]},
        "Random Forest": {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [8, 12, 20, None],
            "model__min_samples_leaf": [1, 3, 5],
        },
        "HistGradientBoosting": {
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_iter": [200, 400],
            "model__max_leaf_nodes": [15, 31, 63],
            "model__l2_regularization": [0.0, 1.0],
        },
    }


def tune_and_fit(name, pipe, grid, X, y, n_iter=6, cv_splits=5):
    """Randomised search with TimeSeriesSplit (training always precedes validation)."""
    cv = TimeSeriesSplit(n_splits=cv_splits)
    search = RandomizedSearchCV(pipe, grid, n_iter=n_iter, cv=cv,
                                scoring="neg_root_mean_squared_error",
                                random_state=SEED, n_jobs=-1, refit=True)
    search.fit(X, y)
    return search


def save_model(model, feature_names, name="model.pkl"):
    MODEL_DIR.mkdir(exist_ok=True, parents=True)
    joblib.dump({"model": model, "features": list(feature_names)}, MODEL_DIR / name)


def load_model(name="model.pkl"):
    return joblib.load(MODEL_DIR / name)
