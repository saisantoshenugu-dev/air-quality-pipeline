"""Feature engineering. Everything here is causal (uses past/current rows only)."""
import numpy as np
import pandas as pd

from .config import BASE_FEATURES, SENSOR_COLS, TARGET


def add_time_features(df):
    out = df.copy()
    h = out.index.hour
    out["hour_sin"] = np.sin(2 * np.pi * h / 24)
    out["hour_cos"] = np.cos(2 * np.pi * h / 24)
    out["dayofweek"] = out.index.dayofweek
    out["is_weekend"] = (out.index.dayofweek >= 5).astype(int)
    return out


def add_lag_features(df, lags=(1, 3), cols=SENSOR_COLS):
    """Past sensor readings (1h and 3h ago). Never lags of the target."""
    out = df.copy()
    for lag in lags:
        for c in cols:
            out[f"{c}_lag{lag}"] = out[c].shift(lag)
    return out


def build_features(df):
    """Full feature table. Call on the WHOLE series (so lags cross split
    boundaries correctly) *before* splitting; lags only look backwards."""
    out = add_time_features(df)
    out = add_lag_features(out)
    return out


def feature_columns(df):
    return [c for c in df.columns if c != TARGET and
            (c in BASE_FEATURES or c.startswith("hour_") or c in
             ("dayofweek", "is_weekend") or "_lag" in c)]
