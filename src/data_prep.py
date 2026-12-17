"""Loading and cleaning the UCI Air Quality dataset."""
import io
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from .config import DATA_URL, RAW_PATH, TARGET


def download_data(path=RAW_PATH, url=DATA_URL):
    """Download the dataset from UCI (so anyone can reproduce it) and save as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    name = [n for n in z.namelist() if n.endswith(".csv")][0]
    raw = z.read(name).decode("utf-8-sig")
    # The UCI csv is ';'-separated with ',' decimals; normalise it to ',' / '.'
    df = pd.read_csv(io.StringIO(raw), sep=";", decimal=",")
    df.to_csv(path, index=False)
    return path


def load_raw(path=RAW_PATH):
    """Read the raw csv. Downloads it first if it is missing."""
    if not path.exists():
        download_data(path)
    return pd.read_csv(path, encoding="utf-8-sig")


def clean_data(df):
    """Return a time-indexed, cleaned frame.

    - drop empty trailing columns/rows
    - parse Date + Time into a DatetimeIndex (month-first, as in this file)
    - convert the -200 missing-value code to NaN
    - drop NMHC(GT) (~90% missing, unusable)
    - sort chronologically, remove duplicate timestamps
    """
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")].dropna(how="all").copy()
    ts = pd.to_datetime(df["Date"] + " " + df["Time"],
                        format="%m/%d/%Y %H:%M:%S")
    df = df.drop(columns=["Date", "Time"]).set_index(ts.rename("datetime"))
    df = df.replace(-200, np.nan)
    df = df.drop(columns=["NMHC(GT)"])
    df = df[~df.index.duplicated()].sort_index()
    return df


def prepare_modelling_frame(df, gap_limit=3):
    """Fill short sensor gaps causally and drop rows with no target.

    Forward-fill (limit = gap_limit hours) only uses past values, so it cannot
    leak future information. Longer gaps are handled by the imputer inside the
    model pipeline, which is fitted on the training data only.
    """
    df = df.copy()
    feature_like = [c for c in df.columns if c != TARGET]
    df[feature_like] = df[feature_like].ffill(limit=gap_limit)
    return df.dropna(subset=[TARGET])


def chronological_split(df, train_frac, val_frac):
    """Split by time (no shuffling) into train / validation / test."""
    n = len(df)
    i, j = int(n * train_frac), int(n * (train_frac + val_frac))
    return df.iloc[:i], df.iloc[i:j], df.iloc[j:]
