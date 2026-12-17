"""Metrics and plots."""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .config import FIG_DIR, SEED


def regression_metrics(y_true, y_pred):
    return {"RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAE": float(mean_absolute_error(y_true, y_pred)),
            "R2": float(r2_score(y_true, y_pred))}


def _save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight")


def plot_pred_vs_actual(y_true, y_pred, title, fname):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(y_true, y_pred, s=8, alpha=0.4)
    lim = [0, max(y_true.max(), y_pred.max())]
    ax.plot(lim, lim, "r--", lw=1)
    ax.set(xlabel="Actual CO (mg/m³)", ylabel="Predicted CO (mg/m³)", title=title)
    _save(fig, fname)
    return fig


def plot_residuals(y_true, y_pred, fname):
    res = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(y_pred, res, s=8, alpha=0.4)
    axes[0].axhline(0, color="r", ls="--", lw=1)
    axes[0].set(xlabel="Predicted CO", ylabel="Residual", title="Residuals vs predicted")
    axes[1].hist(res, bins=40)
    axes[1].set(xlabel="Residual", title="Residual distribution")
    _save(fig, fname)
    return fig


def plot_test_timeseries(y_true, y_pred, fname, n=24 * 21):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(y_true.index[:n], y_true.values[:n], label="Actual", lw=1.2)
    ax.plot(y_true.index[:n], y_pred[:n], label="Predicted", lw=1.2)
    ax.set(ylabel="CO (mg/m³)", title="First 3 weeks of the test period")
    ax.legend()
    _save(fig, fname)
    return fig


def plot_permutation_importance(model, X, y, fname, top=15):
    r = permutation_importance(model, X, y, n_repeats=10, random_state=SEED,
                               scoring="neg_root_mean_squared_error", n_jobs=-1)
    imp = pd.Series(r.importances_mean, index=X.columns).sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(7, 5))
    imp.plot.barh(ax=ax)
    ax.set(xlabel="Increase in RMSE when shuffled", title="Permutation importance (test set)")
    _save(fig, fname)
    return fig, imp.sort_values(ascending=False)


def error_by_group(y_true, y_pred, groups):
    d = pd.DataFrame({"abs_err": np.abs(y_true - y_pred), "g": groups})
    return d.groupby("g")["abs_err"].agg(["mean", "count"]).rename(columns={"mean": "MAE"})
