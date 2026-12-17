"""Run the whole pipeline end to end (same logic as notebooks 02-04)."""
import warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import numpy as np, pandas as pd
from src.config import *
from src.data_prep import load_raw, clean_data, prepare_modelling_frame, chronological_split
from src.features import build_features, feature_columns
from src.train import get_models, get_param_grids, tune_and_fit, save_model
from src.evaluate import *

np.random.seed(SEED)
df = prepare_modelling_frame(clean_data(load_raw()))
feat = build_features(df); cols = feature_columns(feat)
feat = feat.dropna(subset=[TARGET])
tr, va, te = chronological_split(feat, TRAIN_FRAC, VAL_FRAC)

rows, fitted = [], {}
for name, pipe in get_models().items():
    grid = get_param_grids().get(name)
    if grid:
        s = tune_and_fit(name, pipe, grid, tr[cols], tr[TARGET], n_iter=6)
        pipe, params, cv = s.best_estimator_, s.best_params_, -s.best_score_
    else:
        pipe.fit(tr[cols], tr[TARGET]); params, cv = {}, np.nan
    m = regression_metrics(va[TARGET], pipe.predict(va[cols]))
    rows.append({"model": name, "cv_rmse": cv, **{f"val_{k}": v for k, v in m.items()}, "params": params})
    fitted[name] = pipe
res = pd.DataFrame(rows).sort_values("val_RMSE"); res.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
print(res.drop(columns="params").round(3).to_string(index=False))
best = res.iloc[0]["model"]; print("best:", best, res.iloc[0]["params"])

# refit best on train+val, evaluate once on test
final = get_models()[best].set_params(**{k: v for k, v in res.iloc[0]["params"].items()})
trva = pd.concat([tr, va]); final.fit(trva[cols], trva[TARGET])
pred = final.predict(te[cols]); y = te[TARGET]
print("TEST", {k: round(v, 3) for k, v in regression_metrics(y, pred).items()})
for n in ["Baseline (mean)", "Linear Regression"]:
    mm = get_models()[n].fit(trva[cols], trva[TARGET]); print("TEST", n, {k: round(v,3) for k,v in regression_metrics(y, mm.predict(te[cols])).items()})
save_model(final, cols)
plot_pred_vs_actual(y, pred, f"{best}: test set", "pred_vs_actual.png")
plot_residuals(y, pred, "residuals.png")
plot_test_timeseries(y, pred, "test_timeseries.png")
fig, imp = plot_permutation_importance(final, te[cols], y, "permutation_importance.png"); print(imp.head(8).round(3).to_dict())
print(error_by_group(y, pred, te.index.hour).round(2).T.to_string())
bins = pd.cut(y, [0, 1, 2, 3, 5, 15]); print(error_by_group(y, pred, bins).round(2).to_string())
print("mean bias (actual-pred):", round((y-pred).mean(),3), " high CO >5 mean pred/actual:", pred[y>5].mean().round(2), y[y>5].mean().round(2), (y>5).sum())
print(error_by_group(y, pred, te.index.to_period("M")).round(2).to_string())
