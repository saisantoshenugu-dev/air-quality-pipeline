# Air-quality soft sensor: estimating CO from low-cost sensors

M516 Business Project in Big Data & AI: end-to-end ML pipeline (EDA → cleaning/features → modelling → evaluation → demo).

**Problem:** regression. Estimate hourly CO concentration (`CO(GT)`, mg/m³) from five cheap metal-oxide sensors plus temperature/humidity, so that an inexpensive sensor box could stand in for a reference analyser.

**Dataset:** UCI *Air Quality* (De Vito et al., 2008), 9,357 hourly rows, Mar 2004 – Apr 2005, CC BY 4.0.
https://www.kaggle.com/code/berkertopuz/uci-air-quality-eda/input
The pipeline downloads it automatically if `data/raw/AirQualityUCI.csv` is missing (`src/data_prep.py::download_data`).

## Results (test set, mid-Feb → Apr 2005, used once)
| Model | RMSE | MAE | R² |
|---|---|---|---|
| Random Forest (final, chosen on validation) | 0.461 | 0.302 | 0.869 |
| Linear Regression | 0.451 | 0.320 | 0.875 |
| Baseline (mean) | 1.303 | 1.053 | -0.045 |

A simple linear calibration is almost as good as the Random Forest. See `notebooks/04_evaluation_demo.ipynb` for the discussion.

## Repo layout
```
data/raw/          original csv          data/processed/  train/val/test splits
notebooks/         01_eda, 02_preprocessing_features, 03_modelling, 04_evaluation_demo
src/               config, data_prep, features, train, evaluate (reusable code)
app/app.py         Gradio demo           models/model.pkl  saved model
reports/           model_comparison.csv and figures/
run_pipeline.py    runs everything end to end without notebooks
```

## Run it
**Google Colab:** **Google Colab:** [Open notebook 01 in Google Colab](https://colab.research.google.com/github/saisantoshenugu-dev/air-quality-pipeline/blob/main/notebooks/01_eda.ipynb) (Badge: `https://colab.research.google.com/github/https://colab.research.google.com/github/saisantoshenugu-dev/air-quality-pipeline/blob/main/notebooks/01_eda.ipynb/air-quality-pipeline/blob/main/notebooks/01_eda.ipynb`)

**Locally:**
```bash
pip install -r requirements.txt
python run_pipeline.py          # or run the notebooks in order 01 → 04
python app/app.py               # live demo
```

## Key design decisions
- **Chronological 70/15/15 split**, no shuffling; sensor drift means random splits would overstate performance.
- Imputer/scaler live inside sklearn `Pipeline`s, so they are fitted on training data only (no leakage).
- Hyper-parameter search uses `TimeSeriesSplit`; model chosen on validation, test touched once.
- Reference gas columns (C6H6, NOx, NO2 ground truth) excluded as features; they come from the expensive analyser the model is meant to replace.
- Random seed `42` everywhere.

## Video
<add link here>
