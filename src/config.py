"""Project-wide settings. Everything is relative to the repo root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "AirQualityUCI.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
REPORT_DIR = ROOT / "reports"

DATA_URL = "https://archive.ics.uci.edu/static/public/360/air+quality.zip"

SEED = 42
TARGET = "CO(GT)"

# Low-cost metal-oxide sensor responses + weather: the "soft sensor" inputs.
# Reference-analyser columns (C6H6, NOx, NO2 ground truth) are deliberately
# excluded: the goal is to estimate CO from cheap sensors alone.
SENSOR_COLS = ["PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)",
               "PT08.S4(NO2)", "PT08.S5(O3)"]
WEATHER_COLS = ["T", "RH", "AH"]
BASE_FEATURES = SENSOR_COLS + WEATHER_COLS

TRAIN_FRAC, VAL_FRAC = 0.70, 0.15   # remaining 0.15 = test
