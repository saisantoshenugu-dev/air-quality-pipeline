"""Gradio demo: estimate CO from low-cost sensor readings.  Run: python app/app.py"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import gradio as gr
import numpy as np
import pandas as pd
from src.train import load_model

bundle = load_model()
model, cols = bundle["model"], bundle["features"]
SENSORS = ["PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)", "PT08.S4(NO2)", "PT08.S5(O3)", "T", "RH", "AH"]


def predict_co(s1, s2, s3, s4, s5, temp, rh, ah, hour, weekday):
    row = pd.DataFrame([{c: np.nan for c in cols}])   # lag features -> median-imputed
    row.loc[0, SENSORS] = [s1, s2, s3, s4, s5, temp, rh, ah]
    row.loc[0, "hour_sin"] = np.sin(2 * np.pi * hour / 24)
    row.loc[0, "hour_cos"] = np.cos(2 * np.pi * hour / 24)
    row.loc[0, "dayofweek"] = weekday
    row.loc[0, "is_weekend"] = int(weekday >= 5)
    return f"{model.predict(row[cols])[0]:.2f} mg/m³"


demo = gr.Interface(
    fn=predict_co,
    inputs=[gr.Number(1100, label="PT08.S1 (CO sensor)"), gr.Number(950, label="PT08.S2 (NMHC sensor)"),
            gr.Number(800, label="PT08.S3 (NOx sensor)"), gr.Number(1450, label="PT08.S4 (NO2 sensor)"),
            gr.Number(1050, label="PT08.S5 (O3 sensor)"), gr.Number(15, label="Temperature (°C)"),
            gr.Number(50, label="Relative humidity (%)"), gr.Number(1.0, label="Absolute humidity"),
            gr.Slider(0, 23, value=18, step=1, label="Hour of day"),
            gr.Slider(0, 6, value=2, step=1, label="Weekday (0 = Mon)")],
    outputs=gr.Textbox(label="Estimated CO concentration"),
    title="Air-quality soft sensor", description="Estimates CO(GT) from low-cost sensor readings.")

if __name__ == "__main__":
    demo.launch()
