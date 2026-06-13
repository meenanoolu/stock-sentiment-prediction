"""
predict.py

Loads the trained Random Forest model and predicts next-day movement
direction for the most recent row of data.

Usage:
    python src/predict.py
"""

import os
import joblib
import pandas as pd

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
MODEL_PATH = os.path.join(BASE_DIR, "models", "rf_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data", "featured_dataset.csv")

FEATURE_COLS = [
    "daily_return", "ma_5", "ma_10", "volatility_5", "rsi_14",
    "volume_change", "avg_sentiment", "sentiment_lag1",
    "sentiment_ma3", "sentiment_momentum",
]


def predict_latest():
    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(DATA_PATH)

    latest_row = df.iloc[[-1]][FEATURE_COLS]
    pred = model.predict(latest_row)[0]
    proba = model.predict_proba(latest_row)[0]

    direction = "UP" if pred == 1 else "DOWN"
    confidence = proba[pred] * 100

    print(f"Latest date in dataset: {df.iloc[-1]['Date']}")
    print(f"Predicted next-day movement: {direction}")
    print(f"Confidence: {confidence:.2f}%")
    return direction, confidence


if __name__ == "__main__":
    predict_latest()
