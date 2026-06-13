"""
train_model.py

Trains a Random Forest Classifier to predict next-day stock movement
direction (up/down) using technical indicators + Twitter sentiment
features.

Outputs:
  - Trained model saved to models/rf_model.pkl
  - Evaluation metrics (accuracy, precision, recall, F1, confusion matrix)
  - Feature importance plot saved to data/feature_importance.png
  - Sentiment vs. price correlation plot saved to data/sentiment_vs_price.png
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)


def load_featured_data():
    path = os.path.join(DATA_DIR, "featured_dataset.csv")
    return pd.read_csv(path)


def train_and_evaluate(df: pd.DataFrame, feature_cols: list):
    X = df[feature_cols]
    y = df["target"]

    # Time-series aware split: train on earlier data, test on later data
    # (shuffle=False preserves chronological order — important for stock data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=5,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
    }

    print("=== Model Performance ===")
    for k, v in metrics.items():
        print(f"{k.capitalize():10s}: {v:.4f}")

    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("\n=== Confusion Matrix ===")
    print(confusion_matrix(y_test, y_pred))

    return model, metrics, X_test, y_test, y_pred


def plot_feature_importance(model, feature_cols):
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1]

    plt.figure(figsize=(8, 5))
    plt.bar(range(len(feature_cols)), importances[idx])
    plt.xticks(range(len(feature_cols)), [feature_cols[i] for i in idx], rotation=45, ha="right")
    plt.title("Feature Importance — Random Forest")
    plt.ylabel("Importance")
    plt.tight_layout()
    out_path = os.path.join(DATA_DIR, "feature_importance.png")
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"\nSaved feature importance plot to {out_path}")


def plot_sentiment_vs_price(df: pd.DataFrame):
    fig, ax1 = plt.subplots(figsize=(10, 5))

    ax1.plot(df["Date"], df["Close"], color="tab:blue", label="Close Price")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Close Price", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.tick_params(axis="x", rotation=45)

    ax2 = ax1.twinx()
    ax2.plot(df["Date"], df["avg_sentiment"], color="tab:orange", alpha=0.6, label="Avg Sentiment")
    ax2.set_ylabel("Avg Sentiment", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")

    plt.title("Stock Price vs. Twitter Sentiment Over Time")
    fig.tight_layout()
    out_path = os.path.join(DATA_DIR, "sentiment_vs_price.png")
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"Saved sentiment vs. price plot to {out_path}")


if __name__ == "__main__":
    df = load_featured_data()

    feature_cols = [
        "daily_return", "ma_5", "ma_10", "volatility_5", "rsi_14",
        "volume_change", "avg_sentiment", "sentiment_lag1",
        "sentiment_ma3", "sentiment_momentum",
    ]

    model, metrics, X_test, y_test, y_pred = train_and_evaluate(df, feature_cols)

    plot_feature_importance(model, feature_cols)
    plot_sentiment_vs_price(df)

    model_path = os.path.join(MODEL_DIR, "rf_model.pkl")
    joblib.dump(model, model_path)
    print(f"\nSaved trained model to {model_path}")
