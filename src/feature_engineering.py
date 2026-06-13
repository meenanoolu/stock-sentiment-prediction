"""
feature_engineering.py

Builds features for the stock movement prediction model from the merged
price + sentiment dataset:
  - Technical indicators (returns, moving averages, volatility, RSI)
  - Sentiment-based features (sentiment momentum, lagged sentiment)
  - Target label: next-day direction (1 = up, 0 = down/flat)
"""

import pandas as pd
import numpy as np


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute the Relative Strength Index (RSI) for a price series."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window=period, min_periods=1).mean()
    avg_loss = loss.rolling(window=period, min_periods=1).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)  # neutral RSI where undefined


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Take the merged price + sentiment DataFrame and return a feature
    matrix + target column, ready for model training.

    Expected input columns: Date, Open, High, Low, Close, Volume, avg_sentiment
    """
    df = df.copy()
    df.sort_values("Date", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # --- Price-based features ---
    df["daily_return"] = df["Close"].pct_change()
    df["ma_5"] = df["Close"].rolling(window=5).mean()
    df["ma_10"] = df["Close"].rolling(window=10).mean()
    df["volatility_5"] = df["daily_return"].rolling(window=5).std()
    df["rsi_14"] = compute_rsi(df["Close"], period=14)
    df["volume_change"] = df["Volume"].pct_change()

    # --- Sentiment-based features ---
    df["sentiment_lag1"] = df["avg_sentiment"].shift(1)
    df["sentiment_ma3"] = df["avg_sentiment"].rolling(window=3).mean()
    df["sentiment_momentum"] = df["avg_sentiment"] - df["sentiment_lag1"]

    # --- Target: next-day direction (1 = price goes up, 0 = down/flat) ---
    df["target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

    feature_cols = [
        "daily_return", "ma_5", "ma_10", "volatility_5", "rsi_14",
        "volume_change", "avg_sentiment", "sentiment_lag1",
        "sentiment_ma3", "sentiment_momentum",
    ]

    df.dropna(subset=feature_cols + ["target"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    return df, feature_cols


if __name__ == "__main__":
    import os
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "merged_dataset.csv")
    df = pd.read_csv(data_path)
    featured_df, feature_cols = build_features(df)
    out_path = os.path.join(os.path.dirname(__file__), "..", "data", "featured_dataset.csv")
    featured_df.to_csv(out_path, index=False)
    print(f"Saved featured dataset to {out_path}")
    print(f"Feature columns: {feature_cols}")
    print(featured_df[feature_cols + ['target']].head())
