"""
data_collection.py

Collects historical stock price data and merges it with sentiment scores.

NOTE ON TWITTER DATA:
Twitter's API (now X API) requires a paid developer account for historical
search, so this script is built to work with EITHER:
  1. A CSV of tweets you already have (recommended, see data/sample_tweets.csv)
  2. Synthetic/sample sentiment data generated for demo purposes

Stock price data is fetched live using yfinance (free, no API key needed).
"""

import pandas as pd
import yfinance as yf
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def fetch_stock_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Fetch historical OHLCV data for a given ticker using yfinance.

    Args:
        ticker: Stock ticker symbol, e.g. "AAPL"
        start: Start date "YYYY-MM-DD"
        end: End date "YYYY-MM-DD"

    Returns:
        DataFrame with Date, Open, High, Low, Close, Volume columns
    """
    df = yf.download(ticker, start=start, end=end, progress=False)
    df.reset_index(inplace=True)
    # Flatten multi-index columns if present (yfinance sometimes returns these)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if c[1] == "" else c[0] for c in df.columns]

    if df.empty or "Date" not in df.columns:
        raise RuntimeError(
            f"No data returned for ticker '{ticker}'. Check your internet "
            "connection and that the ticker symbol is correct."
        )

    df["Date"] = pd.to_datetime(df["Date"]).dt.date
    return df[["Date", "Open", "High", "Low", "Close", "Volume"]]


def load_tweet_sentiment(csv_path: str) -> pd.DataFrame:
    """
    Load a CSV of tweets with sentiment already scored, or raw tweets to be scored.

    Expected columns (flexible):
        - date (YYYY-MM-DD)
        - text (tweet text) -- optional if sentiment_score already present
        - sentiment_score (float, -1 to 1) -- optional, will be computed if missing

    Returns:
        DataFrame with date and sentiment_score columns
    """
    df = pd.read_csv(csv_path)
    df.columns = [c.lower().strip() for c in df.columns]

    if "sentiment_score" not in df.columns:
        from sentiment_analysis import score_text_batch
        df["sentiment_score"] = score_text_batch(df["text"].astype(str).tolist())

    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df[["date", "sentiment_score"]]


def aggregate_daily_sentiment(tweet_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-tweet sentiment into a single daily average sentiment score.
    """
    daily = tweet_df.groupby("date", as_index=False)["sentiment_score"].mean()
    daily.rename(columns={"sentiment_score": "avg_sentiment"}, inplace=True)
    return daily


def build_merged_dataset(ticker: str, start: str, end: str, tweet_csv: str) -> pd.DataFrame:
    """
    Build the final merged dataset of stock prices + daily sentiment.

    Returns a DataFrame ready for feature engineering, saved to
    data/merged_dataset.csv
    """
    price_df = fetch_stock_data(ticker, start, end)
    tweet_df = load_tweet_sentiment(tweet_csv)
    daily_sentiment = aggregate_daily_sentiment(tweet_df)

    merged = price_df.merge(daily_sentiment, left_on="Date", right_on="date", how="left")
    merged.drop(columns=["date"], inplace=True)

    # Fill days with no tweets using forward-fill, then 0 for any remaining
    merged["avg_sentiment"] = merged["avg_sentiment"].ffill().fillna(0)

    out_path = os.path.join(DATA_DIR, "merged_dataset.csv")
    merged.to_csv(out_path, index=False)
    print(f"Saved merged dataset to {out_path} ({len(merged)} rows)")
    return merged


if __name__ == "__main__":
    TICKER = "AAPL"
    START = "2023-01-01"
    END = "2023-12-31"
    TWEET_CSV = os.path.join(DATA_DIR, "sample_tweets.csv")

    build_merged_dataset(TICKER, START, END, TWEET_CSV)
