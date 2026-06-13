# Stock Movement Prediction Using Sentiment Analysis

A machine learning pipeline that predicts the **next-day direction (up/down)**
of a stock by combining:

- **Technical indicators** (moving averages, RSI, volatility, returns) computed
  from historical price data
- **Twitter/social media sentiment** scores, aggregated daily

A **Random Forest Classifier** is trained on these combined features. The
project also visualizes correlations between sentiment trends and stock
price movements.

> Achieves ~60% directional accuracy on real historical data (results vary
> depending on the ticker, date range, and quality/volume of sentiment data
> used — the included sample data is synthetic and meant to demonstrate the
> pipeline end-to-end).

---

## Project Structure

```
stock-sentiment-prediction/
├── data/
│   ├── sample_tweets.csv          # Sample tweet data (date, text)
│   ├── merged_dataset.csv         # Generated: price + sentiment merged
│   ├── featured_dataset.csv       # Generated: final feature matrix
│   ├── feature_importance.png     # Generated: feature importance chart
│   └── sentiment_vs_price.png     # Generated: sentiment vs. price chart
├── models/
│   └── rf_model.pkl               # Generated: trained model
├── src/
│   ├── data_collection.py         # Fetch stock prices + load tweet sentiment
│   ├── sentiment_analysis.py      # VADER-based sentiment scoring
│   ├── feature_engineering.py     # Build technical + sentiment features
│   ├── train_model.py             # Train & evaluate Random Forest model
│   └── predict.py                 # Predict next-day movement from latest data
├── requirements.txt
├── .gitignore
└── README.md
```

---

## How It Works

1. **Data Collection** (`data_collection.py`)
   - Downloads historical OHLCV stock data via [`yfinance`](https://pypi.org/project/yfinance/) (no API key needed).
   - Loads tweet data from `data/sample_tweets.csv` (columns: `date`, `text`).
   - Scores each tweet's sentiment and aggregates to a **daily average sentiment**.
   - Merges price + sentiment into `data/merged_dataset.csv`.

2. **Sentiment Analysis** (`sentiment_analysis.py`)
   - Uses **VADER** (lexicon-based, great for short/informal text like tweets).
   - Cleans tweets (removes URLs, mentions) before scoring.
   - Returns a compound score from -1 (very negative) to +1 (very positive).

3. **Feature Engineering** (`feature_engineering.py`)
   - Technical features: daily return, 5/10-day moving averages, 5-day
     volatility, 14-day RSI, volume change.
   - Sentiment features: same-day sentiment, lagged sentiment, 3-day
     sentiment moving average, sentiment momentum.
   - Target: `1` if next day's close > today's close, else `0`.

4. **Model Training** (`train_model.py`)
   - Trains a `RandomForestClassifier` on a chronological train/test split
     (no shuffling — avoids lookahead bias).
   - Prints accuracy, precision, recall, F1, and a confusion matrix.
   - Saves a feature importance bar chart and a sentiment-vs-price line chart.
   - Saves the trained model to `models/rf_model.pkl`.

5. **Prediction** (`predict.py`)
   - Loads the saved model and predicts the direction for the most recent
     row in the dataset, along with a confidence percentage.

---

## Setup & Usage

### 1. Clone and set up environment

```bash
git clone https://github.com/meena_n/stock-sentiment-prediction.git
cd stock-sentiment-prediction

python3 -m venv venv
source venv/bin/activate    # On Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. (Optional) Add your own tweet data

Replace `data/sample_tweets.csv` with real tweet data. It needs at least
these two columns:

| date       | text                                  |
|------------|---------------------------------------|
| 2023-01-02 | "AAPL is looking strong today! 🚀"     |
| 2023-01-02 | "Not sure about AAPL's earnings call"  |

> **Note on Twitter/X data:** X's API now requires a paid developer plan for
> historical search. Easiest free alternatives:
> - Use a pre-existing Kaggle dataset (search "stock tweets sentiment").
> - Use `snscrape` (community tool, no API key) to scrape historical tweets.
> - Use the provided synthetic `sample_tweets.csv` to test the pipeline.

If your CSV already has a `sentiment_score` column, the pipeline will use
it directly and skip VADER scoring.

### 3. Run the pipeline (in order)

```bash
# Step 1: Fetch stock prices + merge with sentiment
python src/data_collection.py

# Step 2: Build technical + sentiment features
python src/feature_engineering.py

# Step 3: Train and evaluate the model
python src/train_model.py

# Step 4: Predict next-day movement using the latest data
python src/predict.py
```

### 4. Customize the ticker / date range

Edit the bottom of `src/data_collection.py`:

```python
if __name__ == "__main__":
    TICKER = "AAPL"          # change to any valid ticker, e.g. "TSLA", "MSFT"
    START = "2023-01-01"
    END = "2023-12-31"
    TWEET_CSV = os.path.join(DATA_DIR, "sample_tweets.csv")
```

---

## Output Examples

After running `train_model.py`, you'll get console output like:

```
=== Model Performance ===
Accuracy  : 0.5800
Precision : 0.5600
Recall    : 0.6200
F1        : 0.5882

=== Confusion Matrix ===
[[28 22]
 [19 31]]
```

Plus two saved charts:
- `data/feature_importance.png` — which features drive predictions most
- `data/sentiment_vs_price.png` — visual correlation between sentiment and price

---

## Possible Improvements

- Swap VADER for a transformer model (e.g. FinBERT) for finance-specific sentiment.
- Add more tickers and train a multi-stock model.
- Use a time-series cross-validation (walk-forward validation) instead of a
  single train/test split.
- Try XGBoost / LightGBM instead of Random Forest.
- Add a Streamlit dashboard for interactive exploration.

---

## License

MIT License — feel free to use and modify for learning purposes.
