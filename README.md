# Stock Movement Prediction Using Sentiment Analysis

Predicts next-day stock direction (up/down) by combining technical indicators with daily social-media sentiment scores.

A Random Forest classifier is trained on the combined feature set. The pipeline also produces feature-importance and sentiment-vs-price visualizations.

## Pipeline

1. **Data collection** — Historical OHLCV via yfinance + daily aggregated tweet sentiment
2. **Sentiment scoring** — VADER (or pre-scored column) on cleaned text
3. **Feature engineering** — Returns, moving averages, RSI, volatility, lagged and momentum sentiment
4. **Training** — Chronological train/test split (no shuffling) + evaluation metrics
5. **Prediction** — Next-day direction and confidence from the latest row

## Quick start

```bash
git clone https://github.com/meenanoolu/stock-sentiment-prediction.git
cd stock-sentiment-prediction
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python src/data_collection.py
python src/feature_engineering.py
python src/train_model.py
python src/predict.py
```

Customize ticker and date range at the bottom of `src/data_collection.py`.

## Tech stack

Python · yfinance · VADER · scikit-learn · pandas · matplotlib

## License

MIT
