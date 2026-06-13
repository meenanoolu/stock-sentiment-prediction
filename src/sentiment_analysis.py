"""
sentiment_analysis.py

Computes sentiment scores for tweet/text data using VADER
(Valence Aware Dictionary and sEntiment Reasoner) — a lexicon-based
sentiment analyzer that works well on short, informal text like tweets
and requires no training or API key.

If you'd prefer a transformer-based model (e.g. for higher accuracy),
swap score_text() to use a HuggingFace pipeline instead — an alternate
implementation is included below (commented out) for reference.
"""

from typing import List
import re

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_analyzer = SentimentIntensityAnalyzer()


def clean_tweet(text: str) -> str:
    """Basic tweet cleaning: remove URLs, mentions, and extra whitespace."""
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def score_text(text: str) -> float:
    """
    Return a compound sentiment score in [-1, 1] for a single piece of text.
    Positive = bullish sentiment, Negative = bearish sentiment.
    """
    cleaned = clean_tweet(text)
    scores = _analyzer.polarity_scores(cleaned)
    return scores["compound"]


def score_text_batch(texts: List[str]) -> List[float]:
    """Score a list of texts, returning a list of compound sentiment scores."""
    return [score_text(t) for t in texts]


# ---------------------------------------------------------------------------
# OPTIONAL: Transformer-based sentiment (more accurate, slower, needs internet
# to download model weights on first run). Uncomment to use instead of VADER.
# ---------------------------------------------------------------------------
#
# from transformers import pipeline
#
# _sentiment_pipeline = pipeline(
#     "sentiment-analysis",
#     model="distilbert-base-uncased-finetuned-sst-2-english"
# )
#
# def score_text_transformer(text: str) -> float:
#     result = _sentiment_pipeline(clean_tweet(text)[:512])[0]
#     score = result["score"]
#     return score if result["label"] == "POSITIVE" else -score


if __name__ == "__main__":
    samples = [
        "I love this stock, it's going to the moon! 🚀",
        "This company is a disaster, selling all my shares.",
        "Not sure what to think about $AAPL today.",
    ]
    for s in samples:
        print(f"{s!r} -> {score_text(s):.3f}")
