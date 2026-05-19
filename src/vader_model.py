import time
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


def predict(text: str) -> dict:

    analyzer = SentimentIntensityAnalyzer()

    score = analyzer.polarity_scores(str(text))["compound"]

    if score >= 0.05:
        sentiment = "positive"
    elif score <= -0.05:
        sentiment = "negative"
    else:
        sentiment = "neutral"

    return {"sentiment": sentiment, "score": round(score, 4)}


def run_inference_vader(df: pd.DataFrame, text_col: str = "clean_text") -> pd.DataFrame:

    t0 = time.time()

    results = df[text_col].apply(predict)

    df = df.copy()
    df["vader_sentiment"] = results.apply(lambda x: x["sentiment"])
    df["vader_score"] = results.apply(lambda x: x["score"])

    elapsed = time.time() - t0
    print(f"Analyse VADER terminée en {elapsed:.2f}s")

    return df