import time
import pandas as pd
from textblob import TextBlob

t0 = time.time()

POSITIVE_THRESHOLD =  0.05
NEGATIVE_THRESHOLD = -0.05

def get_sentiment(text: str) -> str:
    polarity = TextBlob(str(text)).sentiment.polarity
    if polarity > POSITIVE_THRESHOLD:
        return "positive"
    elif polarity < NEGATIVE_THRESHOLD:
        return "negative"
    return "neutral"
def get_score(text: str) -> float:
    return round(TextBlob(str(text)).sentiment.polarity, 4)

def predict(text: str) -> dict:

    polarity = TextBlob(str(text)).sentiment.polarity
    if polarity > POSITIVE_THRESHOLD:
        sentiment = "positive"
    elif polarity < NEGATIVE_THRESHOLD:
        sentiment = "negative"
    else:
        sentiment = "neutral"
    return {"sentiment": sentiment, "score": round(polarity, 4)}

def run_inference(df: pd.DataFrame, text_col: str = "clean_text") -> pd.DataFrame:

    t0 = time.time()
 
    results = df[text_col].apply(predict)
    df = df.copy()
    df["textblob_sentiment"] = results.apply(lambda x: x["sentiment"])
    df["textblob_score"]     = results.apply(lambda x: x["score"])
 
    elapsed = time.time() - t0
    print("Analyse terminée")
    return df