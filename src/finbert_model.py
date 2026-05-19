import time
import pandas as pd
import torch

from transformers import pipeline


device = 0 if torch.cuda.is_available() else -1

print("GPU disponible :", torch.cuda.is_available())


classifier = pipeline(
    "sentiment-analysis",
    model="ProsusAI/finbert",
    device=device
)


def predict(text: str) -> dict:

    result = classifier(str(text))[0]

    sentiment = result["label"].lower()
    score = round(result["score"], 4)

    return {
        "sentiment": sentiment,
        "score": score
    }


def run_inference_finbert(
    df: pd.DataFrame,
    text_col: str = "clean_text") -> pd.DataFrame:

    t0 = time.time()

    results = df[text_col].apply(predict)

    df = df.copy()

    df["finbert_sentiment"] = results.apply(
        lambda x: x["sentiment"]
    )

    df["finbert_score"] = results.apply(
        lambda x: x["score"]
    )

    elapsed = time.time() - t0

    print(f"Analyse FinBERT terminée en {elapsed:.2f}s")

    return df