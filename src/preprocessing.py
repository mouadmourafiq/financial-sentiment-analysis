import re
import pandas as pd
from pathlib import Path
 
def clean_text(text: str) -> str | None:
    text = str(text)

    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"[^\w\s\$\%\.\,\!\?\-]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.lower()

    if not text or text in {"nan", "none", "null"}:
        return None

    return text


def clean_for_finbert(text: str, max_words: int = 400) -> str | None:
    text = str(text)

    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()
    if len(words) > max_words:
        text = " ".join(words[:max_words])

    if not text or text in {"nan", "none", "null"}:
        return None

    return text