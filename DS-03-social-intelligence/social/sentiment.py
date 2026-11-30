"""Multilingual sentiment with XLM-RoBERTa. The model downloads from Hugging Face on first use."""
import pandas as pd

MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"


def transformer_scorer():
    from transformers import pipeline
    clf = pipeline("sentiment-analysis", model=MODEL)

    def score(texts):
        sign = {"positive": 1, "neutral": 0, "negative": -1}
        return [sign[o["label"].lower()] * o["score"]
                for o in clf(list(texts), truncation=True, batch_size=16)]
    return score


def daily_trend(df):
    """df needs 'created_at' and 'sentiment' columns."""
    day = pd.to_datetime(df["created_at"]).dt.date
    return df.groupby(day)["sentiment"].agg(["mean", "count"]).reset_index(names="day")
