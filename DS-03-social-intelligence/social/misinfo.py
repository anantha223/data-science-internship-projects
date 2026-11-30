"""Baseline classifier on LIAR statements: TF-IDF + logistic regression.

LIAR's six labels are grouped into two: pants-fire, false, barely-true -> 1 (misleading);
half-true, mostly-true, true -> 0. It uses the statement text only. It learns wording
patterns and does NOT check facts.
"""
import csv

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline

LABELS = {"pants-fire": 1, "false": 1, "barely-true": 1, "half-true": 0, "mostly-true": 0, "true": 0}


def load(path):
    df = pd.read_csv(path, sep="\t", header=None, quoting=csv.QUOTE_NONE)
    out = pd.DataFrame({"text": df[2], "label": df[1].map(LABELS)}).dropna()
    return out.astype({"label": int})


def train(df):
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                          LogisticRegression(C=1.0, max_iter=2000))
    return model.fit(df.text, df.label)


def evaluate(model, train_df, test_df):
    pred = model.predict(test_df.text)
    dummy = DummyClassifier(strategy="most_frequent").fit(train_df.text, train_df.label)
    base = dummy.predict(test_df.text)
    return {"train_rows": len(train_df), "test_rows": len(test_df),
            "accuracy": accuracy_score(test_df.label, pred),
            "macro_f1": f1_score(test_df.label, pred, average="macro"),
            "roc_auc": roc_auc_score(test_df.label, model.predict_proba(test_df.text)[:, 1]),
            "majority_baseline_accuracy": accuracy_score(test_df.label, base),
            "majority_baseline_macro_f1": f1_score(test_df.label, base, average="macro"),
            "confusion_matrix": confusion_matrix(test_df.label, pred).tolist()}
