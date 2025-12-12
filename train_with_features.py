# -*- coding: utf-8 -*-

import argparse
from dataclasses import dataclass
import joblib
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, f1_score

SEED = 42


def load_df(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ["label", "text"]:
        if col not in df.columns:
            raise ValueError(f"{path} must include 'label' and 'text'")
    return df


def drop_empty_text(df: pd.DataFrame) -> pd.DataFrame:
    m = df["text"].fillna("").str.strip().str.len() > 0
    dropped = len(df) - m.sum()
    if dropped > 0:
        print(f" Dropped {dropped} empty texts for training safety")
    return df[m].copy()


class DataFrameTextSelector(BaseEstimator, TransformerMixin):
    def __init__(self, key="text"):
        self.key = key

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def transform(self, X):
        arr = X[self.key].fillna("").astype(str).to_numpy()
        lens = np.fromiter((len(s) for s in arr), dtype=np.int64, count=len(arr))
        arr = np.where(lens == 0, "<empty>", arr)
        return arr


class LengthStats(BaseEstimator, TransformerMixin):
    def __init__(self, text_col="text"):
        self.text_col = text_col

    def fit(self, X, y=None):
        self.n_features_ = 5
        return self

    def transform(self, X):
        texts = X[self.text_col].fillna("").astype(str).values
        n = len(texts)

        if "n_utts" in X.columns:
            n_utts = X["n_utts"].to_numpy()
        else:
            n_utts = np.zeros(n, dtype=float)

        if "n_tokens" in X.columns:
            n_tokens = X["n_tokens"].to_numpy()
        else:
            n_tokens = np.fromiter((len(t.split()) for t in texts), dtype=float, count=n)

        if "avg_len" in X.columns:
            avg_len = X["avg_len"].to_numpy()
        else:
            avg_len = np.divide(n_tokens, np.maximum(1.0, n_utts))

        ttr_vals = np.empty(n, dtype=float)
        punct_ratio = np.empty(n, dtype=float)
        puncts = ",.;:!?"
        for i, t in enumerate(texts):
            toks = t.split()
            ttr_vals[i] = (len(set(map(str.lower, toks))) / len(toks)) if toks else 0.0
            punct_count = sum(t.count(c) for c in puncts)
            punct_ratio[i] = punct_count / max(1, len(t))

        feats = np.vstack([
            np.log1p(n_utts),
            np.log1p(n_tokens),
            np.sqrt(np.maximum(0.0, avg_len)),
            ttr_vals,
            punct_ratio,
        ]).T.astype(float)
        return feats


def build_pipeline():
    word_branch = Pipeline([
        ("select", DataFrameTextSelector("text")),
        ("tfidf_w", TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.98,
            token_pattern=r"(?u)\b\w+\b",
            sublinear_tf=True
        ))
    ])
    char_branch = Pipeline([
        ("select", DataFrameTextSelector("text")),
        ("tfidf_c", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=1,
            sublinear_tf=True
        ))
    ])
    stats_branch = Pipeline([
        ("stats", LengthStats("text"))
    ])

    feats = FeatureUnion([
        ("word", word_branch),
        ("char", char_branch),
        ("stats", stats_branch),
    ])

    clf = LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        solver="liblinear",
        random_state=SEED
    )

    pipe = Pipeline([
        ("feats", feats),
        ("clf", clf),
    ])
    return pipe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="split/ENNI_train.text.csv")
    ap.add_argument("--dev",   default="split/ENNI_dev.text.csv")
    ap.add_argument("--out",   default="new_model.joblib")
    args = ap.parse_args()

    df_tr = load_df(args.train)
    df_dev = load_df(args.dev)

    df_tr = drop_empty_text(df_tr)
    df_dev = drop_empty_text(df_dev)

    X_tr, y_tr = df_tr, df_tr["label"].values
    X_dev, y_dev = df_dev, df_dev["label"].values

    pipe = build_pipeline()

    grid = {
        "feats__word__tfidf_w__ngram_range": [(1, 1), (1, 2)],
        "clf__C": [0.1, 1.0, 3.0, 10.0],
    }

    gs = GridSearchCV(
        estimator=pipe,
        param_grid=grid,
        scoring="f1_macro",
        cv=3,
        n_jobs=-1,
        verbose=1,
        error_score="raise"
    )

    gs.fit(X_tr, y_tr)
    print("Best params:", gs.best_params_)

    y_pred_dev = gs.predict(X_dev)
    print("\nDEV performance")
    print(classification_report(y_dev, y_pred_dev, digits=4))
    print("DEV f1_macro:", f1_score(y_dev, y_pred_dev, average="macro"))

    df_full = pd.concat([df_tr, df_dev], ignore_index=True)
    X_full, y_full = df_full, df_full["label"].values

    best = gs.best_estimator_
    best.fit(X_full, y_full)

    joblib.dump(best, args.out)
    print(f"\nSaved model → {args.out}")


if __name__ == "__main__":
    main()
