# eval_saved_model.py

import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import classification_report, confusion_matrix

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

        n_utts = X["n_utts"].to_numpy() if "n_utts" in X.columns else np.zeros(n, dtype=float)
        n_tokens = (X["n_tokens"].to_numpy() if "n_tokens" in X.columns
                    else np.fromiter((len(t.split()) for t in texts), dtype=float, count=n))
        avg_len = (X["avg_len"].to_numpy() if "avg_len" in X.columns
                   else np.divide(n_tokens, np.maximum(1.0, n_utts)))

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

def load_df(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ["label", "text"]:
        if col not in df.columns:
            raise ValueError(f"{path} must include 'label' and 'text'")
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="split/ENNI_test.text.csv")
    ap.add_argument("--model", default="new_model.joblib")
    args = ap.parse_args()

    df_te = load_df(args.test)
    model = joblib.load(args.model)  # 커스텀 클래스 정의 후 로드해야 함

    y_true = df_te["label"].values
    y_pred = model.predict(df_te)

    print(" TEST performance")
    print(classification_report(y_true, y_pred, digits=4))
    cm = confusion_matrix(y_true, y_pred, labels=["SLI", "TD"])
    print("\n Confusion Matrix (rows=true, cols=pred) [SLI, TD]:\n", cm)

if __name__ == "__main__":
    main()
