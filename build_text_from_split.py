# new_src/build_text_from_split.py

from pathlib import Path
import argparse
import pandas as pd
from utils import extract_utterances

def build_doc(cha_path: str, speakers=("CHI",)) -> dict:
    utts = extract_utterances(cha_path, list(speakers))
    texts = [u.clean_text for u in utts if u.clean_text]
    text = " ".join(texts)
    n_utts = len(texts)
    n_tokens = len(text.split())
    avg_len = (n_tokens / n_utts) if n_utts > 0 else 0.0
    return {
        "filename": cha_path,
        "text": text,
        "n_utts": n_utts,
        "n_tokens": n_tokens,
        "avg_len": avg_len,
    }

def process_split(split_csv: str, out_csv: str):
    df = pd.read_csv(split_csv)
    rows = []
    for _, r in df.iterrows():
        row = build_doc(r["filename"], speakers=("CHI",))
        row["label"] = r["group"]
        rows.append(row)
    out = pd.DataFrame(rows, columns=["filename","label","text","n_utts","n_tokens","avg_len"])
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    print(f"Saved: {out_csv} (n={len(out)})")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="split/ENNI_train.csv")
    ap.add_argument("--dev",   default="split/ENNI_dev.csv")
    ap.add_argument("--test",  default="split/ENNI_test.csv")
    args = ap.parse_args()

    process_split(args.train, "split/ENNI_train.text.csv")
    process_split(args.dev,   "split/ENNI_dev.text.csv")
    process_split(args.test,  "split/ENNI_test.text.csv")

if __name__ == "__main__":
    main()
