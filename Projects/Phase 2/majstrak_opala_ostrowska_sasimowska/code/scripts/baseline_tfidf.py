"""First RQ3 baseline: TF-IDF + logistic regression on the class labels (1918-45), with runtime.

Trains on one period and tests on the other (a first, short temporal transfer), and runs
5-fold cross-validation grouped by issue within 1918-45. A length-only model is the control.

Usage: python scripts/baseline_tfidf.py
       python scripts/baseline_tfidf.py --key klucz.csv [--labels labels_long.csv]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from src.headlines.normalize import normalize_text
from src.periods import ROOT

SEED = 2026
CLASS_PERIODS = ("interwar", "occupation")
PUBLIC_LABELS = ROOT / "data/labels/labels_per_headline.csv"
PUBLIC_FOLDS = ROOT / "data/labels/tfidf_issue_folds.csv"
TEAM_LABELS = ROOT / "data/batches_filled/labels_long.csv"
REPORT = ROOT / "reports/baseline_tfidf.csv"


def majority(labels: pd.DataFrame) -> pd.DataFrame:
    """One row per headline with a clear majority (ties and unreadable labels left out)."""
    ok = labels[(labels["nieczytelne"] == 0) & labels["clickbait"].notna()]
    share = ok.groupby("item_id")["clickbait"].mean()
    share = share[share != 0.5]
    return (share > 0.5).astype(int).rename("y").reset_index()


def load_public_data() -> pd.DataFrame:
    labels = pd.read_csv(PUBLIC_LABELS)
    eligible = labels["round"].eq("class") & labels["period"].isin(CLASS_PERIODS) & labels["yes"].ne(labels["no"])
    data = labels.loc[eligible, ["text", "period", "source"]].copy()
    data["y"] = labels.loc[eligible, "yes"].gt(labels.loc[eligible, "no"]).astype(int)
    folds = pd.read_csv(PUBLIC_FOLDS).set_index("source")["fold"]
    if not folds.index.is_unique:
        raise ValueError("The published fold mapping contains duplicate issues.")
    data["fold"] = data["source"].map(folds)
    if data["fold"].isna().any() or set(data["fold"]) != set(range(1, 6)):
        raise ValueError("The published fold mapping must assign every training issue to one of five folds.")
    return data


def load_team_data(key_path: Path, labels_path: Path) -> pd.DataFrame:
    key = pd.read_csv(key_path).rename(columns={"id_naglowka": "item_id"})
    labels = pd.read_csv(labels_path)
    if "period" in labels:
        periods = labels[["item_id", "period"]].merge(
            key[["item_id", "period"]], on="item_id", suffixes=("_labels", "_key"), validate="many_to_one"
        )
        different = periods["period_labels"].notna() & periods["period_labels"].ne(periods["period_key"])
        if different.any():
            raise ValueError("The annotation file and the key assign some item IDs to different periods.")
    return majority(labels).merge(key[["item_id", "text", "period", "source"]], on="item_id", validate="one_to_one")


class TfidfModel:
    def __init__(self, c=1.0):
        self.words = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        self.chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
        self.clf = LogisticRegression(C=c, class_weight="balanced", max_iter=2000, random_state=SEED)

    def fit(self, text, y):
        self.clf.fit(hstack([self.words.fit_transform(text), self.chars.fit_transform(text)]), y)
        return self

    def predict(self, text):
        return self.clf.predict(hstack([self.words.transform(text), self.chars.transform(text)]))


class LengthModel:
    def __init__(self):
        self.clf = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED)

    @staticmethod
    def features(text):
        return np.c_[text.str.split().str.len(), text.str.len()]

    def fit(self, text, y):
        self.clf.fit(self.features(text), y)
        return self

    def predict(self, text):
        return self.clf.predict(self.features(text))


def macro_f1(model, train, test) -> float:
    model.fit(train["text"], train["y"])
    return f1_score(test["y"], model.predict(test["text"]), average="macro")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", type=Path, help="individual labels for use with --key")
    ap.add_argument("--key", type=Path, help="use a local annotation key instead of the published aggregates and folds")
    ap.add_argument("--out", type=Path, default=REPORT)
    args = ap.parse_args()

    if args.labels and not args.key:
        ap.error("--labels requires --key")
    try:
        data = load_team_data(args.key, args.labels or TEAM_LABELS) if args.key else load_public_data()
    except (OSError, ValueError) as exc:
        ap.error(str(exc))

    data["text"] = data["text"].astype(str).map(normalize_text)   # modern spelling for the classifier
    if args.key:
        folds = list(GroupKFold(n_splits=5).split(data, groups=data["source"]))
    else:
        folds = [(np.flatnonzero(data["fold"].ne(k)), np.flatnonzero(data["fold"].eq(k))) for k in range(1, 6)]
    print(f"{len(data)} headlines with a majority label:", data.groupby("period")["y"].agg(["size", "mean"]).round(3).to_dict())

    proc = psutil.Process()
    rows = []
    for name, make in (("TF-IDF + LR", TfidfModel), ("length only", LengthModel)):
        for train_p, test_p in (("interwar", "occupation"), ("occupation", "interwar")):
            t0 = time.perf_counter()
            f1 = macro_f1(make(), data[data["period"] == train_p], data[data["period"] == test_p])
            rows.append((name, f"train {train_p}, test {test_p}", f1, None, time.perf_counter() - t0))
        scores = []
        t0 = time.perf_counter()
        for tr, te in folds:
            scores.append(macro_f1(make(), data.iloc[tr], data.iloc[te]))
        rows.append((name, "5-fold CV by issue, 1918-45", float(np.mean(scores)), float(np.std(scores)),
                     time.perf_counter() - t0))
    out = pd.DataFrame(rows, columns=["model", "setting", "macro_f1", "macro_f1_std", "seconds"])
    print(out.round(3).to_string(index=False))
    print(f"peak resident memory: {proc.memory_info().peak_wset / 2**20:.0f} MB"
          if hasattr(proc.memory_info(), "peak_wset") else f"memory: {proc.memory_info().rss / 2**20:.0f} MB")
    out.round(4).to_csv(args.out, index=False)
    print("->", args.out)


if __name__ == "__main__":
    main()
