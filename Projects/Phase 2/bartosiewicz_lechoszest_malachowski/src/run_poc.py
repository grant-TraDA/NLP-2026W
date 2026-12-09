"""Run the frozen MALINT TF-IDF + logistic-regression proof of concept."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import psutil
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


POSITIVE_LABEL = "Disinformation"
NEGATIVE_LABEL = "Credible information"
LABEL_TO_INT = {NEGATIVE_LABEL: 0, POSITIVE_LABEL: 1}
INT_TO_LABEL = {value: key for key, value in LABEL_TO_INT.items()}
REQUIRED_COLUMNS = {"article_id", "label", "content"}
SPLIT_FILES = {
    "train": "train.csv",
    "validation": "valid.csv",
    "test": "test.csv",
}


@dataclass(frozen=True)
class PocConfig:
    seed: int = 42
    max_features: int = 50_000
    min_df: int = 2
    max_df: float = 0.95
    ngram_min: int = 1
    ngram_max: int = 2
    sublinear_tf: bool = True
    logistic_c: float = 1.0
    class_weight: str = "balanced"
    solver: str = "liblinear"
    max_iter: int = 2_000
    decision_threshold: float = 0.5


class PeakRssMonitor:
    """Poll this process and retain the largest observed resident-set size."""

    def __init__(self, interval_seconds: float = 0.01) -> None:
        self.interval_seconds = interval_seconds
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "PeakRssMonitor":
        process = psutil.Process(os.getpid())
        self.peak_bytes = process.memory_info().rss

        def sample() -> None:
            while not self._stop.wait(self.interval_seconds):
                self.peak_bytes = max(self.peak_bytes, process.memory_info().rss)

        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        process = psutil.Process(os.getpid())
        self.peak_bytes = max(self.peak_bytes, process.memory_info().rss)

    @property
    def peak_megabytes(self) -> float:
        return self.peak_bytes / (1024 * 1024)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/MALINT/MALINT"),
        help="Directory containing train.csv, valid.csv, and test.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/poc_malint"),
        help="Directory for metrics, predictions, and the trained model.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def normalise_text(text: pd.Series) -> pd.Series:
    """Normalise text only for exact duplicate and leakage checks."""

    return (
        text.fillna("")
        .astype(str)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def load_splits(data_dir: Path) -> dict[str, pd.DataFrame]:
    missing_files = [name for name in SPLIT_FILES.values() if not (data_dir / name).is_file()]
    if missing_files:
        names = ", ".join(sorted(missing_files))
        raise FileNotFoundError(f"Missing MALINT file(s) in {data_dir}: {names}")

    return {
        split: pd.read_csv(data_dir / filename)
        for split, filename in SPLIT_FILES.items()
    }


def validate_splits(splits: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Validate schema, labels, IDs, text, and exact cross-split leakage."""

    expected_splits = set(SPLIT_FILES)
    if set(splits) != expected_splits:
        raise ValueError(f"Expected splits {sorted(expected_splits)}, got {sorted(splits)}")

    audit: dict[str, Any] = {"splits": {}, "cross_split": {}}
    ids: dict[str, set[str]] = {}
    texts: dict[str, set[str]] = {}

    for split_name, frame in splits.items():
        missing_columns = REQUIRED_COLUMNS - set(frame.columns)
        if missing_columns:
            raise ValueError(
                f"{split_name} is missing columns: {sorted(missing_columns)}"
            )

        if frame.empty:
            raise ValueError(f"{split_name} is empty")
        if frame["article_id"].isna().any():
            raise ValueError(f"{split_name} contains missing article_id values")
        if frame["article_id"].duplicated().any():
            raise ValueError(f"{split_name} contains duplicate article_id values")

        normalised = normalise_text(frame["content"])
        empty_text_count = int(normalised.eq("").sum())
        if empty_text_count:
            raise ValueError(f"{split_name} contains {empty_text_count} empty texts")
        if normalised.duplicated().any():
            duplicate_count = int(normalised.duplicated(keep=False).sum())
            raise ValueError(
                f"{split_name} contains {duplicate_count} rows involved in exact text duplicates"
            )

        observed_labels = set(frame["label"].dropna().astype(str))
        unknown_labels = observed_labels - set(LABEL_TO_INT)
        if unknown_labels:
            raise ValueError(f"{split_name} has unknown labels: {sorted(unknown_labels)}")
        if frame["label"].isna().any():
            raise ValueError(f"{split_name} contains missing labels")

        ids[split_name] = set(frame["article_id"].astype(str))
        texts[split_name] = set(normalised)
        class_counts = frame["label"].value_counts().to_dict()
        audit["splits"][split_name] = {
            "rows": int(len(frame)),
            "class_counts": {
                NEGATIVE_LABEL: int(class_counts.get(NEGATIVE_LABEL, 0)),
                POSITIVE_LABEL: int(class_counts.get(POSITIVE_LABEL, 0)),
            },
            "empty_texts": 0,
            "duplicate_ids": 0,
            "duplicate_normalised_texts": 0,
        }

    split_names = list(SPLIT_FILES)
    for index, left in enumerate(split_names):
        for right in split_names[index + 1 :]:
            id_overlap = ids[left] & ids[right]
            text_overlap = texts[left] & texts[right]
            key = f"{left}__{right}"
            audit["cross_split"][key] = {
                "overlapping_ids": len(id_overlap),
                "overlapping_normalised_texts": len(text_overlap),
            }
            if id_overlap:
                raise ValueError(f"{left} and {right} have {len(id_overlap)} overlapping IDs")
            if text_overlap:
                raise ValueError(
                    f"{left} and {right} have {len(text_overlap)} exact text overlaps"
                )

    return audit


def build_pipeline(config: PocConfig) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(config.ngram_min, config.ngram_max),
                    min_df=config.min_df,
                    max_df=config.max_df,
                    max_features=config.max_features,
                    sublinear_tf=config.sublinear_tf,
                    dtype=np.float32,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=config.logistic_c,
                    class_weight=config.class_weight,
                    solver=config.solver,
                    max_iter=config.max_iter,
                    random_state=config.seed,
                ),
            ),
        ]
    )


def compute_metrics(
    y_true: pd.Series,
    probabilities: Any,
    threshold: float,
) -> tuple[dict[str, Any], Any]:
    y_pred = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    metrics = {
        "positive_class": POSITIVE_LABEL,
        "decision_threshold": threshold,
        "positive_f1": float(f1_score(y_true, y_pred, pos_label=1)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "positive_precision": float(
            precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "positive_recall": float(
            recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "confusion_matrix": {
            "labels": [NEGATIVE_LABEL, POSITIVE_LABEL],
            "values": matrix.tolist(),
        },
    }
    return metrics, y_pred


def evaluate_split(
    pipeline: Pipeline,
    frame: pd.DataFrame,
    threshold: float,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    y_true = frame["label"].map(LABEL_TO_INT).astype(int)
    started = time.perf_counter()
    probabilities = pipeline.predict_proba(frame["content"].astype(str))[:, 1]
    inference_seconds = time.perf_counter() - started
    metrics, y_pred = compute_metrics(y_true, probabilities, threshold)
    metrics["rows"] = int(len(frame))
    metrics["inference_seconds"] = inference_seconds
    metrics["inference_milliseconds_per_item"] = (
        inference_seconds * 1_000 / len(frame)
    )

    predictions = pd.DataFrame(
        {
            "article_id": frame["article_id"],
            "gold_label": y_true.map(INT_TO_LABEL),
            "predicted_label": pd.Series(y_pred, index=frame.index).map(INT_TO_LABEL),
            "disinformation_probability": probabilities,
        }
    )
    matrix_frame = pd.DataFrame(
        metrics["confusion_matrix"]["values"],
        index=[f"actual_{NEGATIVE_LABEL}", f"actual_{POSITIVE_LABEL}"],
        columns=[f"predicted_{NEGATIVE_LABEL}", f"predicted_{POSITIVE_LABEL}"],
    )
    return metrics, predictions, matrix_frame


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def run(data_dir: Path, output_dir: Path, config: PocConfig) -> dict[str, Any]:
    splits = load_splits(data_dir)
    audit = validate_splits(splits)
    output_dir.mkdir(parents=True, exist_ok=True)

    pipeline = build_pipeline(config)
    train = splits["train"]
    y_train = train["label"].map(LABEL_TO_INT).astype(int)

    with PeakRssMonitor() as memory:
        started = time.perf_counter()
        pipeline.fit(train["content"].astype(str), y_train)
        training_seconds = time.perf_counter() - started

        evaluations: dict[str, Any] = {}
        for split_name in ("validation", "test"):
            split_metrics, predictions, matrix = evaluate_split(
                pipeline,
                splits[split_name],
                config.decision_threshold,
            )
            evaluations[split_name] = split_metrics
            predictions.to_csv(
                output_dir / f"predictions_{split_name}.csv", index=False
            )
            matrix.to_csv(output_dir / f"confusion_matrix_{split_name}.csv")

        joblib.dump(pipeline, output_dir / "model.joblib")

    tfidf = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    results = {
        "experiment": "malint_tfidf_logistic_regression_poc",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "MALINT",
            "data_directory": data_dir.as_posix(),
            "text_column": "content",
            "label_column": "label",
            "positive_label": POSITIVE_LABEL,
            "audit": audit,
        },
        "config": asdict(config),
        "model": {
            "pipeline": "TF-IDF + logistic regression",
            "learned_vocabulary_size": int(len(tfidf.vocabulary_)),
            "classifier_iterations": [int(value) for value in classifier.n_iter_],
        },
        "measurements": {
            "training_seconds": training_seconds,
            "peak_observed_process_rss_mb": memory.peak_megabytes,
        },
        "software_and_hardware": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
            "psutil": psutil.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
        },
        "evaluation": evaluations,
    }

    write_json(output_dir / "config.json", asdict(config))
    write_json(output_dir / "metrics.json", results)
    return results


def main() -> None:
    args = parse_args()
    config = PocConfig(seed=args.seed)
    results = run(args.data_dir, args.output_dir, config)
    test = results["evaluation"]["test"]
    print("MALINT PoC complete")
    print(f"Output directory: {args.output_dir}")
    print(f"Test rows: {test['rows']}")
    print(f"Positive-class F1: {test['positive_f1']:.4f}")
    print(f"Macro F1: {test['macro_f1']:.4f}")
    print(f"Weighted F1: {test['weighted_f1']:.4f}")
    print(f"Positive precision: {test['positive_precision']:.4f}")
    print(f"Positive recall: {test['positive_recall']:.4f}")
    print(f"Accuracy: {test['accuracy']:.4f}")
    print(f"ROC AUC: {test['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
