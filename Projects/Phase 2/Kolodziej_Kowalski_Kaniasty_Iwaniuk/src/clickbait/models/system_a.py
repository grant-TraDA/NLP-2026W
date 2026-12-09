from __future__ import annotations

import time
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline

from clickbait.metrics import evaluate_split
from clickbait.tuning import fit_lr, make_lr, tune_lr_c


def build_tfidf_union() -> FeatureUnion:
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    char = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    return FeatureUnion([("word", word), ("char", char)])


def train_system_a_validation(
    train_posts: pd.DataFrame,
    val_posts: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[Pipeline, dict[str, Any], pd.DataFrame]:
    """Fit TF-IDF and LR on train only, select C on validation, and score validation only."""
    if cfg["training"]["refit_on"] != "train":
        raise ValueError("A validation runs require training.refit_on: train")
    seed = int(cfg["random_seed"])
    y_train = train_posts["label"].to_numpy()
    y_val = val_posts["label"].to_numpy()

    start = time.perf_counter()
    vectorizer = build_tfidf_union()
    x_train = vectorizer.fit_transform(train_posts["post_text"])
    x_val = vectorizer.transform(val_posts["post_text"])
    vectorize_seconds = time.perf_counter() - start

    start = time.perf_counter()
    best_c, best_score, candidates = tune_lr_c(x_train, y_train, x_val, y_val, cfg, seed)
    tuning_seconds = time.perf_counter() - start
    start = time.perf_counter()
    classifier = fit_lr(make_lr(best_c, cfg, seed), x_train, y_train)
    fit_seconds = time.perf_counter() - start

    model = Pipeline([("tfidf", vectorizer), ("classifier", classifier)])
    start = time.perf_counter()
    probabilities = model.predict_proba(val_posts["post_text"])[:, 1]
    predictions = (probabilities > 0.5).astype(int)
    predict_seconds = time.perf_counter() - start

    summary = {
        "system": "A", "evaluation_partition": "val", "random_seed": seed,
        "n_train": len(train_posts), "n_val": len(val_posts), "n_features": int(x_train.shape[1]),
        "best_C": best_c,
        "tuning": {
            "protocol": "fixed grid on validation macro-F1; refit on train only",
            "validation_macro_f1_at_best_C": best_score,
            "n_iter": len(candidates),
            "tie_break": "smallest_C",
            "candidates": candidates,
        },
        "classifier_parameters": classifier.get_params(),
        "final_fit_n_iter": int(classifier.n_iter_[0]),
        "validation": evaluate_split(y_val, probabilities, predictions),
        "timing_seconds": {
            "tfidf_fit_transform": vectorize_seconds, "tuning": tuning_seconds,
            "lr_fit_train": fit_seconds, "validation_predict": predict_seconds,
        },
    }
    output = pd.DataFrame({
        "post_id": val_posts["post_id"].to_numpy(), "partition": "val",
        "y_true": y_val, "y_pred": predictions, "p_clickbait": probabilities,
    })
    return model, summary, output
