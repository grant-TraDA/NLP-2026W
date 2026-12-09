from __future__ import annotations

import os
import platform
import resource
import subprocess
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, labels=[0, 1], average="macro", zero_division=0))


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0, labels=[0, 1]
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "macro_f1": macro_f1(y_true, y_pred),
        "positive_rate": float(np.mean(y_true == 1)),
        "predicted_positive_rate": float(np.mean(y_pred == 1)),
        "average_precision": float(average_precision_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "precision_negative": float(precision[0]),
        "recall_negative": float(recall[0]),
        "f1_negative": float(f1[0]),
        "precision_positive": float(precision[1]),
        "recall_positive": float(recall[1]),
        "f1_positive": float(f1[1]),
        "confusion_matrix": cm.tolist(),
    }


def evaluate_split(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    return binary_metrics(y_true, y_prob, y_pred)


def tune_threshold(y_val: np.ndarray, p_val: np.ndarray) -> tuple[float, float]:
    """Select probability threshold maximizing validation macro-F1 (tie-break closest to 0.5)."""
    p = np.asarray(p_val, dtype=np.float64)
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 181):
        score = macro_f1(y_val, (p > t).astype(int))
        if score > best_f1 or (score == best_f1 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best_f1 = float(round(t, 4)), score
    return best_t, best_f1


def hardware_and_memory() -> dict[str, Any]:
    if hasattr(os, "uname"):
        u = os.uname()
        plat, sysname, cpu = f"{u.sysname}-{u.release}-{u.machine}", u.sysname, u.machine
    else:
        plat, sysname, cpu = platform.platform(), platform.system(), platform.machine()
    if sysname == "Darwin":
        try:
            res = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False
            )
            if res.returncode == 0 and res.stdout.strip():
                cpu = res.stdout.strip()
        except OSError:
            pass
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_bytes = int(rss if sysname == "Darwin" else rss * 1024)
    return {
        "hardware": {
            "platform": plat,
            "cpu": cpu,
            "logical_cpus": os.cpu_count(),
            "thread_limits": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        },
        "peak_rss_bytes": peak_rss_bytes,
    }
