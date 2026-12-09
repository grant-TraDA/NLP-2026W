"""Paired bootstrap confidence intervals and exact McNemar test."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest


def paired_bootstrap(a, b, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Mean of (a - b) over questions, with a percentile 95% CI."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": round(float(d.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def mcnemar(a_correct, b_correct) -> dict:
    a = np.asarray(a_correct, bool)
    b = np.asarray(b_correct, bool)
    n01 = int((~a & b).sum())
    n10 = int((a & ~b).sum())
    n = n01 + n10
    p = 1.0 if n == 0 else binomtest(n10, n, 0.5).pvalue
    return {"a_only": n10, "b_only": n01, "p": round(float(p), 5)}
