"""Clickbait rates from label counts, with bootstrap CIs over headlines or over issues.

A headline's majority label is 1 if more than half of its yes/no labels are "yes", 0 if
fewer than half, and 0.5 for a tie (a tie counts half). The soft share is the share of
"yes" labels. Unreadable labels are not votes.

The issue (one newspaper issue, or one home-page snapshot) is the resampling unit for
the regime comparison: headlines of one issue share editors and news, so they are not
independent draws.
"""
import numpy as np
import pandas as pd


def majority(yes, no) -> tuple[np.ndarray, np.ndarray]:
    """(majority label, soft share of yes) per headline from yes/no counts."""
    yes, no = np.asarray(yes, float), np.asarray(no, float)
    share = yes / (yes + no)
    return np.where(share > 0.5, 1.0, np.where(share < 0.5, 0.0, 0.5)), share


def issue_key(source: str, date: str, newspaper: str) -> str:
    """Issue or snapshot a headline comes from, from the columns of the released labels.

    Scans (Polona, WBC) and Wayback snapshots: the item or snapshot URL. Rzeczpospolita
    corpus: the day's issue. GDELT: the home page of one portal at one timestamp.
    """
    source = str(source)
    if source.startswith("rzeczpospolita"):
        return f"rzeczpospolita {date}"
    if source.startswith("gdelt"):
        return f"{source.split(' link')[0]} {newspaper}"
    return source


def boot_means(values, clusters=None, rng=None, n_boot: int = 2000) -> np.ndarray:
    """Bootstrap distribution of the mean of `values`.

    Without clusters, headlines are resampled. With clusters, whole issues are resampled
    and the mean is taken over all headlines of the drawn issues.
    """
    rng = rng or np.random.default_rng(0)
    values = np.asarray(values, float)
    if clusters is None:
        idx = rng.integers(0, len(values), (n_boot, len(values)))
        return values[idx].mean(axis=1)
    g = pd.DataFrame({"v": values, "c": np.asarray(clusters)}).groupby("c")["v"].agg(["sum", "size"])
    sums, sizes = g["sum"].to_numpy(), g["size"].to_numpy()
    idx = rng.integers(0, len(g), (n_boot, len(g)))
    return sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)


def ci(dist, level: float = 0.95) -> tuple[float, float]:
    lo, hi = np.percentile(dist, [50 * (1 - level), 50 * (1 + level)])
    return float(lo), float(hi)
