"""Clickbait rate and agreement per period from the released labels (no private data needed).

Reads data/labels/labels_per_headline.csv (yes / no / unreadable labels per headline) and
prints, per annotation round and period, the share of headlines with a clickbait majority
(a tie counts half) with a 95% bootstrap CI, and Krippendorff's alpha.

Usage: python scripts/clickbait_rates.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.annotation.agreement import krippendorff_alpha
from src.periods import ROOT

PERIODS = {"interwar": "1918-39", "occupation": "1939-45", "prl": "1945-89", "post1989": "1989-now"}
N_BOOT = 2000


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", type=Path, default=ROOT / "data/labels/labels_per_headline.csv")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    df = pd.read_csv(args.labels)
    df = df[df["yes"] + df["no"] >= 2]
    share = df["yes"] / (df["yes"] + df["no"])
    df["majority"] = np.where(share > 0.5, 1.0, np.where(share < 0.5, 0.0, 0.5))
    print("| round | period | headlines | clickbait by majority (95% CI) | alpha |")
    print("|---|---|---|---|---|")
    for (rnd, period), g in df.groupby(["round", "period"], sort=False):
        m = g["majority"].to_numpy()
        boot = m[rng.integers(0, len(m), (N_BOOT, len(m)))].mean(axis=1)
        units = {i: [1] * y + [0] * n for i, (y, n) in enumerate(zip(g["yes"], g["no"]))}
        print(f"| {rnd} | {PERIODS.get(period, period)} | {len(g)} | {m.mean():.1%} "
              f"({np.percentile(boot, 2.5):.1%}-{np.percentile(boot, 97.5):.1%}) | {krippendorff_alpha(units):.3f} |")


if __name__ == "__main__":
    main()
