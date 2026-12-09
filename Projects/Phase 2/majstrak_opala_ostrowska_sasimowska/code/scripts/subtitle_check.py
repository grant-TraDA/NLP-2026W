"""Does keeping the subtitle change the clickbait label? (mid-term question QA16)

By default a scanned headline is its title alone (review version A). Where the reviewer
judged the title incomplete, the title with its subtitle (version B) was kept. This script
finds those headlines (final text = version B, which differs from A), compares their
clickbait rate with the title-only headlines, and recomputes the 1918-39 vs 1939-45
contrast without them (95% CI over issues).

Needs the review sheet with the automatic versions (data/interim/review.xlsx) and the
selected headlines (data/processed/headlines.csv); both stay local (see README).

Usage: python scripts/subtitle_check.py [--sheet data/interim/review.xlsx]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rq1_contrasts import contrast, load
from src.ocr.cer import normalize
from src.periods import ROOT


def subtitle_ids(sheet: Path, headlines: Path) -> set[str]:
    versions = pd.concat([d.assign(period=name) for name, d in
                          pd.read_excel(sheet, sheet_name=None, dtype=str).items() if "A" in d])
    versions["cand_row"] = pd.to_numeric(versions["cand_row"], errors="coerce")
    h = pd.read_csv(headlines).merge(versions[["cand_file", "cand_row", "A", "B"]],
                                     on=["cand_file", "cand_row"], how="left")
    scan = h["extraction"].isin(["alto", "pdf"])
    n = lambda s: normalize(s) if isinstance(s, str) else ""
    is_b = [n(t) == n(b) != n(a) for t, a, b in zip(h["text"], h["A"], h["B"])]
    return set(h.loc[scan & pd.Series(is_b, index=h.index), "id"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", type=Path, default=ROOT / "data/interim/review.xlsx")
    ap.add_argument("--headlines", type=Path, default=ROOT / "data/processed/headlines.csv")
    ap.add_argument("--labels", type=Path, default=ROOT / "data/labels/labels_per_headline.csv")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    df = load(args.labels)
    df["subtitle"] = df["id"].isin(subtitle_ids(args.sheet, args.headlines))
    main_rounds = df[df["round"].isin(["class", "team"])]
    table = (main_rounds.groupby(["round", "period", "subtitle"])
             .agg(headlines=("id", "size"), majority=("majority", "mean"), soft=("soft", "mean")).round(3))
    print(table.to_string())
    cls = df[(df["round"] == "class") & ~df["subtitle"]]
    c = contrast(cls[cls["period"] == "interwar"], cls[cls["period"] == "occupation"], rng, 2000)
    print(f"\n1918-39 minus 1939-45 without title+subtitle headlines: {100 * c['diff']:+.1f} points "
          f"(95% CI over issues {100 * c['ci_issues_lo']:+.1f} to {100 * c['ci_issues_hi']:+.1f})")


if __name__ == "__main__":
    main()
