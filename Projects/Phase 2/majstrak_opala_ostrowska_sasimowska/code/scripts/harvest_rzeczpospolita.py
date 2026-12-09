"""Headline candidates from the Rzeczpospolita corpus on random days.

Usage: python scripts/harvest_rzeczpospolita.py --months 30 --days 2 --per-day 5
"""
import argparse
import random

import pandas as pd

from src.harvest.rzeczpospolita import keep_title, month_articles, months
from src.ocr.confidence import text_confidence
from src.periods import ROOT

ZIP = ROOT / "data/raw/rzeczpospolita/rzeczpospolita.zip"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", type=int, default=30)
    ap.add_argument("--days", type=int, default=2, help="random days per month")
    ap.add_argument("--per-day", type=int, default=5, help="random titles per day")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    chosen = sorted(rng.sample(months(ZIP), k=args.months))
    rows = []
    for month in chosen:
        arts = [a for a in month_articles(ZIP, month, n_days=args.days, rng=rng)
                if keep_title(a) and a["date"]]
        by_day = {}
        for a in arts:
            by_day.setdefault(a["date"], []).append(a)
        days = rng.sample(sorted(by_day), k=min(args.days, len(by_day)))
        for day in days:
            for a in rng.sample(by_day[day], k=min(args.per_day, len(by_day[day]))):
                rows.append({"page_id": f"rz_{a['file_id']}", "rank": 0, "keep": "",
                             "newspaper": "Rzeczpospolita", "date": a["date"],
                             "license": "Korpus Rzeczpospolitej (D. Weiss); research only",
                             "source": f"rzeczpospolita.zip {month} {a['file_id']}",
                             "rubric": a["rubric"], "text": a["title"],
                             "conf": text_confidence(a["title"])})
        print(f"{month}: {len(arts)} usable articles, days {days}")
    out = ROOT / "data/interim/rz_candidates.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"{len(rows)} candidates -> {out}")


if __name__ == "__main__":
    main()
