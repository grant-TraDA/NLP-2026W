"""Check which titles have an issue in Polona on random dates.

Usage: python scripts/probe_polona.py --n 5
"""
import argparse
import csv
from pathlib import Path

from src.harvest.polona import issues_on_date
from src.periods import PERIODS, ROOT, load_config, random_dates

TITLES = load_config("sources.yaml")["titles"]

FIELDS = ["period", "date", "query_title", "found", "object_id", "title",
          "license", "has_ocr_alto", "institution"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5, help="random dates per period")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--periods", nargs="*", default=list(PERIODS), choices=list(PERIODS))
    ap.add_argument("--titles", nargs="*",
                    help="try these titles instead of config/sources.yaml (one period at a time)")
    ap.add_argument("--out", type=Path, default=ROOT / "data/raw/probe.csv")
    args = ap.parse_args()
    if args.titles:
        for p in args.periods:
            TITLES[p] = args.titles

    out = args.out
    new_file = not out.exists()
    n_rows = 0
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new_file:
            w.writeheader()
        for period in args.periods:
            for date in random_dates(period, args.n, args.seed):
                for title in TITLES[period]:
                    base = {"period": period, "date": date.isoformat(), "query_title": title}
                    try:
                        hits = issues_on_date(title, date)
                    except Exception as e:
                        print(f"{period:10} {date} {title:30} ERROR {type(e).__name__}")
                        w.writerow({**base, "found": -1})
                    else:
                        w.writerow({**base, "found": len(hits), **(hits[0] if hits else {})})
                        print(f"{period:10} {date} {title:30} found={len(hits)}"
                              + (f"  {hits[0]['license']}" if hits else ""))
                    f.flush()
                    n_rows += 1
    print(f"\nAppended {n_rows} rows to {out}")


if __name__ == "__main__":
    main()
