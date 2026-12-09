"""Post-1989 headline candidates from national news home pages (GDELT, 2018-now).

Usage: python scripts/harvest_gdelt.py --hours 12 [--refresh]
"""
import argparse
import datetime as dt
import random

import pandas as pd

from src.harvest.gdelt import headlines_by_site, stream_links
from src.ocr.confidence import text_confidence
from src.periods import ROOT, load_config

START = dt.date(2018, 3, 5)  # GFG coverage starts in March 2018


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=12, help="hourly files (dates) to use")
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    sites = set(load_config("sources.yaml")["gdelt_sites"])
    end = dt.date.today() - dt.timedelta(days=2)
    rng = random.Random(args.seed)
    days = (end - START).days
    dates = [START + dt.timedelta(days=d) for d in rng.sample(range(days), k=args.hours)]

    meta_path = ROOT / "data/raw/gdelt_harvest.csv"
    meta = pd.read_csv(meta_path) if meta_path.exists() else pd.DataFrame(columns=["date", "sites", "headlines"])
    cand_path = ROOT / "data/interim/gdelt_candidates.csv"
    cands = pd.read_csv(cand_path) if cand_path.exists() else pd.DataFrame()
    if args.refresh:
        dates = sorted(set(dates) | {dt.date.fromisoformat(d) for d in meta["date"].astype(str)})
        meta, cands = meta.iloc[0:0], pd.DataFrame()

    for date in sorted(dates):
        if date.isoformat() in set(meta["date"].astype(str)):
            continue
        hour = dt.datetime(date.year, date.month, date.day, 12)
        try:
            found = headlines_by_site(stream_links(hour, sites), top_k=args.top_k, articles_only=True)
        except Exception as e:
            print(f"{date}: {type(e).__name__} {str(e)[:80]}")
            continue
        rows = [{"page_id": f"{site}_{hour:%Y%m%d%H}", "rank": i, "keep": "",
                 "newspaper": site, "date": date.isoformat(),
                 "license": "GDELT GFG (open data); text only",
                 "source": f"gdelt-gfg {hour:%Y%m%d%H}0000 link {link_id}",
                 "text": text, "conf": text_confidence(text), "url": url}
                for site, items in sorted(found.items()) for i, (link_id, text, url) in enumerate(items, 1)]
        cands = pd.concat([cands, pd.DataFrame(rows)], ignore_index=True)
        cands.to_csv(cand_path, index=False, encoding="utf-8-sig")
        meta = pd.concat([meta, pd.DataFrame([{"date": date.isoformat(), "sites": len(found),
                                               "headlines": len(rows)}])], ignore_index=True)
        meta.to_csv(meta_path, index=False)
        print(f"{date}: {len(found)} sites, {len(rows)} candidates")
    print(f"total candidates: {len(cands)}")


if __name__ == "__main__":
    main()
