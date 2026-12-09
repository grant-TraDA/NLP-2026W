"""Post-1989 headline candidates from archived home pages (Wayback Machine).

Usage: python scripts/harvest_web.py --per-period 60 [--refresh]
"""
import argparse
import csv
import random
import sys
import time

import pandas as pd
import requests

from src.harvest.wayback import fetch, headline_candidates, snapshot
from src.ocr.confidence import text_confidence
from src.periods import ROOT, load_config, random_dates

PAGE_FIELDS = ["date", "site", "timestamp", "url", "n_candidates"]


def rows(site: str, ts: str, url: str, found: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{
        "page_id": f"{site}_{ts}", "rank": i, "keep": "", "newspaper": site,
        "date": f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}", "license": "web archive; text only",
        "source": f"https://web.archive.org/web/{ts}/{url}", "text": c["text"],
        "conf": text_confidence(c["text"]), "score": c["score"], "url": c["url"]}
        for i, c in enumerate(found, 1)])


def refresh(pages: pd.DataFrame, top_k: int, cand_path):
    """Candidates of the already harvested pages again, with article urls."""
    out = []
    for p in pages.astype({"timestamp": str}).itertuples():
        try:
            found = headline_candidates(fetch(p.timestamp, p.url), top_k=top_k, base_url=p.url)
        except Exception as e:
            print(f"{p.site} {p.timestamp}: {type(e).__name__} {str(e)[:80]}")
            continue
        out.append(rows(p.site, p.timestamp, p.url, found))
        print(f"{p.site} {p.timestamp}: {len(found)} candidates")
    pd.concat(out, ignore_index=True).to_csv(cand_path, index=False, encoding="utf-8-sig")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-period", type=int, default=30, help="home pages to collect")
    ap.add_argument("--max-dates", type=int, default=200)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-failures", type=int, default=3)
    args = ap.parse_args()

    sites = load_config("sources.yaml")["web_sites"]
    pages_path = ROOT / "data/raw/web_harvest.csv"
    done = pd.read_csv(pages_path) if pages_path.exists() else pd.DataFrame(columns=PAGE_FIELDS)
    have = len(done)
    cand_path = ROOT / "data/interim/web_candidates.csv"
    cands = [pd.read_csv(cand_path)] if cand_path.exists() and not args.refresh else []
    if args.refresh:
        refresh(done, args.top_k, cand_path)
        return

    failures = 0  # connection errors in a row
    dates = random_dates("post1989", args.max_dates, args.seed)
    random.Random(args.seed).shuffle(dates)
    with open(pages_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PAGE_FIELDS)
        if not have:
            w.writeheader()
        for date in dates:
            if have >= args.per_period:
                break
            if date.isoformat() in set(done["date"].astype(str)):
                continue
            order = list(sites)
            random.Random(f"{args.seed}-{date}").shuffle(order)
            for site in order:
                try:
                    snap = snapshot(site, date)
                    if not snap:
                        continue
                    found = headline_candidates(fetch(*snap), top_k=args.top_k, base_url=snap[1])
                    failures = 0
                except (requests.ConnectionError, requests.Timeout) as e:
                    failures += 1
                    print(f"{date} {site}: {type(e).__name__} ({failures} in a row)")
                    if failures >= args.max_failures:
                        sys.exit(f"stopped after {failures} connection errors in a row; "
                                 "the archive is refusing us, try again later")
                    time.sleep(30 * failures)
                    continue
                except Exception as e:
                    print(f"{date} {site}: {type(e).__name__} {str(e)[:80]}")
                    continue
                if not found:
                    continue
                ts, url = snap
                w.writerow({"date": date.isoformat(), "site": site, "timestamp": ts,
                            "url": url, "n_candidates": len(found)})
                f.flush()
                cands.append(rows(site, ts, url, found))
                pd.concat(cands, ignore_index=True).to_csv(cand_path, index=False,
                                                            encoding="utf-8-sig")
                have += 1
                print(f"{have:3d}/{args.per_period} {date} {site} ({len(found)} candidates)")
                break
    print(f"post1989 web pages: {have}")


if __name__ == "__main__":
    main()
