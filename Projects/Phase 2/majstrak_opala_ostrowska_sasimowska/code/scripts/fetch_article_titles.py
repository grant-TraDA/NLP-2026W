"""Titles of the linked articles, for the web headlines in review (versions B and C).

Usage: python scripts/fetch_article_titles.py
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from src.harvest.articles import original_url, page_titles
from src.periods import ROOT

HEADERS = {"User-Agent": "Mozilla/5.0 (four-press-regimes research, NLP course, WUT)"}
FILES = {"gdelt_candidates.csv": "live", "web_candidates.csv": "wayback"}
FIELDS = ["og_title", "title", "h1"]
WORKERS = {"live": 6, "wayback": 1}  # the archive answers 429 to parallel clients


def get(url: str) -> bytes | None:
    try:
        r = requests.get(url, headers=HEADERS, timeout=30)
        return r.content if r.ok and "html" in r.headers.get("content-type", "") else None
    except requests.RequestException:
        return None


def wayback(url: str, date: str) -> bytes | None:
    time.sleep(6)
    return get(f"https://web.archive.org/web/{date.replace('-', '')}id_/{url}")


def main():
    rows = pd.concat([pd.read_csv(ROOT / f) for f in ("data/processed/headlines.csv",
                                                       "data/interim/reserve.csv")])
    for name, mode in FILES.items():
        path = ROOT / "data/interim" / name
        cand = pd.read_csv(path, dtype=str).fillna("")
        for f in FIELDS:
            if f not in cand:
                cand[f] = ""
        todo = [int(r) for r in rows.loc[rows["cand_file"] == name, "cand_row"]
                if cand.at[int(r), "url"] and not any(cand.at[int(r), f] for f in FIELDS)]
        print(f"{name}: {len(todo)} articles")

        def fetch(row):
            url, date = original_url(cand.at[row, "url"]), cand.at[row, "date"]
            html = get(url)  # many archived articles are still online
            return row, html if html is not None else wayback(url, date)

        with ThreadPoolExecutor(WORKERS[mode]) as pool:
            for i, (row, html) in enumerate(pool.map(fetch, todo), 1):
                found = page_titles(html) if html is not None else {"og_title": "", "title": "", "h1": ""}
                for f, v in found.items():
                    cand.at[row, f] = v or "-"  # "-": tried, nothing found
                if i % 25 == 0:
                    cand.to_csv(path, index=False, encoding="utf-8-sig")
                    print(f"  {i}/{len(todo)}")
        drop_portal_titles(cand)
        cand.to_csv(path, index=False, encoding="utf-8-sig")


def drop_portal_titles(cand: pd.DataFrame, min_repeats: int = 3):
    """A title shared by several articles is the portal's own (a redirect to the home page)."""
    for f in FIELDS:
        counts = cand[f].value_counts()
        generic = set(counts[(counts >= min_repeats)].index) - {"", "-"}
        cand.loc[cand[f].isin(generic), f] = "-"


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
