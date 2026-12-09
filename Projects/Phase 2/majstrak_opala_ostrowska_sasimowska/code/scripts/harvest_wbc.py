"""PRL headline candidates from Głos Wielkopolski (WBC) on random dates.

Usage: python scripts/harvest_wbc.py --per-period 95
"""
import argparse
import csv
import dataclasses
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import requests

from src.harvest.alto import line_headline_candidates, merge_adjacent
from src.harvest.wbc import download, find_issue, pdf_lines, pdf_url, record
from src.ocr.confidence import text_confidence
from src.periods import ROOT, load_config, random_dates

FIELDS = ["period", "date", "newspaper", "edition", "title", "rights", "pdf"]
OPEN_RIGHTS = ("dozwolonego użytku", "bez ograniczeń", "domena publiczna", "public domain")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-period", type=int, default=65)
    ap.add_argument("--max-dates", type=int, default=300)
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-failures", type=int, default=3)
    args = ap.parse_args()

    titles = load_config("sources.yaml")["wbc_titles"]
    lines_dir = ROOT / "data/raw/wbc"
    lines_dir.mkdir(parents=True, exist_ok=True)
    meta_path = ROOT / "data/raw/wbc_harvest.csv"
    done = pd.read_csv(meta_path) if meta_path.exists() else pd.DataFrame(columns=FIELDS)
    have, seen_dates = len(done), set(done["date"].astype(str))
    cand_path = ROOT / "data/interim/pdf_candidates.csv"
    cands = [pd.read_csv(cand_path)] if cand_path.exists() else []
    tmp = Path(tempfile.gettempdir()) / "four_press_regimes_issue.pdf"

    failures = 0
    dates = random_dates("prl", args.max_dates, args.seed)
    random.Random(args.seed).shuffle(dates)
    with open(meta_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if not have:
            w.writeheader()
        for date in dates:
            if have >= args.per_period:
                break
            if date.isoformat() in seen_dates:
                continue
            title = random.Random(f"{args.seed}-{date}").choice(titles)
            try:
                hit = find_issue(title, date)
                if not hit:
                    continue
                rec = record(hit[0])
                rights = "; ".join(rec.get("rights", []))
                url = pdf_url(rec)
                if not url or not any(r in rights.lower() for r in OPEN_RIGHTS):
                    print(f"{date} {title}: skipped (rights: {rights or 'none'})")
                    continue
                download(url, tmp)
                lines = pdf_lines(tmp, page=0)
                failures = 0
            except (requests.ConnectionError, requests.Timeout) as e:
                failures += 1
                print(f"{date} {title}: {type(e).__name__} ({failures} in a row)")
                if failures >= args.max_failures:
                    sys.exit(f"stopped after {failures} connection errors in a row")
                time.sleep(30 * failures)
                continue
            except Exception as e:
                print(f"{date} {title}: {type(e).__name__} {str(e)[:80]}")
                continue
            finally:
                if tmp.exists():
                    os.remove(tmp)  # never keep the PDF
            if not lines:
                continue
            edition = hit[0]
            with open(lines_dir / f"{edition}.json", "w", encoding="utf-8") as jf:
                json.dump([dataclasses.asdict(ln) for ln in lines], jf, ensure_ascii=False)
            found = merge_adjacent(line_headline_candidates(lines))[:args.top_k]
            w.writerow({"period": "prl", "date": date.isoformat(), "newspaper": title,
                        "edition": edition, "title": hit[1], "rights": rights, "pdf": url})
            f.flush()
            seen_dates.add(date.isoformat())
            cands.append(pd.DataFrame([{
                "edition": edition, "rank": i, "keep": "", "newspaper": title,
                "date": date.isoformat(), "license": rights,
                "source": f"https://www.wbc.poznan.pl/dlibra/publication/edition/{edition}",
                "text": b.text, "conf": text_confidence(b.text), "size": round(b.size, 1)}
                for i, b in enumerate(found, 1)]))
            pd.concat(cands, ignore_index=True).to_csv(cand_path, index=False, encoding="utf-8-sig")
            have += 1
            print(f"{have:3d}/{args.per_period} {date} {title} ({len(found)} candidates)")
    print(f"prl issues: {have}")


if __name__ == "__main__":
    main()
