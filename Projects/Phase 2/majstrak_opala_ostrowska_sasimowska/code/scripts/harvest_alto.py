"""Download ALTO of public-domain issues on random dates (1918-45).

Usage: python scripts/harvest_alto.py --per-period 95
"""
import argparse
import csv
import random

from src.harvest.polona import PUBLIC_DOMAIN, download_alto, issues_on_date
from src.periods import ROOT, load_config, random_dates

FIELDS = ["period", "date", "newspaper", "object_id", "title", "license", "bytes"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-period", type=int, default=30)
    ap.add_argument("--periods", nargs="*", default=["interwar", "occupation"])
    ap.add_argument("--max-dates", type=int, default=120, help="give up after this many dates")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    titles = load_config("sources.yaml")["titles"]
    out_dir = ROOT / "data/raw/alto"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = ROOT / "data/raw/harvest.csv"
    done = set()
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            done = {(r["period"], r["object_id"]) for r in csv.DictReader(f)}

    with open(meta_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if not done:
            w.writeheader()
        for period in args.periods:
            have = sum(1 for p, _ in done if p == period)
            # random_dates is sorted; visit dates in random order, otherwise
            # stopping at per-period issues would oversample the start of a period.
            dates = random_dates(period, args.max_dates, args.seed)
            random.Random(args.seed).shuffle(dates)
            for date in dates:
                if have >= args.per_period:
                    break
                order = list(titles[period])
                random.Random(f"{args.seed}-{date}").shuffle(order)  # no title always first
                for title in order:
                    try:
                        hits = [h for h in issues_on_date(title, date)
                                if h["license"] == PUBLIC_DOMAIN and h["has_ocr_alto"]]
                    except Exception as e:
                        print(f"{period} {date} {title}: search error {type(e).__name__}")
                        continue
                    if not hits:
                        continue
                    hit = hits[0]  # one issue per date (e.g. morning edition)
                    if (period, hit["object_id"]) in done:
                        break
                    dest = out_dir / f"{hit['object_id']}.zip"
                    try:  # zips from earlier runs are reused
                        if dest.exists():
                            size = dest.stat().st_size
                        else:
                            size = download_alto(hit["object_id"], dest)
                    except Exception as e:
                        print(f"{period} {date} {title}: download error {e}")
                        break
                    w.writerow({"period": period, "date": date.isoformat(),
                                "newspaper": title, "object_id": hit["object_id"],
                                "title": hit["title"], "license": hit["license"],
                                "bytes": size})
                    f.flush()
                    done.add((period, hit["object_id"]))
                    have += 1
                    print(f"{period} {have:3d}/{args.per_period} {date} {title} ({size // 1024} kB)")
                    break  # one title per date keeps dates spread evenly
            print(f"{period}: {have} issues")


if __name__ == "__main__":
    main()
