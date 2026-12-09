"""Download front-page images of the harvested public-domain issues (IIIF).

Usage: python scripts/harvest_images.py [--pages 0] [--width 1952]
"""
import argparse
import csv

import pandas as pd

from src.harvest.images import download_page, page_services
from src.harvest.polona import PUBLIC_DOMAIN
from src.periods import ROOT

FIELDS = ["object_id", "page", "file", "width", "height", "service"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, nargs="*", default=[0], help="0 = front page")
    ap.add_argument("--width", type=int, default=1952)
    args = ap.parse_args()

    issues = pd.read_csv(ROOT / "data/raw/harvest.csv")
    issues = issues[issues["license"] == PUBLIC_DOMAIN]
    out_dir = ROOT / "data/raw/images"
    out_dir.mkdir(parents=True, exist_ok=True)
    index = ROOT / "data/raw/images.csv"
    done = set()
    if index.exists():
        done = {(r["object_id"], int(r["page"])) for r in csv.DictReader(open(index, encoding="utf-8"))}

    with open(index, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if not done:
            w.writeheader()
        for oid in issues["object_id"]:
            todo = [p for p in args.pages if (oid, p) not in done]
            if not todo:
                continue
            try:
                services = page_services(oid)
            except Exception as e:
                print(f"{oid}: contents error {e}")
                continue
            for p in todo:
                if p >= len(services):
                    continue
                dest = out_dir / f"{oid}_p{p}.jpg"
                try:
                    width, height = download_page(services[p], dest, args.width or None)
                except Exception as e:
                    print(f"{oid} p{p}: download error {e}")
                    continue
                w.writerow({"object_id": oid, "page": p, "file": dest.name,
                            "width": width, "height": height, "service": services[p]})
                f.flush()
                print(f"{oid} p{p}: {width}x{height}")


if __name__ == "__main__":
    main()
