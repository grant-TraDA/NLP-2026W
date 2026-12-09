"""Convert a Label Studio JSON export of headline boxes to data/gt/headline_boxes.csv.

Usage: python scripts/labelstudio_to_gt.py export.json
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

from src.periods import ROOT

# Polona: <object_id>_p<page>.jpg; WBC (PRL): wbc<edition>_p<page>.jpg
NAME = re.compile(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|wbc\d+)_p(\d+)\.jpe?g")


def annotated_pages(tasks: list[dict]):
    for task in tasks:
        annotations = [a for a in task.get("annotations", []) if not a.get("was_cancelled") and not a.get("skipped")]
        image = task.get("data", {}).get("image", "")
        m = NAME.search(str(image))
        if not m:
            raise ValueError(f"cannot read object_id/page from image name: {image}")
        if annotations:
            yield m.group(1), int(m.group(2)), annotations[-1]["result"]


def convert(tasks: list[dict]) -> pd.DataFrame:
    rows = []
    for oid, page, results in annotated_pages(tasks):
        texts = {r["id"]: (r["value"].get("text") or [""])[0]
                 for r in results if r.get("type") == "textarea"}
        n = 0
        for r in results:
            if r.get("type") != "rectanglelabels":
                continue
            v, W, H = r["value"], r["original_width"], r["original_height"]
            n += 1
            rows.append({"box_id": f"{oid}_p{page}_{n}", "object_id": oid, "page": page,
                         "x": round(v["x"] / 100 * W, 1), "y": round(v["y"] / 100 * H, 1),
                         "w": round(v["width"] / 100 * W, 1), "h": round(v["height"] / 100 * H, 1),
                         "text": texts.get(r["id"], "")})
    return pd.DataFrame(rows, columns=["box_id", "object_id", "page", "x", "y", "w", "h", "text"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export", help="Label Studio JSON export")
    ap.add_argument("--out", default=ROOT / "data/gt/headline_boxes.csv")
    ap.add_argument("--pages-out", type=Path, help="write completed pages, including pages with zero boxes")
    args = ap.parse_args()
    with open(args.export, encoding="utf-8") as f:
        tasks = json.load(f)
    df = convert(tasks)
    pages = pd.DataFrame(((oid, page) for oid, page, _ in annotated_pages(tasks)),
                         columns=["object_id", "page"]).drop_duplicates()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    if args.pages_out:
        args.pages_out.parent.mkdir(parents=True, exist_ok=True)
        pages.to_csv(args.pages_out, index=False, encoding="utf-8-sig")
    print(f"{len(df)} boxes on {len(pages)} completed pages -> {out}")


if __name__ == "__main__":
    main()
