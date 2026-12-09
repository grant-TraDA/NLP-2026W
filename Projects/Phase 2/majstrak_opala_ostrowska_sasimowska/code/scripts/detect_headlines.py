"""Headline boxes from the ALTO layout on the downloaded page images.

Usage: python scripts/detect_headlines.py [--level line] [--viz]
"""
import argparse
import zipfile
from pathlib import Path

import pandas as pd

from src.layout.detect import alto_boxes
from src.periods import ROOT


def draw(image_path: Path, boxes, dest: Path):
    import cv2

    img = cv2.imread(str(image_path))
    for b in boxes:
        cv2.rectangle(img, (int(b.x), int(b.y)), (int(b.x + b.w), int(b.y + b.h)), (0, 0, 255), 3)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", choices=["block", "line"], default="block",
                    help="whole blocks with large type, or runs of tall lines")
    ap.add_argument("--size-from", choices=["style", "height"], default="style")
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--min-ratio", type=float, help="default 1.5 (block) / 1.6 (line)")
    ap.add_argument("--name", help="output name (default: alto_line or alto_<size-from>)")
    ap.add_argument("--viz", action="store_true")
    args = ap.parse_args()

    if args.min_ratio is None:
        args.min_ratio = 1.6 if args.level == "line" else 1.5
    name = args.name or ("alto_line" if args.level == "line" else f"alto_{args.size_from}")
    pages = pd.read_csv(ROOT / "data/raw/images.csv")

    rows = []
    for _, p in pages.iterrows():
        image = ROOT / "data/raw/images" / p["file"]
        with zipfile.ZipFile(ROOT / "data/raw/alto" / f"{p['object_id']}.zip") as z:
            xml = z.read(f"pages/page{int(p['page'])}.xml")
        boxes = alto_boxes(xml, int(p["width"]), int(p["height"]), size_from=args.size_from,
                           top_k=args.top_k, min_ratio=args.min_ratio, level=args.level)
        for b in boxes:
            rows.append({"object_id": p["object_id"], "page": int(p["page"]),
                         "x": round(b.x, 1), "y": round(b.y, 1), "w": round(b.w, 1),
                         "h": round(b.h, 1), "score": round(b.score, 4), "text": b.text})
        if args.viz:
            draw(image, boxes, ROOT / "data/interim/viz" / name / p["file"])

    out = ROOT / f"data/interim/detections_{name}.csv"
    pd.DataFrame(rows, columns=["object_id", "page", "x", "y", "w", "h", "score", "text"]) \
        .to_csv(out, index=False, encoding="utf-8-sig")
    print(f"{len(rows)} boxes on {len(pages)} pages -> {out}")


if __name__ == "__main__":
    main()
