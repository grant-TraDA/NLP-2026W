"""OCR the headline boxes with the chosen engines and preprocessing.

Usage: python scripts/run_ocr.py --engines alto easyocr [--prep none clean binary] [--boxes ...]
"""
import argparse
import zipfile

import cv2
import pandas as pd

from src.layout.preprocess import crop, preprocess
from src.ocr.engines import EasyOcrEngine, TesseractEngine, alto_text_in_box
from src.periods import ROOT

PREP = {"none": (), "clean": ("gray", "denoise", "contrast"),
        "binary": ("gray", "denoise", "contrast", "binarize")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", nargs="+", default=["alto"],
                    choices=["alto", "easyocr", "tesseract"])
    ap.add_argument("--prep", nargs="+", default=["none", "clean"], choices=list(PREP))
    ap.add_argument("--boxes", default=ROOT / "data/gt/headline_boxes.csv")
    args = ap.parse_args()

    boxes = pd.read_csv(args.boxes)
    pages = pd.read_csv(ROOT / "data/raw/images.csv").set_index(["object_id", "page"])
    if "box_id" not in boxes:  # detections have no ids: number them
        boxes["box_id"] = [f"{o}_p{p}_d{i}" for i, (o, p) in
                           enumerate(zip(boxes["object_id"], boxes["page"]), 1)]
    keys = ["box_id", "object_id", "page", "x", "y", "w", "h"]

    for name in args.engines:
        if name == "alto":
            rows = []
            for (oid, page), g in boxes.groupby(["object_id", "page"]):
                p = pages.loc[(oid, page)]
                with zipfile.ZipFile(ROOT / "data/raw/alto" / f"{oid}.zip") as z:
                    xml = z.read(f"pages/page{int(page)}.xml")
                for r in g.itertuples():
                    text = alto_text_in_box(xml, (r.x, r.y, r.w, r.h), int(p.width), int(p.height))
                    rows.append({**{k: getattr(r, k) for k in keys}, "text": text, "conf": None})
            write(rows, "alto", "none")
            continue

        engine = EasyOcrEngine() if name == "easyocr" else TesseractEngine()
        for prep in args.prep:
            rows = []
            for (oid, page), g in boxes.groupby(["object_id", "page"]):
                img = cv2.imread(str(ROOT / "data/raw/images" / pages.loc[(oid, page)].file))
                for r in g.itertuples():
                    piece = preprocess(crop(img, (r.x, r.y, r.w, r.h)), PREP[prep]) \
                        if PREP[prep] else crop(img, (r.x, r.y, r.w, r.h))
                    text, conf = engine(piece)
                    rows.append({**{k: getattr(r, k) for k in keys}, "text": text,
                                 "conf": round(conf, 4)})
            write(rows, name, prep)


def write(rows, engine, prep):
    out = ROOT / f"data/interim/ocr_{engine}_{prep}.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"{engine}/{prep}: {len(rows)} boxes -> {out}")


if __name__ == "__main__":
    main()
