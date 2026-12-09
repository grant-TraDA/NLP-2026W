"""Front-page images of the WBC (PRL) issues used in review, for the review sheet only.

Usage: python scripts/fetch_wbc_pages.py
"""
import argparse
import random
import tempfile
from pathlib import Path

import pandas as pd

from src.harvest.wbc import download
from src.periods import ROOT

ZOOM = 1.5


def needed_editions() -> list[str]:
    files = [ROOT / "data/processed/headlines.csv", ROOT / "data/interim/reserve.csv"]
    rows = pd.concat([pd.read_csv(f) for f in files if f.exists()], ignore_index=True)
    rows = rows[rows["cand_file"] == "pdf_candidates.csv"]
    cand = pd.read_csv(ROOT / "data/interim/pdf_candidates.csv")
    return sorted(cand.loc[rows["cand_row"].astype(int), "edition"].astype(str).unique())


def main():
    import fitz  # PyMuPDF

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--for-detection", type=int, metavar="N",
                    help="ensure N PRL first-page images with matching local OCR")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    if args.for_detection is not None and args.for_detection < 1:
        ap.error("--for-detection must be positive")
    meta = pd.read_csv(ROOT / "data/raw/wbc_harvest.csv").astype({"edition": str}).set_index("edition")
    out = ROOT / "data/raw/wbc_pages"
    out.mkdir(parents=True, exist_ok=True)
    if args.for_detection is None:
        editions = needed_editions()
    else:
        editions = sorted({p.stem for p in (ROOT / "data/raw/wbc").glob("*.json")} & set(meta.index))
        if not editions:
            ap.error("No WBC OCR JSON files with matching metadata. Extract data/raw/wbc from the team archive.")
        random.Random(args.seed).shuffle(editions)
    todo = [e for e in editions if not (out / f"{e}.jpg").exists()]
    ready = len(editions) - len(todo)
    print(f"{len(todo)} pages to render")
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work) / "page.pdf"
        for i, edition in enumerate(todo, 1):
            if args.for_detection is not None and ready >= args.for_detection:
                break
            try:
                download(meta.loc[edition, "pdf"], tmp)
                with fitz.open(tmp) as doc:
                    doc[0].get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM)).save(out / f"{edition}.jpg")
                ready += 1
                print(f"{i}/{len(todo)} {edition}")
            except Exception as e:
                print(f"{edition}: {type(e).__name__} {str(e)[:80]}")
            finally:
                tmp.unlink(missing_ok=True)
    if args.for_detection is not None:
        print(f"PRL pages available: {ready}/{args.for_detection}")
        if ready < args.for_detection:
            ap.exit(1, "The requested number of PRL pages is unavailable.\n")


if __name__ == "__main__":
    main()
