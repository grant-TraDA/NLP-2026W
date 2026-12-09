"""Headline candidates from the downloaded ALTO files.

Usage: python scripts/extract_alto.py [--pages 0] [--level line]
"""
import argparse
import zipfile
from pathlib import Path

import pandas as pd

from src.harvest.alto import (headline_candidates, line_headline_candidates,
                              parse_blocks, parse_lines)
from src.ocr.confidence import text_confidence
from src.periods import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alto", default=ROOT / "data/raw/alto")
    ap.add_argument("--meta", default=ROOT / "data/raw/harvest.csv")
    ap.add_argument("--pages", type=int, nargs="*", default=[0],
                    help="page numbers inside the zip (0 = front page)")
    ap.add_argument("--level", choices=["line", "block"], default="line",
                    help="line: runs of tall lines (finds headlines inside article blocks)")
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--out", default=ROOT / "data/interim/alto_candidates.csv")
    args = ap.parse_args()

    meta = pd.read_csv(args.meta).drop_duplicates("object_id").set_index("object_id")
    rows = []
    for path in sorted(Path(args.alto).glob("*.zip")):
        oid = path.stem
        if oid not in meta.index:
            continue
        info = meta.loc[oid]
        with zipfile.ZipFile(path) as z:
            for page in args.pages:
                name = f"pages/page{page}.xml"
                if name not in z.namelist():
                    continue
                xml = z.read(name)
                if args.level == "line":
                    cands = line_headline_candidates(parse_lines(xml))[:args.top_k]
                else:
                    cands = headline_candidates(parse_blocks(xml), top_k=args.top_k)
                for rank, b in enumerate(cands, 1):
                    rows.append({
                        "object_id": oid, "page": page, "rank": rank, "keep": "",
                        "newspaper": info["newspaper"], "date": info["date"],
                        "license": info["license"],
                        "source": f"https://polona.pl/item/{oid}",
                        "text": b.text, "conf": text_confidence(b.text),
                        "size": round(b.size, 1),
                        "bbox": f"{b.hpos:.0f},{b.vpos:.0f},{b.width:.0f},{b.height:.0f}",
                    })
    df = pd.DataFrame(rows)

    out = Path(args.out)
    if out.exists():  # keep manual review already done
        old = pd.read_csv(out, dtype={"keep": str})
        old = old[old["keep"].notna() & (old["keep"] != "")]
        done = old.set_index(["object_id", "page", "text"])["keep"]
        key = pd.MultiIndex.from_frame(df[["object_id", "page", "text"]])
        df["keep"] = done.reindex(key).fillna("").values
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"{len(df)} candidates from {df['object_id'].nunique()} issues -> {out}")
    print(df.groupby(df["date"].astype(str).str[:4]).size().to_string())


if __name__ == "__main__":
    main()
