"""Evaluate spelling normalization against the text_modern column of the ground truth.

Usage: python scripts/eval_normalization.py [--ocr data/interim/ocr_alto_none.csv]
"""
import argparse
import sys

import pandas as pd

from src.headlines.normalize import evaluate
from src.periods import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default=ROOT / "data/gt/headline_boxes.csv")
    ap.add_argument("--ocr", help="OCR output CSV to normalize instead of the transcription")
    args = ap.parse_args()

    gt = pd.read_csv(args.gt)
    if "text_modern" not in gt:
        sys.exit("ground truth has no text_modern column")
    gt = gt[gt["text_modern"].fillna("").str.strip() != ""]
    if args.ocr:
        out = pd.read_csv(args.ocr)[["box_id", "text"]].rename(columns={"text": "input"})
        gt = gt.merge(out, on="box_id", how="left")
        gt["input"] = gt["input"].fillna("")
    else:
        gt["input"] = gt["text"].fillna("")
    period = pd.read_csv(ROOT / "data/raw/harvest.csv").set_index("object_id")["period"]
    gt["period"] = gt["object_id"].map(period).fillna("unknown")
    for per, g in list(gt.groupby("period")) + [("all", gt)]:
        r = evaluate(list(zip(g["input"].astype(str), g["text_modern"].astype(str))))
        print(f"{per:11} n={len(g):4} CER {r['cer_before']:.3f} -> {r['cer_after']:.3f} "
              f"(RER {r['rer']:+.2f}), changed {r['changed']:.3f}, "
              f"changes/errors {r['change_error_ratio']:.2f}")


if __name__ == "__main__":
    main()
