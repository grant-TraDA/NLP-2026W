"""CER and WER of OCR outputs per period.

Usage: python scripts/eval_ocr.py data/interim/ocr_*.csv [--gt ...]
"""
import argparse
from pathlib import Path

import pandas as pd

from src.ocr.cer import bootstrap_ci
from src.periods import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outputs", nargs="+")
    ap.add_argument("--gt", default=ROOT / "data/gt/headline_boxes.csv")
    args = ap.parse_args()

    gt = pd.read_csv(args.gt)
    gt = gt[gt["text"].fillna("").str.strip() != ""]
    period = pd.read_csv(ROOT / "data/raw/harvest.csv").set_index("object_id")["period"]
    rows = []
    for path in args.outputs:
        out = pd.read_csv(path)
        name = Path(path).stem.removeprefix("ocr_")
        m = gt.merge(out[["box_id", "text"]], on="box_id", how="left", suffixes=("_gt", "_ocr"))
        m["text_ocr"] = m["text_ocr"].fillna("")  # a missing output counts as empty
        m["period"] = m["object_id"].map(period).fillna("unknown")
        for per, g in list(m.groupby("period")) + [("all", m)]:
            pairs = list(zip(g["text_gt"].astype(str), g["text_ocr"].astype(str)))
            c, c_lo, c_hi = bootstrap_ci(pairs, metric="cer")
            w, w_lo, w_hi = bootstrap_ci(pairs, metric="wer")
            rows.append({"system": name, "period": per, "n": len(pairs),
                         "cer": round(c, 4), "cer_lo": round(c_lo, 4), "cer_hi": round(c_hi, 4),
                         "wer": round(w, 4), "wer_lo": round(w_lo, 4), "wer_hi": round(w_hi, 4)})
            print(f"{name:20} {per:11} n={len(pairs):4} CER={c:.3f} [{c_lo:.3f}, {c_hi:.3f}] "
                  f"WER={w:.3f}")
    out_path = ROOT / "reports/eval_ocr.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
