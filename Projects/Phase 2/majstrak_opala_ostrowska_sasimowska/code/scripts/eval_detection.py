"""Precision/recall of headline detection per period.

Usage: python scripts/eval_detection.py data/labelstudio/detections_line.csv [--gt ...]
"""
import argparse
from pathlib import Path

import pandas as pd

from src.layout.detect import Box
from src.layout.evaluate import evaluate_pages
from src.periods import ROOT


def boxes(df: pd.DataFrame) -> dict:
    out = {}
    for (oid, page), g in df.groupby(["object_id", "page"]):
        out[(oid, int(page))] = [Box(r.x, r.y, r.w, r.h, getattr(r, "score", 1.0))
                                 for r in g.itertuples()]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions", nargs="+")
    ap.add_argument("--gt", default=ROOT / "data/gt/headline_boxes.csv")
    ap.add_argument("--pages", help="CSV of completed pages from labelstudio_to_gt.py --pages-out")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/eval_detection.csv")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--cover", type=float, default=0.6)
    args = ap.parse_args()

    gold = boxes(pd.read_csv(args.gt))
    if args.pages:
        for row in pd.read_csv(args.pages).itertuples():
            gold.setdefault((row.object_id, int(row.page)), [])
    if not gold:
        ap.error("No completed pages to evaluate.")
    period = pd.read_csv(ROOT / "data/raw/harvest.csv").drop_duplicates("object_id").set_index("object_id")["period"]
    rows = []
    for path in args.predictions:
        pred = boxes(pd.read_csv(path))
        name = Path(path).stem.removeprefix("detections_")
        by_period = {}
        for key, g in gold.items():
            per = "prl" if str(key[0]).startswith("wbc") else period.get(key[0], "unknown")
            by_period.setdefault(per, []).append((pred.get(key, []), g))
        by_period["all"] = [pg for v in list(by_period.values()) for pg in v]
        for per, pages in by_period.items():
            res = evaluate_pages(pages, iou_threshold=args.iou, cover=args.cover)
            row = {"method": name, "period": per, "pages": res["pages"], "n_gold": res["n_gold"]}
            for k, (v, lo, hi) in ((k, v) for k, v in res.items() if isinstance(v, tuple)):
                row[k], row[f"{k}_lo"], row[f"{k}_hi"] = round(v, 3), round(lo, 3), round(hi, 3)
            rows.append(row)
            print(f"{name:18} {per:11} pages={res['pages']:3} "
                  f"IoU P={res['iou_precision'][0]:.2f} R={res['iou_recall'][0]:.2f}  "
                  f"cover P={res['cov_precision'][0]:.2f} R={res['cov_recall'][0]:.2f} "
                  f"[{res['cov_recall'][1]:.2f}, {res['cov_recall'][2]:.2f}]")
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
