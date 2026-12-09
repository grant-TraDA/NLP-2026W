"""Precision and recall of headline detection (IoU matching and area coverage)."""
import random

import numpy as np

from src.layout.detect import Box


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy = max(0.0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    inter = ix * iy
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def match_iou(pred: list[Box], gold: list[Box], threshold: float = 0.5) -> tuple[int, int, int]:
    """(true positives, n predicted, n gold) with greedy one-to-one matching by IoU."""
    pairs = sorted(((iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gold)),
                   reverse=True)
    used_p, used_g, tp = set(), set(), 0
    for v, i, j in pairs:
        if v < threshold:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            tp += 1
    return tp, len(pred), len(gold)


def _covered(target: Box, others: list[Box]) -> float:
    """Share of `target` covered by the union of `others` (raster, exact for boxes)."""
    if target.area <= 0:
        return 0.0
    x0, y0 = int(np.floor(target.x)), int(np.floor(target.y))
    x1, y1 = int(np.ceil(target.x + target.w)), int(np.ceil(target.y + target.h))
    mask = np.zeros((max(y1 - y0, 1), max(x1 - x0, 1)), bool)
    for o in others:
        ox0, oy0 = int(np.floor(o.x)) - x0, int(np.floor(o.y)) - y0
        ox1, oy1 = int(np.ceil(o.x + o.w)) - x0, int(np.ceil(o.y + o.h)) - y0
        mask[max(oy0, 0):max(oy1, 0), max(ox0, 0):max(ox1, 0)] = True
    return float(mask.mean())


def match_coverage(pred: list[Box], gold: list[Box], cover: float = 0.6):
    """(correct detections, n predicted, found gold, n gold)."""
    correct = sum(_covered(p, gold) >= cover for p in pred)
    found = sum(_covered(g, pred) >= cover for g in gold)
    return correct, len(pred), found, len(gold)


def prf(tp_pred: int, n_pred: int, tp_gold: int, n_gold: int) -> dict:
    p = tp_pred / n_pred if n_pred else float("nan")
    r = tp_gold / n_gold if n_gold else float("nan")
    f = 2 * p * r / (p + r) if n_pred and n_gold and (p + r) > 0 else 0.0
    return {"precision": p, "recall": r, "f1": f}


def evaluate_pages(pages: list[tuple[list[Box], list[Box]]], iou_threshold: float = 0.5,
                   cover: float = 0.6, n_boot: int = 1000, seed: int = 0) -> dict:
    """Micro-averaged P/R/F1 over pages, with 95% bootstrap CIs (resampling pages)."""
    rows = []
    for pred, gold in pages:
        tp, n_p, n_g = match_iou(pred, gold, iou_threshold)
        c_p, _, c_g, _ = match_coverage(pred, gold, cover)
        rows.append((tp, n_p, n_g, c_p, c_g))
    arr = np.array(rows, dtype=float).reshape(-1, 5)

    def stats(a):
        tp, n_p, n_g, c_p, c_g = a.sum(axis=0)
        return {**{f"iou_{k}": v for k, v in prf(tp, n_p, tp, n_g).items()},
                **{f"cov_{k}": v for k, v in prf(c_p, n_p, c_g, n_g).items()}}

    point = stats(arr)
    rng = random.Random(seed)
    boots = [stats(arr[[rng.randrange(len(arr)) for _ in range(len(arr))]])
             for _ in range(n_boot)] if len(arr) else []
    out = {"pages": len(arr), "n_gold": int(arr[:, 2].sum()) if len(arr) else 0}
    for k, v in point.items():
        vals = sorted(b[k] for b in boots if not np.isnan(b[k]))
        lo = vals[int(0.025 * len(vals))] if vals else float("nan")
        hi = vals[int(0.975 * len(vals)) - 1] if vals else float("nan")
        out[k] = (v, lo, hi)
    return out
