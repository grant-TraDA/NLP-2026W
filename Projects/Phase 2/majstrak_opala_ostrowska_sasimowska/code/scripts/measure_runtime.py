"""Wall time and peak memory of the offline pipeline stages (median of 3 runs).

Harvesting is network-bound and is not timed here. Stages: headline detection on the
downloaded Polona pages (ALTO), text quality on all selected headlines, and the class
annotation analysis with its bootstrap.

Usage: python scripts/measure_runtime.py [--pages 100] [--runs 3]
"""
import argparse
import json
import platform
import statistics
import time
import zipfile

import pandas as pd
import psutil

from annotation_results import boot_ci, item_table
from src.harvest.alto import line_headline_candidates, merge_adjacent, parse_lines
from src.headlines.variants import lines_in, split_title
from src.ocr.confidence import text_confidence
from src.headlines import normalize as norm_mod
from src.ocr import postcorrect
from src.ocr.postcorrect import correct
from src.periods import ROOT


def detection(zips):
    n = 0
    for z in zips:
        with zipfile.ZipFile(z) as f:
            if "pages/page0.xml" not in f.namelist():
                continue
            lines = parse_lines(f.read("pages/page0.xml"))
        for box in merge_adjacent(line_headline_candidates(lines)):
            split_title(lines_in(box, lines))
            n += 1
    return n


def text_quality(texts):
    for f in (postcorrect.correct_word, postcorrect.zipf, norm_mod.zipf):
        f.cache_clear()   # time the real work, not the cache
    return [(correct(t)[0], text_confidence(t)) for t in texts]


def annotation(labels):
    import numpy as np
    t = item_table(labels)
    return boot_ci(t["majority"].to_numpy(), np.random.default_rng(0))


def timed(fn, arg, runs):
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn(arg)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pages", type=int, default=100)
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    zips = [z for z in sorted((ROOT / "data/raw/alto").glob("*.zip"))
            if "pages/page0.xml" in zipfile.ZipFile(z).namelist()][:args.pages]
    texts = pd.read_csv(ROOT / "data/processed/headlines.csv")["text_raw"].astype(str).tolist()
    labels = pd.read_csv(ROOT / "data/batches_filled/labels_long.csv")
    proc = psutil.Process()
    rows = []
    for name, fn, arg, unit, n in (
            ("headline detection (ALTO pages)", detection, zips, "pages", len(zips)),
            ("OCR post-correction + confidence", text_quality, texts, "headlines", len(texts)),
            ("annotation analysis + bootstrap", annotation, labels, "labels", len(labels))):
        sec = timed(fn, arg, args.runs)
        rows.append({"stage": name, "items": n, "unit": unit, "seconds": round(sec, 2),
                     "per_hour": round(n / sec * 3600), "rss_mb": round(proc.memory_info().rss / 2**20)})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    peak = getattr(proc.memory_info(), "peak_wset", None)
    hw = {"cpu": platform.processor(), "logical_cpus": psutil.cpu_count(),
          "ram_gb": round(psutil.virtual_memory().total / 2**30, 1), "python": platform.python_version(),
          "os": platform.platform(), "peak_mb": round(peak / 2**20) if peak else None}
    print(json.dumps(hw))
    out.to_csv(ROOT / "reports/runtime.csv", index=False)


if __name__ == "__main__":
    main()
