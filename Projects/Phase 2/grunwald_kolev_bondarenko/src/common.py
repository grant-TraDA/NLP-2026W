"""Shared helpers: paths, answer normalisation, metrics, timing and memory."""
from __future__ import annotations

import json
import os
import platform
import re
import string
import subprocess
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:  # explicit: Windows defaults to cp1252
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- metrics
# Official HotpotQA normalisation (hotpot_evaluate_v1.py).
def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


def f1_score(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred), normalize_answer(gold)
    if p in {"yes", "no", "noanswer"} or g in {"yes", "no", "noanswer"}:
        if p != g:
            return 0.0
    pt, gt = p.split(), g.split()
    common = Counter(pt) & Counter(gt)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(pt), same / len(gt)
    return 2 * prec * rec / (prec + rec)


# ---------------------------------------------------------------- resources
def peak_rss_gb() -> float:
    """Peak resident set size of this process in GB (macOS, Linux and Windows)."""
    try:
        import resource  # Unix only
    except ImportError:  # Windows: psutil reports the peak working set in bytes
        import psutil
        return psutil.Process().memory_info().peak_wset / 1024**3
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    div = 1024**3 if platform.system() == "Darwin" else 1024**2  # macOS bytes, Linux KB
    return r / div


class Timer:
    def __init__(self):
        self.stages: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str):
        t0 = time.perf_counter()
        yield
        self.stages[name] = self.stages.get(name, 0.0) + time.perf_counter() - t0


def _ram_bytes() -> int:
    try:
        import psutil
        return int(psutil.virtual_memory().total)
    except ImportError:
        return 0


def hardware_info() -> dict:
    def sh(cmd):
        try:
            return subprocess.check_output(cmd, shell=True, text=True).strip()
        except Exception:
            return None

    return {
        "machine": platform.machine(),
        "os": platform.platform(),
        "cpu": sh("sysctl -n machdep.cpu.brand_string") if platform.system() == "Darwin" else platform.processor(),
        "ram_gb": round(_ram_bytes() / 1024**3, 1),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }
