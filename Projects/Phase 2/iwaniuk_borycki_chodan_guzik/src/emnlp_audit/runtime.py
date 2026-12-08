"""Measured runtime and memory of every pipeline stage.

`measure_stage` records wall-clock time, CPU time (user + system, this process and finished child
processes) and peak resident set size (RSS) of the process, plus the number of items processed and
the hardware description. Each record is written to `<out_dir>/runtime.json` (when given) and
appended to `results/runtime/runtime_log.jsonl`; `aggregate()` writes the latest record per
(stage, split) to `results/runtime/runtime_memory.{json,csv}`.

Peak RSS comes from `resource.getrusage(...).ru_maxrss`, which macOS reports in **bytes** and Linux
in **kilobytes**; both are converted to MB. It is the high-water mark of the whole process, so each
stage is run as its own script/process to make the value attributable to that stage.
There is no training stage in this project (prompted LLM via API, no fine-tuning, no GPU).
"""

import datetime as dt
import json
import resource
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from emnlp_audit import paths
from emnlp_audit.files import write_csv, write_json
from emnlp_audit.provenance import git_info, hardware_info

LOG_PATH = paths.RUNTIME_DIR / "runtime_log.jsonl"


def peak_rss_mb(who: int = resource.RUSAGE_SELF) -> float:
    raw = resource.getrusage(who).ru_maxrss
    divisor = 1024 * 1024 if sys.platform == "darwin" else 1024  # bytes on macOS, KB on Linux
    return round(raw / divisor, 1)


def _cpu_seconds() -> float:
    s = resource.getrusage(resource.RUSAGE_SELF)
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime


class StageRecord(dict):
    """Mutable record yielded by `measure_stage`; set `n_items` / add `extra` fields inside the block."""


@contextmanager
def measure_stage(stage: str, split: str = "", out_dir: Path | None = None, n_items: int | None = None,
                  log: bool = True, **extra):
    rec = StageRecord(stage=stage, split=split, n_items=n_items, **extra)
    t0, c0 = time.perf_counter(), _cpu_seconds()
    started = dt.datetime.now().isoformat(timespec="seconds")
    status = "ok"
    try:
        yield rec
    except BaseException as e:  # record failed / interrupted stages too
        status = f"error: {type(e).__name__}"
        raise
    finally:
        wall = time.perf_counter() - t0
        cpu = _cpu_seconds() - c0
        n = rec.get("n_items")
        rec.update({
            "status": status,
            "started": started,
            "wall_time_sec": round(wall, 3),
            "cpu_time_sec": round(cpu, 3),
            "peak_rss_mb": peak_rss_mb(),
            "peak_rss_children_mb": peak_rss_mb(resource.RUSAGE_CHILDREN),
            "wall_time_per_item_sec": round(wall / n, 4) if n else None,
            "hardware": hardware_info(),
            **git_info(),
        })
        if out_dir is not None:
            write_json(Path(out_dir) / "runtime.json", dict(rec))
        if log:
            append_log(dict(rec))


def append_log(rec: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_log() -> list[dict]:
    if not LOG_PATH.exists():
        return []
    return [json.loads(line) for line in LOG_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]


CSV_FIELDS = [
    "stage", "split", "run_id", "status", "started", "n_items", "work_items", "wall_time_sec", "wall_time_per_item_sec",
    "cpu_time_sec", "peak_rss_mb", "llm_calls", "llm_latency_mean_sec", "llm_latency_p95_sec",
    "llm_prompt_tokens", "llm_completion_tokens", "llm_reasoning_tokens", "llm_cost_usd", "git_commit", "cpu_model",
]


def aggregate() -> dict:
    """Keep one successful record per (stage, split, run_id) and write json + csv summaries.

    Preference: the latest record that did real work (`work_items` > 0, e.g. PDFs actually downloaded
    or parsed rather than served from disk/cache); otherwise the latest record.
    """
    latest, latest_work = {}, {}
    for rec in read_log():
        if rec.get("status") != "ok":
            continue
        key = (rec.get("stage"), rec.get("split"), rec.get("run_id", ""))
        latest[key] = rec
        if rec.get("work_items", rec.get("n_downloaded", 1)) > 0:
            latest_work[key] = rec
    latest = {k: latest_work.get(k, v) for k, v in latest.items()}
    rows = [latest[k] for k in sorted(latest, key=lambda k: tuple(str(x) for x in k))]
    # Hardware of the most recent record (rows are sorted by key, not time); every row keeps its own.
    hw = max(rows, key=lambda r: r.get("started", ""))["hardware"] if rows else hardware_info()
    distinct = {json.dumps(r.get("hardware"), sort_keys=True) for r in rows if r.get("hardware")}
    out = {
        "n_distinct_machines": len(distinct),
        "note": ("Measured on the machine below; wall/CPU time in seconds, peak RSS in MB (process "
                 "high-water mark, one process per stage). No training stage exists: the LLM evaluator "
                 "is prompted through the OpenRouter API (remote inference, no fine-tuning, no GPU)."),
        "hardware": hw,
        "stages": rows,
    }
    write_json(paths.RUNTIME_DIR / "runtime_memory.json", out)
    write_csv(paths.RUNTIME_DIR / "runtime_memory.csv",
              [{**{k: r.get(k, "") for k in CSV_FIELDS}, "cpu_model": (r.get("hardware") or {}).get("cpu_model", "")}
               for r in rows], CSV_FIELDS)
    return out
