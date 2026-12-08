"""Run directories: every evaluator execution is archived in runs/<run_id>/ and never overwritten.

Each run folder contains evaluations.{csv,json}, config.json (evaluator, model, prompt hash,
rubric version, parser, sample, git commit), runtime.json and, for LLM runs, usage.json and
raw_responses.jsonl.
"""

import datetime as dt
from pathlib import Path

from emnlp_audit import paths

COMPARE_FIELDS = ("evidence_status", "derived_compliance", "evidence_quote", "location")


def make_run_id(split: str, evaluator: str, rubric_version: str, date: dt.date | None = None, suffix: str = "") -> str:
    date = date or dt.date.today()
    return f"{date.isoformat()}_{split}_{evaluator}_rubric-v{rubric_version}{suffix}"


def create_run_dir(run_id: str, unique: bool = False) -> Path:
    run_dir = paths.RUNS_DIR / run_id
    if run_dir.exists() and unique:
        k = 2
        while (paths.RUNS_DIR / f"{run_id}-{k}").exists():
            k += 1
        run_dir = paths.RUNS_DIR / f"{run_id}-{k}"
    if run_dir.exists():
        raise SystemExit(
            f"Run directory already exists: {run_dir}\n"
            "Runs are archived and never overwritten; use --run-id to choose a new name."
        )
    run_dir.mkdir(parents=True)
    return run_dir


def resolve_run_dir(run: str) -> Path:
    """Accept a run id (folder name under runs/) or a path."""
    candidate = Path(run)
    if not candidate.exists():
        candidate = paths.RUNS_DIR / run
    if not (candidate / "evaluations.json").exists():
        raise SystemExit(f"No evaluations.json found for run '{run}' (looked in {candidate}).")
    return candidate


def compare_evaluations(reference: list[dict], new: list[dict], fields=COMPARE_FIELDS) -> dict:
    """Compare two evaluation lists record by record on (anthology_id, item_id)."""
    ref = {(r["anthology_id"], r["item_id"]): r for r in reference}
    cur = {(r["anthology_id"], r["item_id"]): r for r in new}
    diffs = []
    for key in sorted(set(ref) | set(cur)):
        a, b = ref.get(key), cur.get(key)
        if a is None or b is None:
            diffs.append({"anthology_id": key[0], "item_id": key[1], "field": "presence",
                          "reference": a is not None, "new": b is not None})
            continue
        for f in fields:
            if str(a.get(f, "")) != str(b.get(f, "")):
                diffs.append({"anthology_id": key[0], "item_id": key[1], "field": f,
                              "reference": a.get(f), "new": b.get(f)})
    keys_diff = {(d["anthology_id"], d["item_id"]) for d in diffs}
    status_diff = {(d["anthology_id"], d["item_id"]) for d in diffs if d["field"] in ("evidence_status", "presence")}
    return {
        "n_compared": len(set(ref) | set(cur)),
        "n_different": len(keys_diff),
        "n_status_different": len(status_diff),
        "identical": not diffs,
        "fields_compared": list(fields),
        "differences": diffs,
    }
