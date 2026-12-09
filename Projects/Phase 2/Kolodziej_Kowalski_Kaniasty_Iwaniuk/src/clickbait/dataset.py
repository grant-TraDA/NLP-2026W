from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

WHITESPACE_RE = re.compile(r"\s+")


def normalize_teaser(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text.strip().lower())


def teaser_from_post_text(post_text: Any) -> str:
    if post_text is None:
        return ""
    if isinstance(post_text, list):
        parts = [str(p) for p in post_text if p is not None]
        return " ".join(parts).strip()
    return str(post_text).strip()


def article_group_key(target_title: Any, instance_id: str) -> str:
    if target_title is None:
        return f"singleton:{instance_id}"
    title = str(target_title).strip()
    if not title:
        return f"singleton:{instance_id}"
    return normalize_teaser(title)


def truth_to_label(truth_class: str) -> int:
    normalized = truth_class.replace("-", "_")
    if normalized == "clickbait":
        return 1
    if normalized == "no_clickbait":
        return 0
    raise ValueError(f"Unknown truthClass: {truth_class!r}")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_raw_frame(instances_path: Path, truth_path: Path) -> pd.DataFrame:
    instance_rows = load_jsonl(instances_path)
    instances = {row["id"]: row for row in instance_rows}
    truth_rows = load_jsonl(truth_path)
    if len(instances) != len(instance_rows) or len({row["id"] for row in truth_rows}) != len(truth_rows):
        raise ValueError("Duplicate IDs in instances or truth")
    if set(instances) != {row["id"] for row in truth_rows}:
        raise ValueError("Instance and truth ID sets differ")
    records: list[dict[str, Any]] = []
    missing_instance = 0
    for t in truth_rows:
        tid = t["id"]
        inst = instances.get(tid)
        if inst is None:
            missing_instance += 1
            continue
        teaser = teaser_from_post_text(inst.get("postText"))
        records.append(
            {
                "post_id": tid,
                "post_text": teaser,
                "post_timestamp": inst["postTimestamp"],
                "target_title": inst.get("targetTitle"),
                "truth_class": t["truthClass"],
                "label": truth_to_label(t["truthClass"]),
                "truth_judgments": t.get("truthJudgments"),
                "truth_mean": t.get("truthMean"),
                "target_paragraphs": inst.get("targetParagraphs", []),
            }
        )
    if missing_instance:
        raise ValueError(f"{missing_instance} truth ids missing from instances")
    df = pd.DataFrame(records)
    df["post_timestamp"] = pd.to_datetime(df["post_timestamp"], utc=True)
    return df
