from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SplitManifest:
    name: str
    split_type: str
    train_ids: list[str]
    val_ids: list[str]
    test_ids: list[str]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.split_type,
            "train_ids": self.train_ids,
            "val_ids": self.val_ids,
            "test_ids": self.test_ids,
            "metadata": self.metadata,
        }


def partition_stats(ids: list[str], df: pd.DataFrame) -> dict[str, Any]:
    sub = df.set_index("post_id").loc[ids]
    n = len(sub)
    pos = int(sub["label"].sum())
    return {
        "n": n,
        "positive": pos,
        "positive_rate": pos / n if n else 0.0,
    }


def write_manifest(manifest: SplitManifest, splits_dir: Path) -> Path:
    splits_dir.mkdir(parents=True, exist_ok=True)
    path = splits_dir / f"{manifest.name}.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(manifest.to_dict(), f, indent=2)
        f.write("\n")
    return path


def temporal_manifest(
    name: str,
    df: pd.DataFrame,
    train_months: list[str],
    val_months: list[str],
    test_months: list[str],
) -> SplitManifest:
    train_ids = df.loc[df["year_month"].isin(train_months), "post_id"].tolist()
    val_ids = df.loc[df["year_month"].isin(val_months), "post_id"].tolist()
    test_ids = df.loc[df["year_month"].isin(test_months), "post_id"].tolist()
    overlap = (
        set(train_ids) & set(val_ids),
        set(train_ids) & set(test_ids),
        set(val_ids) & set(test_ids),
    )
    if any(overlap):
        raise ValueError(f"Temporal split {name} has overlapping ids")
    meta = {
        "train_months": train_months,
        "val_months": val_months,
        "test_months": test_months,
        "train": partition_stats(train_ids, df),
        "val": partition_stats(val_ids, df),
        "test": partition_stats(test_ids, df),
    }
    return SplitManifest(name, "temporal", train_ids, val_ids, test_ids, meta)


def load_manifest(path: Path) -> SplitManifest:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    return SplitManifest(
        name=data["name"],
        split_type=data["type"],
        train_ids=list(data["train_ids"]),
        val_ids=list(data["val_ids"]),
        test_ids=list(data["test_ids"]),
        metadata=dict(data["metadata"]),
    )


def group_majority_split(
    groups: pd.DataFrame, shares: dict[str, float], seed: int
) -> dict[str, str]:
    """Assign whole groups to train/val/test, stratified by majority label (ties go to class 0)."""
    rng = np.random.default_rng(seed)
    assignment: dict[str, str] = {}
    for label in (0, 1):
        sub = groups[groups["group_label"] == label].sort_values("group_id")
        order = rng.permutation(len(sub))
        total = int(sub["n_rows"].sum())
        target = {"train": shares["train"] * total, "val": shares["val"] * total}
        filled = {"train": 0, "val": 0, "test": 0}
        for gid, n in zip(sub["group_id"].to_numpy()[order], sub["n_rows"].to_numpy()[order], strict=True):
            part = "train" if filled["train"] < target["train"] else "val" if filled["val"] < target["val"] else "test"
            assignment[gid] = part
            filled[part] += int(n)
    return assignment


def grouped_random_manifest_v5(
    name: str, df: pd.DataFrame, seed: int, shares: dict[str, float]
) -> SplitManifest:
    """Grouped random split on the audited group_id column, targeting the given row shares."""
    agg = df.groupby("group_id").agg(n_rows=("label", "size"), n_pos=("label", "sum")).reset_index()
    agg["group_label"] = (agg["n_pos"] * 2 > agg["n_rows"]).astype(int)
    assignment = group_majority_split(agg, shares, seed)
    part = df["group_id"].map(assignment)
    ids = {p: df.loc[part == p, "post_id"].tolist() for p in ("train", "val", "test")}
    group_counts = {p: int(agg["group_id"].map(assignment).eq(p).sum()) for p in ids}
    meta = {
        "seed": seed,
        "group_key": "group_id",
        "target_shares": shares,
        "n_groups": len(agg),
        "train_groups": group_counts["train"],
        "val_groups": group_counts["val"],
        "test_groups": group_counts["test"],
        "train": partition_stats(ids["train"], df),
        "val": partition_stats(ids["val"], df),
        "test": partition_stats(ids["test"], df),
    }
    return SplitManifest(name, "random_grouped", ids["train"], ids["val"], ids["test"], meta)


def add_group_ids(manifest: SplitManifest, df: pd.DataFrame) -> SplitManifest:
    """Attach the opaque group key of every manifest row to the metadata."""
    keys = df.set_index("post_id")["group_id"]
    all_ids = manifest.train_ids + manifest.val_ids + manifest.test_ids
    meta = {**manifest.metadata, "group_ids": {i: keys[i] for i in all_ids}}
    return SplitManifest(manifest.name, manifest.split_type, manifest.train_ids, manifest.val_ids, manifest.test_ids, meta)
