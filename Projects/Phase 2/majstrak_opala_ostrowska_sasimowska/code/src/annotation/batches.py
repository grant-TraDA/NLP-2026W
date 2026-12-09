"""Annotation batches: each group of k batches shares the same headlines."""
import math
import random
from dataclasses import dataclass

import pandas as pd


@dataclass
class BatchPlan:
    n_students: int
    per_hour: int   # headlines per batch
    k: int          # batches (annotators) per group of headlines

    @property
    def n_groups(self) -> int:
        return math.ceil(self.n_students / self.k)

    @property
    def n_required(self) -> int:
        return self.n_groups * self.per_hour

    @classmethod
    def from_config(cls, cfg: dict) -> "BatchPlan":
        return cls(cfg["n_students"], cfg["per_hour"], cfg["k"])


def _balanced_sample(df: pd.DataFrame, n: int, rng: random.Random) -> pd.DataFrame:
    """n rows spread as evenly as possible over periods, interleaved by period."""
    groups = {p: g.sample(frac=1, random_state=rng.randrange(2**32)).to_dict("records")
              for p, g in df.groupby("period", sort=True)}
    picked = []
    while len(picked) < n and any(groups.values()):
        for p in sorted(groups):
            if groups[p] and len(picked) < n:
                picked.append(groups[p].pop())
    return pd.DataFrame(picked, columns=df.columns)


def make_batches(headlines: pd.DataFrame, plan: BatchPlan, seed: int = 0):
    """Return (batches, key).

    batches: {batch_no: DataFrame[item_id, headline]} in random order; batches 1..k
    share group 0, k+1..2k group 1, ...
    key: one row per used item with item_id, group, the source columns and its batches.
    """
    if plan.k > plan.n_students:
        raise ValueError("k cannot exceed the number of annotators")
    if len(headlines) < plan.n_required:
        raise ValueError(f"need {plan.n_required} headlines, have {len(headlines)}")
    rng = random.Random(seed)

    # Fixed, period-interleaved order of the whole pool; batches take a prefix of it,
    # so adding batches does not change the earlier ones.
    pool = _balanced_sample(headlines, len(headlines), rng)
    ids = list(range(1, len(pool) + 1))
    rng.shuffle(ids)
    pool["item_id"] = [f"i{n:05d}" for n in ids]  # opaque: no period or year

    key = pool.iloc[:plan.n_required].copy()
    key["group"] = [i // plan.per_hour for i in range(plan.n_required)]
    batches = {}
    for b in range(1, plan.n_students + 1):
        rows = key[key["group"] == (b - 1) // plan.k]
        rows = rows.sample(frac=1, random_state=random.Random(f"{seed}-{b}").randrange(2**32))
        batches[b] = rows[["item_id", "text"]].rename(columns={"text": "headline"}).reset_index(drop=True)
    key["annotators"] = [" ".join(map(str, range(g * plan.k + 1, min((g + 1) * plan.k, plan.n_students) + 1)))
                         for g in key["group"]]
    return batches, key


SHEET_COLUMNS = {"item_id": "id", "headline": "naglowek"}


def annotation_sheet(batch: pd.DataFrame, labels: list[str], flags: list[str]) -> pd.DataFrame:
    """Batch as the annotator sees it: id, naglowek, then empty label and flag columns."""
    sheet = batch.rename(columns=SHEET_COLUMNS)
    for col in labels + flags:
        sheet[col] = ""
    return sheet
