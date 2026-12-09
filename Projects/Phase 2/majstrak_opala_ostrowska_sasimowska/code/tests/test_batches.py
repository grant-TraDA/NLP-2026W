from collections import Counter

import pandas as pd
import pytest

from src.annotation.batches import BatchPlan, make_batches
from src.periods import PERIODS


def _headlines(n_per_period=150):
    rows = [{"id": f"{p}{i}", "period": p, "newspaper": "X", "date": "1930-01-01",
             "text": f"{p} nagłówek {i}"}
            for p in PERIODS for i in range(n_per_period)]
    return pd.DataFrame(rows)


PLAN = BatchPlan(n_students=21, per_hour=60, k=3)


def test_plan_sizes():
    assert PLAN.n_groups == 7 and PLAN.n_required == 420
    assert BatchPlan(n_students=20, per_hour=60, k=3).n_groups == 7


def test_batches_k_labels_balanced_periods():
    batches, key = make_batches(_headlines(), PLAN, seed=0)
    assert len(batches) == 21
    assert {len(b) for b in batches.values()} == {PLAN.per_hour}

    counts = Counter(i for b in batches.values() for i in b["item_id"])
    assert set(counts.values()) == {3}
    assert key["annotators"].str.split().str.len().eq(3).all()
    for b in batches.values():
        assert b["item_id"].is_unique
        assert list(b.columns) == ["item_id", "headline"]  # no period, paper or date

    per_period = key["period"].value_counts()
    assert per_period.max() - per_period.min() <= 1


def test_groups_of_k_share_headlines():
    batches, _ = make_batches(_headlines(), PLAN, seed=0)
    assert set(batches[1]["item_id"]) == set(batches[2]["item_id"]) == set(batches[3]["item_id"])
    assert set(batches[1]["item_id"]) != set(batches[4]["item_id"])


def test_more_students_keeps_earlier_batches():
    small, _ = make_batches(_headlines(), PLAN, seed=0)
    big_plan = BatchPlan(n_students=30, per_hour=60, k=3)
    big, _ = make_batches(_headlines(), big_plan, seed=0)
    for b in small:
        pd.testing.assert_frame_equal(small[b], big[b])


def test_batches_fail_when_too_few_headlines():
    with pytest.raises(ValueError, match="need 420"):
        make_batches(_headlines(10), PLAN)
