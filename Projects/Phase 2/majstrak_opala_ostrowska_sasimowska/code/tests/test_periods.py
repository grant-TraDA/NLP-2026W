import datetime as dt

from src.periods import PERIODS, period_of, random_dates


def test_random_dates_inside_period_and_reproducible():
    for p, (start, end) in PERIODS.items():
        dates = random_dates(p, 20, seed=1)
        assert all(start <= d <= end for d in dates)
        assert len(set(dates)) == 20
        assert dates == random_dates(p, 20, seed=1)


def test_period_boundaries():
    assert period_of(dt.date(1939, 8, 31)) == "interwar"
    assert period_of(dt.date(1939, 9, 1)) == "occupation"
    assert period_of(dt.date(1989, 6, 4)) == "post1989"
