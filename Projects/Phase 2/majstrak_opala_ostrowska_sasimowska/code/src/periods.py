"""Four press regimes (config/periods.yaml) and random-date sampling within them."""
import datetime as dt
import random
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(name: str) -> dict:
    with open(ROOT / "config" / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_periods() -> dict[str, tuple[dt.date, dt.date]]:
    periods = {}
    for name, p in load_config("periods.yaml")["periods"].items():
        periods[name] = (p["start"], p["end"] or dt.date.today())
    return periods


# Inclusive date ranges, in chronological order.
PERIODS = _load_periods()


def period_of(date: dt.date) -> str:
    for name, (start, end) in PERIODS.items():
        if start <= date <= end:
            return name
    raise ValueError(f"{date} is outside all periods")


def random_dates(period: str, n: int, seed: int = 0) -> list[dt.date]:
    """Draw n distinct uniformly random dates from a period (reproducible by seed)."""
    start, end = PERIODS[period]
    span = (end - start).days + 1
    rng = random.Random(f"{period}-{seed}")
    offsets = rng.sample(range(span), k=min(n, span))
    return sorted(start + dt.timedelta(days=o) for o in offsets)
