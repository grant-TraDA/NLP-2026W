"""Stratified paper-level bootstrap for evaluator-vs-reference metrics.

Resampling unit: the **paper** (all of its items move together, so within-paper correlation is kept).
Strata: year x track. A stratum with fewer than `min_stratum_size` (2) papers cannot vary under
resampling, so it is merged into its year; a year that is still too small is merged into one global
stratum. (pilot_14 has exactly one paper per year x track, so its effective strata are the 7 years
with 2 papers each.) Within each stratum, n_s papers are drawn with replacement; B replicates; the
95% CI is the 2.5th-97.5th percentile of the replicate statistics. Fixed seed -> identical output.
"""

import random
from collections import defaultdict

from emnlp_audit.analysis.stats import percentile


def effective_strata(paper_meta: dict[str, dict], min_stratum_size: int = 2) -> dict[str, list[str]]:
    by_yt = defaultdict(list)
    for aid, m in sorted(paper_meta.items()):
        by_yt[(str(m["year"]), m["track"])].append(aid)
    strata = defaultdict(list)
    for (year, track), aids in by_yt.items():
        key = f"{year}_{track}" if len(aids) >= min_stratum_size else f"{year}"
        strata[key].extend(aids)
    merged = defaultdict(list)
    for key, aids in strata.items():
        merged[key if len(aids) >= min_stratum_size else "all"].extend(aids)
    return {k: sorted(v) for k, v in sorted(merged.items())}


def bootstrap(paper_ids_by_stratum: dict[str, list[str]], statistic, n_boot: int = 2000, seed: int = 42) -> dict:
    """`statistic(list_of_paper_ids_with_repeats) -> dict[name, float | None]`; returns CIs per name."""
    rng = random.Random(seed)
    strata = [(k, v) for k, v in sorted(paper_ids_by_stratum.items()) if v]
    samples = defaultdict(list)
    for _ in range(n_boot):
        drawn = []
        for _, aids in strata:
            drawn.extend(rng.choice(aids) for _ in range(len(aids)))
        for name, value in statistic(drawn).items():
            if value is not None:
                samples[name].append(value)
    return {
        name: {"ci95_low": round(percentile(vals, 2.5), 4), "ci95_high": round(percentile(vals, 97.5), 4),
               "boot_mean": round(sum(vals) / len(vals), 4), "n_valid_replicates": len(vals)}
        for name, vals in sorted(samples.items())
    }
