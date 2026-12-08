"""Reproducible stratified sampling of papers from the eligible manifest.

Designs
-------
- ``pilot``: 1 Main + 1 Findings paper per year (pilot_14, drawn 2026-11-15, seed 42; frozen).
- ``proportional`` (dev_70 = 10/year, test_140 = 20/year, eda_350 = 50/year): within every year,
  ``per_year`` papers are allocated to Main and Findings proportionally to the eligible stratum
  sizes N_main, N_findings with the largest-remainder (Hamilton) method, subject to both tracks
  getting at least one paper; inside each year-track stratum papers are drawn by simple random
  sampling without replacement (``random.Random(seed).sample``), excluding every paper that is
  already in another frozen sample.
- ``augment`` (auto_1400 = 200/year, drawn 2026-11-29, seed 46): a *superset* of a frozen base
  sample (eda_350). Per year, ``per_year`` papers are allocated to Main/Findings proportionally
  (largest remainder, as above); in every year-track stratum h the base sample already supplies
  b_h papers and the remaining x_h = n_h - b_h are a simple random sample from the stratum papers
  that are in no other frozen sample (pilot_14, dev_70, test_140) and not in the base. The union
  is therefore a simple random sample of n_h papers from the stratum minus the other samples
  (an SRS followed by an SRS from the remainder is an SRS of the combined size), so
  ``inclusion_probability`` = n_h / N_h marginally (see below) and n_h / (N_h - m_h) conditionally
  on the m_h papers of the other samples in the stratum; both are recorded per stratum.

Inclusion probabilities
-----------------------
Each frozen sample is disjoint from the earlier ones. Sequential disjoint simple random samples
from the same stratum are, marginally, each a simple random sample of the *full* stratum, so the
inclusion probability of a paper in sample k is n_k / N_stratum (not n_k / (N - already drawn)).
This is what is recorded in ``inclusion_probability``.

File format
-----------
New samples are written as ``{"metadata": {...}, "papers": [...]}`` with the seed, drawing date,
manifest SHA-256, allocation table and the splits they are disjoint from. ``pilot_14.json`` keeps
its original list format; ``files.load_sample`` reads both.
"""

import datetime as dt
import random

from emnlp_audit import paths
from emnlp_audit.files import read_json
from emnlp_audit.provenance import sha256_file

TRACKS = ("Main", "Findings")


def sample_papers(obj) -> list[dict]:
    """Return the paper list of a sample file in either format (plain list or dict with 'papers')."""
    if isinstance(obj, dict):
        return obj.get("papers", [])
    return obj


def load_existing_sample_ids(exclude_splits: list[str] | None = None) -> dict[str, set[str]]:
    """Return {split: anthology_ids} for every frozen sample in data/samples/*.json."""
    out = {}
    if paths.SAMPLES_DIR.exists():
        for p in sorted(paths.SAMPLES_DIR.glob("*.json")):
            if exclude_splits and p.stem in exclude_splits:
                continue
            ids = {row["anthology_id"] for row in sample_papers(read_json(p)) if "anthology_id" in row}
            if ids:
                out[p.stem] = ids
    return out


def _load_existing_sample_ids() -> set[str]:
    """All anthology_ids already drawn in any frozen sample (kept for backwards compatibility)."""
    return set().union(set(), *load_existing_sample_ids().values())


def largest_remainder_allocation(total: int, sizes: dict[str, int], min_each: int = 1) -> dict[str, int]:
    """Allocate `total` units to strata proportionally to `sizes` (Hamilton / largest remainder).

    Every non-empty stratum receives at least `min_each` (when `total` allows it). Ties in the
    remainders are broken by stratum size, then by name, so the result is deterministic.
    """
    nonempty = {k: v for k, v in sizes.items() if v > 0}
    if not nonempty or total <= 0:
        return {k: 0 for k in sizes}
    n_total = sum(nonempty.values())
    quotas = {k: total * v / n_total for k, v in nonempty.items()}
    alloc = {k: int(q) for k, q in quotas.items()}
    remaining = total - sum(alloc.values())
    order = sorted(nonempty, key=lambda k: (-(quotas[k] - alloc[k]), -nonempty[k], k))
    for k in order[:remaining]:
        alloc[k] += 1
    if total >= min_each * len(nonempty):
        for k in nonempty:
            while alloc[k] < min_each:
                donor = max((d for d in nonempty if alloc[d] > min_each), key=lambda d: (alloc[d], d))
                alloc[donor] -= 1
                alloc[k] += 1
    return {k: alloc.get(k, 0) for k in sizes}


def draw_pilot_sample(all_papers: list[dict], years: list[int], seed: int, split_name: str) -> list[dict]:
    """
    Pilot design: 1 Main + 1 Findings paper per year, drawn uniformly within each year-track stratum.
    Records the split name, seed and inclusion probability on every sampled paper.
    """
    rng = random.Random(seed)
    sample = []
    for year in years:
        year_main = [p for p in all_papers if p["year"] == year and p["track"] == "Main"]
        year_findings = [p for p in all_papers if p["year"] == year and p["track"] == "Findings"]

        selected = []
        if year_main:
            selected.append(rng.choice(year_main))
        if year_findings:
            selected.append(rng.choice(year_findings))
        elif len(year_main) >= 2:
            remaining = [p for p in year_main if p not in selected]
            selected.append(rng.choice(remaining))

        for p in selected:
            p_copy = dict(p)
            p_copy["sample_split"] = split_name
            p_copy["random_seed"] = seed
            track_total = len(year_main) if p["track"] == "Main" else len(year_findings)
            p_copy["inclusion_probability"] = round(1.0 / track_total, 6) if track_total > 0 else 0.0
            sample.append(p_copy)
    return sample


def draw_proportional_sample(
    all_papers: list[dict],
    years: list[int],
    per_year: int,
    seed: int,
    split_name: str,
    exclude_ids: set[str] | None = None,
    return_allocation: bool = False,
):
    """
    Stratified proportional design (see module docstring).

    - Strictly disjoint from `exclude_ids` (defaults to all existing samples in data/samples/).
    - Within each year, `per_year` papers are allocated across Main and Findings proportionally to
      the eligible year-track stratum sizes (largest remainder, >= 1 per track).
    - Records `inclusion_probability = n_stratum / N_stratum_eligible`.

    Returns the sample (list of papers), or (sample, allocation) if `return_allocation`.
    """
    excluded = _load_existing_sample_ids() if exclude_ids is None else set(exclude_ids)
    rng = random.Random(seed)
    sample, allocation = [], {}

    for year in sorted(years):
        strata = {t: sorted((p for p in all_papers if p["year"] == year and p["track"] == t),
                            key=lambda p: p["anthology_id"]) for t in TRACKS}
        sizes = {t: len(v) for t, v in strata.items()}
        if sum(sizes.values()) == 0:
            continue
        alloc = largest_remainder_allocation(per_year, sizes, min_each=1)
        allocation[str(year)] = {}
        for track in TRACKS:
            available = [p for p in strata[track] if p["anthology_id"] not in excluded]
            n = min(alloc[track], len(available))
            if n < alloc[track]:
                print(f"[WARN] {year} {track}: only {len(available)} papers available, wanted {alloc[track]}")
            chosen = rng.sample(available, n)
            prob = round(n / sizes[track], 6) if sizes[track] else 0.0
            allocation[str(year)][track] = {"n": n, "N_eligible": sizes[track], "inclusion_probability": prob}
            for p in chosen:
                p_copy = dict(p)
                p_copy["sample_split"] = split_name
                p_copy["random_seed"] = seed
                p_copy["inclusion_probability"] = prob
                sample.append(p_copy)
                excluded.add(p["anthology_id"])

    if return_allocation:
        return sample, allocation
    return sample


def build_sample_file(all_papers: list[dict], years: list[int], per_year: int, seed: int, split_name: str,
                      design: str = "proportional") -> dict:
    """Draw a proportional sample disjoint from all frozen samples and wrap it with its metadata."""
    existing = load_existing_sample_ids(exclude_splits=[split_name])
    exclude = set().union(*existing.values()) if existing else set()
    sample, allocation = draw_proportional_sample(
        all_papers, years, per_year, seed, split_name, exclude_ids=exclude, return_allocation=True
    )
    metadata = {
        "split": split_name,
        "design": design,
        "design_description": (
            f"{per_year} papers per year, allocated to Main/Findings proportionally to eligible stratum "
            "sizes (largest remainder, >=1 per track), simple random sampling without replacement "
            "within year-track strata, disjoint from the samples listed in disjoint_from."
        ),
        "per_year": per_year,
        "n_papers": len(sample),
        "random_seed": seed,
        "rng": "Python random.Random(seed).sample, strata in year order then Main, Findings; "
               "stratum members sorted by anthology_id before sampling",
        "drawn_on": dt.date.today().isoformat(),
        "manifest_path": paths.to_repo_relative(paths.MANIFEST_PATH),
        "manifest_sha256": sha256_file(paths.MANIFEST_PATH),
        "manifest_n_papers": len(all_papers),
        "disjoint_from": {k: len(v) for k, v in sorted(existing.items())},
        "allocation": allocation,
        "inclusion_probability_note": "n_stratum / N_stratum_eligible (marginal probability; see corpus/sampling.py)",
    }
    return {"metadata": metadata, "papers": sample}


def build_augmented_sample_file(all_papers: list[dict], years: list[int], per_year: int, seed: int,
                                split_name: str, base_split: str) -> dict:
    """Superset design (module docstring, ``augment``): base sample + SRS top-up to a proportional
    allocation of `per_year` papers per year. Papers keep their origin in ``component``."""
    base_obj = read_json(paths.sample_path(base_split))
    base = sample_papers(base_obj)
    base_ids = {p["anthology_id"] for p in base}
    others = load_existing_sample_ids(exclude_splits=[split_name, base_split])
    other_ids = set().union(*others.values()) if others else set()
    if base_ids & other_ids:
        raise ValueError(f"base sample {base_split} overlaps another frozen sample")
    rng = random.Random(seed)
    papers, allocation = [], {}
    for year in sorted(years):
        strata = {t: sorted((p for p in all_papers if p["year"] == year and p["track"] == t),
                            key=lambda p: p["anthology_id"]) for t in TRACKS}
        sizes = {t: len(v) for t, v in strata.items()}
        if sum(sizes.values()) == 0:
            continue
        alloc = largest_remainder_allocation(per_year, sizes, min_each=1)
        allocation[str(year)] = {}
        for track in TRACKS:
            stratum_ids = {p["anthology_id"] for p in strata[track]}
            in_base = [p for p in base if p["anthology_id"] in stratum_ids]
            m_other = len(stratum_ids & other_ids)
            extra_n = alloc[track] - len(in_base)
            if extra_n < 0:
                raise ValueError(f"{year} {track}: base has {len(in_base)} papers > allocation {alloc[track]}")
            available = [p for p in strata[track] if p["anthology_id"] not in other_ids | base_ids]
            chosen = rng.sample(available, extra_n)
            n, big_n = alloc[track], sizes[track]
            prob = round(n / big_n, 6)
            allocation[str(year)][track] = {
                "n": n, "n_from_base": len(in_base), "n_extra": extra_n, "N_eligible": big_n,
                "m_in_other_samples": m_other, "N_available_for_extra": len(available),
                "inclusion_probability": prob,
                "inclusion_probability_conditional_on_other_samples": round(n / (big_n - m_other), 6)}
            for p, comp, sd in [(q, base_split, base_obj.get("metadata", {}).get("random_seed") if isinstance(
                    base_obj, dict) else None) for q in in_base] + [(q, f"{split_name}_extra", seed) for q in chosen]:
                pc = {k: v for k, v in p.items() if k not in ("sample_split", "random_seed", "inclusion_probability")}
                pc.update({"sample_split": split_name, "component": comp, "random_seed": sd,
                           "inclusion_probability": prob})
                papers.append(pc)
    papers.sort(key=lambda p: (p["year"], 0 if p["track"] == "Main" else 1, p["anthology_id"]))
    n_extra = sum(v["n_extra"] for y in allocation.values() for v in y.values())
    metadata = {
        "split": split_name,
        "design": f"augment ({per_year}/year, proportional; superset of {base_split})",
        "design_description": (
            f"{per_year} papers per year allocated to Main/Findings proportionally to eligible stratum sizes "
            f"(largest remainder, >=1 per track). Contains every paper of {base_split}; in each year-track "
            f"stratum the remaining papers are a simple random sample without replacement from the stratum papers "
            f"that are in neither {base_split} nor any other frozen sample. The union is an SRS of n_h from the "
            f"stratum minus the other samples."),
        "per_year": per_year,
        "n_papers": len(papers),
        "n_from_base": len(papers) - n_extra,
        "n_extra": n_extra,
        "contains": [base_split],
        "random_seed": seed,
        "base_random_seed": base_obj.get("metadata", {}).get("random_seed") if isinstance(base_obj, dict) else None,
        "rng": "Python random.Random(seed).sample for the extra papers, strata in year order then Main, Findings; "
               "stratum members sorted by anthology_id before sampling",
        "drawn_on": dt.date.today().isoformat(),
        "manifest_path": paths.to_repo_relative(paths.MANIFEST_PATH),
        "manifest_sha256": sha256_file(paths.MANIFEST_PATH),
        "manifest_n_papers": len(all_papers),
        "disjoint_from": {k: len(v) for k, v in sorted(others.items())},
        "allocation": allocation,
        "inclusion_probability_note": (
            "inclusion_probability = n_h / N_h: marginal probability over the whole sequential design (pilot, dev, "
            "test, eda, extra are successive disjoint SRS draws with fixed stratum sizes, so every paper of stratum "
            "h is equally likely to end up in this sample). Conditional on the realised other samples it is "
            "n_h / (N_h - m_h) (recorded per stratum); the two differ by at most 2.8% (relative) in any stratum. Design weights "
            "for yearly estimates: N_h / n_h."),
        "status": "frozen; PDFs not downloaded, no evaluator run (budget decision 2026-11-29: this sample "
                  "replaces a full-corpus LLM run)",
    }
    return {"metadata": metadata, "papers": papers}


def draw_dev_sample(all_papers: list[dict], years: list[int], seed: int, split_name: str) -> list[dict]:
    """Development sample: 10 papers/year (70 total), proportional across tracks and disjoint from pilot."""
    return draw_proportional_sample(all_papers, years, per_year=10, seed=seed, split_name=split_name)


def draw_test_sample(all_papers: list[dict], years: list[int], seed: int, split_name: str) -> list[dict]:
    """Held-out test sample: 20 papers/year (140 total), proportional across tracks and disjoint from pilot+dev."""
    return draw_proportional_sample(all_papers, years, per_year=20, seed=seed, split_name=split_name)
