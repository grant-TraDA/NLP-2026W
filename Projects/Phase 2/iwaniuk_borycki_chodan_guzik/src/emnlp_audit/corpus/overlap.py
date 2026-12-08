"""Duplicate and split-leakage checks.

Two keys are compared:
- ``anthology_id`` (exact);
- the normalised title: Unicode NFKD, accents removed, lower-cased, every run of non-alphanumeric
  characters replaced by one space, stripped. Two papers with the same normalised title are
  reported as a duplicate group (e.g. the same title in Main and Findings, or in two years).

Checks: (1) duplicates inside the manifest, (2) duplicates inside each frozen sample, (3) pairwise
overlap between samples on both keys (any overlap = leakage between splits).
"""

import itertools
import re
import unicodedata
from collections import defaultdict


def normalize_title(title: str) -> str:
    t = unicodedata.normalize("NFKD", title or "")
    t = "".join(ch for ch in t if not unicodedata.combining(ch)).lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def duplicate_groups(papers: list[dict], key) -> list[list[dict]]:
    groups = defaultdict(list)
    for p in papers:
        k = key(p)
        if k:
            groups[k].append(p)
    return [g for g in groups.values() if len(g) > 1]


def _describe_title_group(group: list[dict]) -> dict:
    years = sorted({int(p["year"]) for p in group})
    tracks = sorted({p["track"] for p in group})
    if len(years) > 1:
        kind = "cross_year"
    elif len(tracks) > 1:
        kind = "same_year_main_and_findings"
    else:
        kind = "same_year_same_track"
    return {
        "normalized_title": normalize_title(group[0]["title"]),
        "kind": kind,
        "n": len(group),
        "papers": [{"anthology_id": p["anthology_id"], "year": int(p["year"]), "track": p["track"],
                    "title": p["title"]} for p in group],
    }


def manifest_duplicates(manifest: list[dict]) -> dict:
    id_groups = duplicate_groups(manifest, lambda p: p["anthology_id"])
    title_groups = [_describe_title_group(g) for g in duplicate_groups(manifest, lambda p: normalize_title(p["title"]))]
    kinds = defaultdict(int)
    for g in title_groups:
        kinds[g["kind"]] += 1
    return {
        "n_papers": len(manifest),
        "n_duplicate_anthology_ids": len(id_groups),
        "n_duplicate_title_groups": len(title_groups),
        "n_papers_in_duplicate_title_groups": sum(g["n"] for g in title_groups),
        "duplicate_title_groups_by_kind": dict(kinds),
        "duplicate_title_groups": sorted(title_groups, key=lambda g: g["normalized_title"]),
    }


def split_overlap(splits: dict[str, list[dict]], manifest: list[dict] | None = None,
                  nested: dict[str, list[str]] | None = None) -> dict:
    """Pairwise overlap between frozen splits (anthology_id and normalised title) + within-split duplicates.

    `nested` = {superset: [subsets]} declares by-design supersets (auto_1400 contains eda_350). Such a pair
    is not leakage if the subset is entirely contained in the superset; it is reported under `nested`,
    and a superset that does NOT contain its declared subset counts as an error."""
    nested = nested or {}
    pairs, nested_report = {}, {}
    for sup, subs in sorted(nested.items()):
        for sub in subs:
            if sup in splits and sub in splits:
                ids_sup = {p["anthology_id"] for p in splits[sup]}
                ids_sub = {p["anthology_id"] for p in splits[sub]}
                nested_report[f"{sup}__contains__{sub}"] = {"n_subset": len(ids_sub), "n_contained": len(ids_sub & ids_sup),
                                                            "fully_contained": ids_sub <= ids_sup}
    declared = {frozenset((sup, sub)) for sup, subs in nested.items() for sub in subs}
    for a, b in itertools.combinations(sorted(splits), 2):
        if frozenset((a, b)) in declared:
            continue
        ids_a = {p["anthology_id"] for p in splits[a]}
        ids_b = {p["anthology_id"] for p in splits[b]}
        tit_a = {normalize_title(p["title"]) for p in splits[a]}
        tit_b = {normalize_title(p["title"]) for p in splits[b]}
        pairs[f"{a}__{b}"] = {
            "shared_anthology_ids": sorted(ids_a & ids_b),
            "shared_normalized_titles": sorted(tit_a & tit_b),
        }
    within = {}
    for name, papers in sorted(splits.items()):
        within[name] = {
            "n_papers": len(papers),
            "duplicate_anthology_ids": [g[0]["anthology_id"] for g in duplicate_groups(papers, lambda p: p["anthology_id"])],
            "duplicate_normalized_titles": [normalize_title(g[0]["title"]) for g in
                                            duplicate_groups(papers, lambda p: normalize_title(p["title"]))],
        }
    out = {
        "pairwise": pairs,
        "nested": nested_report,
        "within_split": within,
        "any_leakage": any(v["shared_anthology_ids"] or v["shared_normalized_titles"] for v in pairs.values())
        or any(v["duplicate_anthology_ids"] or v["duplicate_normalized_titles"] for v in within.values())
        or any(not v["fully_contained"] for v in nested_report.values()),
    }
    if manifest is not None:
        # Sample papers whose title also appears under another anthology id elsewhere in the manifest.
        by_title = defaultdict(list)
        for p in manifest:
            by_title[normalize_title(p["title"])].append(p["anthology_id"])
        flagged = {}
        for name, papers in sorted(splits.items()):
            hits = [{"anthology_id": p["anthology_id"],
                     "other_ids_with_same_title": [i for i in by_title[normalize_title(p["title"])] if i != p["anthology_id"]]}
                    for p in papers if len(by_title[normalize_title(p["title"])]) > 1]
            flagged[name] = hits
        out["sample_papers_with_title_twins_in_manifest"] = flagged
    return out
