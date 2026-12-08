"""Blind double-annotation sheets and annotator assignment.

Sheets contain no evaluator predictions (only the policy applicability looked up from the policy
register, which is not an evaluator output).

Assignment (dev/test, from 2026-11-29): the pilot used two fixed pairs, one per track, so pair and
track were confounded (OPEN_QUESTIONS.md item 5). Now all C(4,2) = 6 pairs of the four annotators are
used. Papers are ordered by year, then track, then a seeded shuffle; each paper goes to the pair that
minimises, in this order: (1) the summed current workload of the two annotators, (2) how many papers of
this track the pair already has, (3) how many papers of this year the pair already has, (4) the pair's
total, (5) a seeded random tie-break. Result: every paper has two annotators, workloads differ by at
most one paper, and every pair labels both tracks and a spread of years, so annotator-pair effects
can be separated from track and year effects.

Paper order (from 2026-11-29): the sheets list the papers in a seeded random order (`order_seed`,
recorded in assignment_summary.json as `paper_order_seed`), not by year, so annotator fatigue or
learning drift is not confounded with publication year. One permutation of the whole sample is drawn
(papers sorted by anthology id, then `random.Random(order_seed).shuffle`); the combined sheet follows it
and each annotator's sheet is that permutation restricted to their papers. Within a paper the rows are
annotator_1 then annotator_2, items I1..I6. `paper_index` stays the paper's position in the sample file,
so the assignment and every row's content are unchanged; only the row order differs.

Time logging (from 2026-11-29, dev_70 and test_140): the last column, `minutes_spent`, is left empty for
the annotator to record the minutes spent per batch (written on the batch's first row of that annotator, or
per paper). The pilot_14 sheet predates this column and is not regenerated.
"""

import itertools
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from emnlp_audit.evaluators.compliance import policy_applies
from emnlp_audit.files import write_csv, write_json

TEAM = ["M. Iwaniuk", "B. Borycki", "M. Chodań", "M. Guzik"]
PILOT_PAIRS = [("M. Iwaniuk", "B. Borycki"), ("M. Chodań", "M. Guzik")]  # pilot_14 (pair = track)
TEAM_PAIRS = PILOT_PAIRS  # backwards-compatible name

STATUS_COL = (
    "evidence_status_human "
    "(not_applicable / not_reported / explicitly_reported_inadequate / adequately_reported / uncertain)"
)


def annotator_slug(name: str) -> str:
    slug = name.lower().translate(str.maketrans({"ń": "n", "ł": "l", "ś": "s", "ć": "c", "ź": "z", "ż": "z", "ó": "o", "ą": "a", "ę": "e"}))
    return re.sub(r"[^a-z0-9]+", "_", slug).strip("_")


def assign_pairs(papers: list[dict], team: list[str] = TEAM, seed: int = 2026) -> list[dict]:
    """Return one assignment row per paper (see module docstring for the rule)."""
    rng = random.Random(seed)
    pairs = list(itertools.combinations(team, 2))
    blocks = defaultdict(list)
    for p in papers:
        blocks[(int(p["year"]), p["track"])].append(p)
    ordered = []
    for key in sorted(blocks, key=lambda k: (k[0], 0 if k[1] == "Main" else 1)):
        block = sorted(blocks[key], key=lambda p: p["anthology_id"])
        rng.shuffle(block)
        ordered.extend(block)

    load, pair_track, pair_year, pair_total = Counter(), Counter(), Counter(), Counter()
    rows = []
    for p in ordered:
        year, track = int(p["year"]), p["track"]
        best = min(pairs, key=lambda pr: (load[pr[0]] + load[pr[1]], pair_track[(pr, track)],
                                          pair_year[(pr, year)], pair_total[pr], rng.random()))
        for a in best:
            load[a] += 1
        pair_track[(best, track)] += 1
        pair_year[(best, year)] += 1
        pair_total[best] += 1
        rows.append({"anthology_id": p["anthology_id"], "year": year, "track": track,
                     "pair_id": f"P{pairs.index(best) + 1}", "annotator_1": best[0], "annotator_2": best[1]})
    order = {p["anthology_id"]: i for i, p in enumerate(papers)}
    rows.sort(key=lambda r: order[r["anthology_id"]])
    for i, r in enumerate(rows, 1):
        r["paper_index"] = i
    return rows


def assignment_summary(rows: list[dict], team: list[str] = TEAM) -> dict:
    pairs = sorted({(r["pair_id"], r["annotator_1"], r["annotator_2"]) for r in rows})
    per_person = Counter()
    for r in rows:
        per_person[r["annotator_1"]] += 1
        per_person[r["annotator_2"]] += 1
    return {
        "n_papers": len(rows),
        "n_annotations": 2 * len(rows),
        "papers_per_annotator": {a: per_person[a] for a in team},
        "pairs": {pid: f"{a} + {b}" for pid, a, b in pairs},
        "papers_per_pair": dict(sorted(Counter(r["pair_id"] for r in rows).items())),
        "pair_x_track": {pid: dict(Counter(r["track"] for r in rows if r["pair_id"] == pid)) for pid, _, _ in pairs},
        "pair_x_year": {pid: dict(sorted(Counter(str(r["year"]) for r in rows if r["pair_id"] == pid).items()))
                        for pid, _, _ in pairs},
        "annotator_x_track": {a: dict(Counter(r["track"] for r in rows if a in (r["annotator_1"], r["annotator_2"])))
                              for a in team},
    }


def paper_order(papers: list[dict], order_seed: int | None) -> list[int]:
    """Indices into `papers` in sheet order: seeded shuffle of the id-sorted papers (None = sample order)."""
    idx = list(range(len(papers)))
    if order_seed is None:
        return idx
    idx.sort(key=lambda i: papers[i]["anthology_id"])
    random.Random(order_seed).shuffle(idx)
    return idx


def build_annotation_rows(papers: list[dict], rubric: dict, split: str, deadline: str,
                          assignment: list[dict] | None = None, order_seed: int | None = None) -> list[dict]:
    """
    Every paper is labelled independently by the two annotators of its assigned pair
    (default: `assign_pairs`). The sheet contains no evaluator predictions (blind to automatic labels).
    `order_seed`: papers appear in a seeded random order (see module docstring); None = sample order.
    """
    assignment = assignment or assign_pairs(papers)
    by_id = {a["anthology_id"]: a for a in assignment}
    rows = []
    for idx in paper_order(papers, order_seed):
        paper = papers[idx]
        a = by_id[paper["anthology_id"]]
        for annotator in (a["annotator_1"], a["annotator_2"]):
            for item in rubric["items"]:
                rows.append({
                    "batch": split,
                    "deadline": deadline,
                    "annotator_name": annotator,
                    "pair_id": a["pair_id"],
                    "paper_index": idx + 1,
                    "anthology_id": paper["anthology_id"],
                    "year": paper["year"],
                    "track": paper["track"],
                    "title": paper["title"],
                    "pdf_url": paper["pdf_url"],
                    "item_id": item["item_id"],
                    "item_name": item["name"],
                    "policy_applies_auto": policy_applies(item, paper["year"]),
                    "practice_applies_human (true/false/uncertain)": "",
                    STATUS_COL: "",
                    "derived_compliance_human (Compliant / Non-compliant / Not applicable / Uncertain)": "",
                    "evidence_quote_human": "",
                    "page_or_section_human": "",
                    "notes": "",
                    "minutes_spent": "",
                })
    return rows


def export_annotation_sheet(path: Path, papers: list[dict], rubric: dict, split: str, deadline: str,
                            seed: int = 2026, order_seed: int | None = None) -> int:
    """Write the combined sheet, per-annotator sheets in `by_annotator/`, assignment.csv and
    assignment_summary.json."""
    assignment = assign_pairs(papers, seed=seed)
    rows = build_annotation_rows(papers, rubric, split, deadline, assignment, order_seed=order_seed)
    write_csv(path, rows)
    write_csv(path.parent / "assignment.csv", assignment,
              ["paper_index", "anthology_id", "year", "track", "pair_id", "annotator_1", "annotator_2"])
    write_json(path.parent / "assignment_summary.json",
               {"split": split, "deadline": deadline, "assignment_seed": seed,
                "rule": "see src/emnlp_audit/annotation/sheets.py (all 6 pairs; balanced workload; "
                        "pairs crossed with tracks and years)",
                "paper_order_seed": order_seed,
                "paper_order": ("sample order (by year)" if order_seed is None else
                                "seeded shuffle of the id-sorted papers (annotation/sheets.py: paper_order)"),
                "blind_to_evaluator_predictions": True, **assignment_summary(assignment)})

    by_ann_dir = path.parent / "by_annotator"
    by_ann_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        grouped[r["annotator_name"]].append(r)
    for annotator, ann_rows in grouped.items():
        write_csv(by_ann_dir / f"annotation_sheet_{annotator_slug(annotator)}.csv", ann_rows)
    return len(rows)
