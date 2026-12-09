"""Draw the manual-annotation sample from the prepared papers.

    python -m poc.data_preparation.split [--n 150] [--seed 42] [--manifest PATH]
                                         [--out PATH]

This is step 2 of the workflow: run ``python -m poc.data_preparation.prepare``
first, then this script. It reads ``data/prepared_manifest.csv``, keeps only
papers whose status is ``ok``, stratifies by (conference, year), and writes the
annotation CSV.

Every paper gets exactly two distinct annotators. The six possible pairs are
distributed as evenly as possible, so for n = 150 each pair gets 25 papers and
each member annotates 75.

Output columns: anthology_id, conference, year, track, volume, title, pdf_url,
annotator_1, annotator_2.
"""
from __future__ import annotations

import argparse
import random
from collections import Counter
from itertools import combinations
from pathlib import Path

import pandas as pd

from ..anthology import Paper
from .config import DEFAULT_SEED, ROOT

MEMBERS = ("member_1", "member_2", "member_3", "member_4")
PAIRS = list(combinations(MEMBERS, 2))  # 6 unordered pairs
DEFAULT_N = 150
DEFAULT_MANIFEST = ROOT / "data" / "prepared_manifest.csv"
DEFAULT_OUT = ROOT / "annotation" / "sample_validation.csv"


def conference_of(paper: Paper) -> str:
    """Venue from the Anthology id.

    2024.naacl-long.1     -> naacl
    2022.findings-naacl.1 -> naacl
    """
    parts = paper.anthology_id.split(".")
    if len(parts) >= 2 and parts[0].isdigit():
        venue = parts[1]
        if venue.startswith("findings-"):
            venue = venue[len("findings-"):]
        return venue.split("-")[0]
    # Older Anthology ids (e.g. N19-1001): fall back to the volume prefix.
    return paper.volume.split("-")[0].lower()


def allocate_evenly(sizes: dict, total: int) -> dict:
    """Spread `total` over the groups as evenly as possible, capped by size.

    Groups are visited round-robin in a deterministic order, always giving the
    next paper to the group with the fewest papers so far. For four NAACL
    editions and n = 150 this yields 38, 38, 37, 37.
    """
    alloc = {g: 0 for g in sizes}
    remaining = min(total, sum(sizes.values()))
    while remaining:
        candidates = [g for g in sorted(sizes) if alloc[g] < sizes[g]]
        if not candidates:
            break
        candidates.sort(key=lambda g: (alloc[g], g))
        for g in candidates:
            if not remaining:
                break
            alloc[g] += 1
            remaining -= 1
    return alloc


def papers_from_manifest(path: Path) -> list[Paper]:
    """Load successfully prepared papers from the prepare.py manifest."""
    if not path.exists():
        raise SystemExit(
            f"error: {path} not found.\n"
            "Run 'python -m poc.data_preparation.prepare' first."
        )
    df = pd.read_csv(path)
    required = {"anthology_id", "year", "track", "volume", "title", "status"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    ready = df[df["status"] == "ok"].drop_duplicates("anthology_id")
    if ready.empty:
        raise SystemExit(f"error: no paper in {path} has status 'ok'.")
    return [
        Paper(str(r.anthology_id), int(r.year), str(r.track), str(r.volume), str(r.title))
        for r in ready.itertuples(index=False)
    ]


def draw_sample(papers: list[Paper], n: int, seed: int) -> tuple[list[Paper], dict]:
    """Stratified sample by (conference, year), deterministic for a given seed."""
    strata: dict[tuple[str, int], list[Paper]] = {}
    for p in sorted(papers, key=lambda p: p.anthology_id):
        strata.setdefault((conference_of(p), p.year), []).append(p)

    alloc = allocate_evenly({k: len(v) for k, v in strata.items()}, n)
    sample: list[Paper] = []
    for key in sorted(strata):
        rng = random.Random(f"{seed}-{key[0]}-{key[1]}")
        sample.extend(rng.sample(strata[key], alloc[key]))
    return sample, alloc


def assign_annotators(papers: list[Paper], seed: int) -> dict[str, tuple[str, str]]:
    """Assign a balanced pair of distinct annotators to every paper."""
    rng = random.Random(f"{seed}-annotators")
    base, rem = divmod(len(papers), len(PAIRS))
    pool: list[tuple[str, str]] = []
    for i, pair in enumerate(PAIRS):
        pool.extend([pair] * (base + (1 if i < rem else 0)))
    rng.shuffle(pool)
    return {p.anthology_id: pair for p, pair in zip(papers, pool)}


def _paper_order(paper: Paper) -> tuple:
    """Human-friendly order: conference, year, numeric paper number."""
    tail = paper.anthology_id.rsplit(".", 1)[-1]
    return (conference_of(paper), paper.year,
            int(tail) if tail.isdigit() else 0, paper.anthology_id)


def build_rows(papers: list[Paper], assignments: dict) -> list[dict]:
    rows = []
    for p in papers:
        a1, a2 = assignments[p.anthology_id]
        rows.append({
            "anthology_id": p.anthology_id,
            "conference": conference_of(p),
            "year": p.year,
            "track": p.track,
            "volume": p.volume,
            "title": p.title,
            "pdf_url": p.pdf_url,
            "annotator_1": a1,
            "annotator_2": a2,
        })
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=DEFAULT_N,
                    help="papers in the annotation sample")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)

    if args.n <= 0:
        ap.error("--n must be positive")

    papers = papers_from_manifest(Path(args.manifest))
    sample, alloc = draw_sample(papers, args.n, args.seed)
    if len(sample) < args.n:
        print(f"warning: only {len(sample)} prepared papers, requested {args.n}")

    assignments = assign_annotators(sample, args.seed)
    df = pd.DataFrame(build_rows(sorted(sample, key=_paper_order), assignments))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")

    loads = Counter()
    for a1, a2 in zip(df["annotator_1"], df["annotator_2"]):
        loads[a1] += 1
        loads[a2] += 1
    pairs = Counter(zip(df["annotator_1"], df["annotator_2"]))

    print(f"prepared papers={len(papers)}  sample={len(df)}  seed={args.seed}")
    print("per stratum: " + ", ".join(
        f"{c}-{y}: {alloc[(c, y)]}" for c, y in sorted(alloc)))
    print("annotator load: " + ", ".join(
        f"{m}: {loads[m]}" for m in MEMBERS))
    print("pair counts: " + ", ".join(
        f"{a}+{b}: {pairs[(a, b)]}" for a, b in PAIRS))
    print("written to", out)


if __name__ == "__main__":
    main()
