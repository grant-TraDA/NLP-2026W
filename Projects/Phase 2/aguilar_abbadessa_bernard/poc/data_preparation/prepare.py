"""Data preparation: download PDFs and extract text for the paper population.

    python -m poc.data_preparation.prepare [--n N | --csv PATH] [--findings]
                                           [--seed 42] [--extractor pypdf]
                                           [--workers 4] [--manifest PATH]

This is step 1 of the workflow. By default it prepares **all papers** defined
in ``poc/data_preparation/config.py`` (main conference; add ``--findings`` for
Findings volumes).
Use ``--n`` or ``--csv`` only for smaller custom runs.

Step 2 is ``python -m poc.data_preparation.split``, which reads the manifest
written here and draws the 150-paper manual-annotation sample.

Everything is cached, so re-running only processes missing files. The manifest
is written to ``data/prepared_manifest.csv``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ..anthology import Paper, population, stratified_sample
from .config import DEFAULT_SEED, PDF_DIR, ROOT, TEXT_DIR
from .download import fetch_all
from .extract import EXTRACTORS, extract_cached

DEFAULT_MANIFEST = ROOT / "data" / "prepared_manifest.csv"


def papers_from_csv(path: Path) -> list[Paper]:
    """Read the anthology ids (and metadata) of a paper list CSV."""
    df = pd.read_csv(path)
    required = {"anthology_id", "year", "track", "volume", "title"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return [
        Paper(str(r.anthology_id), int(r.year), str(r.track), str(r.volume), str(r.title))
        for r in df.itertuples(index=False)
    ]


def select_papers(args) -> list[Paper]:
    """Default: the whole configured population. --n / --csv are opt-in."""
    if args.csv:
        return papers_from_csv(Path(args.csv))
    pop = population(include_findings=args.findings)
    if args.n is not None:
        return stratified_sample(pop, args.n, args.seed)
    return pop


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--n", type=int,
                        help="prepare n papers per edition instead of the full population")
    source.add_argument("--csv", help="prepare the papers listed in a CSV")
    ap.add_argument("--findings", action="store_true",
                    help="include Findings papers (for the default population / --n)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--extractor", choices=list(EXTRACTORS), default="pypdf")
    ap.add_argument("--workers", type=int, default=4, help="parallel downloads")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    args = ap.parse_args(argv)

    if args.n is not None and args.n <= 0:
        ap.error("--n must be positive")
    if args.extractor == "docling":
        raise SystemExit("error: the docling extractor is not implemented yet; "
                         "use --extractor pypdf")
    if args.extractor == "pypdf":
        try:
            import pypdf  # noqa: F401
        except ImportError:
            raise SystemExit("error: pypdf is not installed. "
                             "Run: pip install -r requirements.txt")

    papers = select_papers(args)
    print(f"[1/3] papers to prepare: {len(papers)}")

    def download_progress(done, total):
        if total > 100:
            print(f"      downloaded {done}/{total}")

    pdfs = fetch_all(papers, workers=args.workers, progress=download_progress)
    missing = [p.anthology_id for p in papers if pdfs.get(p.anthology_id) is None]
    print(f"[2/3] PDFs cached: {len(papers) - len(missing)}/{len(papers)}"
          + (f"  missing={missing}" if missing else ""))

    extractor = EXTRACTORS[args.extractor]()
    rows = []
    n_extracted = 0
    for i, p in enumerate(papers, 1):
        pdf = pdfs.get(p.anthology_id)
        row = {**p.to_dict(), "pdf_path": "", "text_path": "",
               "n_pages": "", "n_chars": "", "status": ""}
        if pdf is None:
            row["status"] = "download_failed"
            rows.append(row)
            continue
        row["pdf_path"] = _rel(pdf)
        try:
            doc = extract_cached(extractor, p.anthology_id, pdf)
            text_path = TEXT_DIR / extractor.name / f"{p.anthology_id}.json"
            row.update(status="ok", n_pages=doc.n_pages, n_chars=len(doc.text),
                       text_path=_rel(text_path))
            n_extracted += 1
        except Exception as e:  # keep going; record the failure in the manifest
            row["status"] = f"extract_failed: {e}"
        rows.append(row)
        if len(papers) > 100 and i % 100 == 0:
            print(f"      extracted {i}/{len(papers)}")

    df = pd.DataFrame(rows)
    manifest = Path(args.manifest)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(manifest, index=False, encoding="utf-8")

    failed = df[df["status"] != "ok"]
    print(f"[3/3] text extracted: {n_extracted}/{len(papers)}  "
          f"extractor={extractor.name}")
    if len(failed):
        print(f"      {len(failed)} paper(s) not ready:")
        for _, r in failed.head(10).iterrows():
            print(f"      - {r['anthology_id']}: {r['status']}")
        if len(failed) > 10:
            print(f"      ... and {len(failed) - 10} more (see manifest)")
    print("manifest:", manifest)
    print("PDFs:", _rel(PDF_DIR), "| text:", _rel(TEXT_DIR / extractor.name))


if __name__ == "__main__":
    main()
