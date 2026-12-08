"""Step 2: draw a reproducible, frozen sample from the manifest (and optionally download its PDFs).

Designs: `pilot` (1 Main + 1 Findings per year; pilot_14, frozen) and `proportional`
(`--per-year` papers per year allocated proportionally to Main/Findings, disjoint from every
sample already in data/samples/). Shorthands: `dev` = 10/year, `test` = 20/year, `eda` = 50/year.

Frozen splits (do not redraw): pilot_14 (pilot, seed 42), dev_70 (dev, seed 43),
test_140 (test, seed 44), eda_350 (eda, seed 45) - drawn in this order; auto_1400 (augment: eda_350 plus
1,050 new papers, 200/year, seed 46; 2026-11-29). auto_1400 is drawn but not downloaded or evaluated:
  uv run python scripts/02_draw_sample.py --split auto_1400 --design augment --base-split eda_350 --per-year 200 --seed 46

Outputs: data/samples/<split>.{json,csv}; with --download also PDFs in data/raw/pdfs/ (gitignored)
and the checksum log data/samples/pdf_checksums/<split>.csv.
"""

import _bootstrap  # noqa: F401  (puts src/ on sys.path)

import argparse

from emnlp_audit import paths
from emnlp_audit.corpus.anthology import download_split, manifest_row_from_csv
from emnlp_audit.corpus.sampling import build_augmented_sample_file, build_sample_file, draw_pilot_sample
from emnlp_audit.files import load_sample, read_csv, write_csv, write_json
from emnlp_audit.runtime import measure_stage

PER_YEAR = {"dev": 10, "test": 20, "eda": 50}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="pilot_14", help="name of the sample, e.g. pilot_14, dev_70, test_140, eda_350")
    parser.add_argument("--design", choices=["pilot", "proportional", "augment", *PER_YEAR], default="pilot")
    parser.add_argument("--base-split", help="--design augment: frozen sample the new one must contain (e.g. eda_350)")
    parser.add_argument("--per-year", type=int, help="papers per year for --design proportional")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download", action="store_true", help="download the PDFs after drawing")
    parser.add_argument("--download-only", action="store_true",
                        help="do not draw; download PDFs of an existing (frozen) sample, e.g. after cloning")
    args = parser.parse_args()

    out_json = paths.sample_path(args.split)
    if args.download_only:
        papers = load_sample(args.split)
        with measure_stage("download", args.split, n_items=len(papers)) as rec:
            rows = download_split(papers, args.split)
            rec["n_downloaded"] = sum(r["status"] == "downloaded" for r in rows)
            rec["n_existing"] = sum(r["status"] == "existing" for r in rows)
            rec["n_failed"] = sum(r["status"].startswith("failed") for r in rows)
            rec["bytes_total"] = sum(int(r["bytes"] or 0) for r in rows)
            rec["work_items"] = rec["n_downloaded"]
        print(f"PDFs for '{args.split}': {rec['n_downloaded']} downloaded, {rec['n_existing']} already present, "
              f"{rec['n_failed']} failed -> {paths.PDF_DIR}; checksums in {paths.PDF_CHECKSUMS_DIR / (args.split + '.csv')}")
        return
    if out_json.exists():
        raise SystemExit(f"{out_json} already exists; samples are frozen once drawn. Choose another --split.")

    all_papers = [manifest_row_from_csv(r) for r in read_csv(paths.MANIFEST_PATH)]
    years = sorted({p["year"] for p in all_papers})
    if args.design == "pilot":
        papers = draw_pilot_sample(all_papers, years, args.seed, args.split)
        obj = papers
    elif args.design == "augment":
        if not (args.per_year and args.base_split):
            raise SystemExit("--design augment needs --per-year and --base-split")
        obj = build_augmented_sample_file(all_papers, years, args.per_year, args.seed, args.split, args.base_split)
        papers = obj["papers"]
    else:
        per_year = args.per_year or PER_YEAR.get(args.design)
        if not per_year:
            raise SystemExit("--design proportional needs --per-year")
        obj = build_sample_file(all_papers, years, per_year, args.seed, args.split,
                                design=f"{args.design} ({per_year}/year, proportional)")
        papers = obj["papers"]
    for p in papers:
        p["local_pdf_path"] = paths.to_repo_relative(paths.pdf_path_for(p["anthology_id"]))

    write_json(out_json, obj)
    write_csv(out_json.with_suffix(".csv"), papers)
    print(f"Saved {len(papers)} papers to {out_json}")
    if args.download:
        download_split(papers, args.split)


if __name__ == "__main__":
    main()
