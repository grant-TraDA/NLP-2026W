"""Step 6: generate the blind double-annotation sheets for a sample (no evaluator predictions).

Outputs in data/annotations/<split>/: annotation_sheet.csv (all rows), by_annotator/*.csv,
assignment.csv (paper -> pair) and assignment_summary.json (workload, pair x track, pair x year).
Planned: dev_70 deadline 2026-12-16; test_140 deadline 2027-01-05 (end of the annotation block in the
proposal work plan; to be confirmed by the team).
"""

import _bootstrap  # noqa: F401  (puts src/ on sys.path)

import argparse

from emnlp_audit import paths
from emnlp_audit.annotation.sheets import export_annotation_sheet
from emnlp_audit.files import load_rubric, load_sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="pilot_14")
    parser.add_argument("--deadline", required=True, help="e.g. 2026-11-18")
    parser.add_argument("--rubric-version", default=paths.DEFAULT_RUBRIC_VERSION)
    parser.add_argument("--seed", type=int, default=2026, help="seed of the annotator assignment")
    parser.add_argument("--order-seed", type=int, default=20261129,
                        help="seed of the paper order in the sheets (seeded shuffle; not by year)")
    parser.add_argument("--force", action="store_true", help="overwrite an existing sheet (destroys filled labels!)")
    args = parser.parse_args()

    out_path = paths.ANNOTATIONS_DIR / args.split / "annotation_sheet.csv"
    if out_path.exists() and not args.force:
        raise SystemExit(f"{out_path} already exists and may contain human labels. Use --force to overwrite.")

    papers = load_sample(args.split)
    n_rows = export_annotation_sheet(out_path, papers, load_rubric(args.rubric_version), args.split, args.deadline,
                                     seed=args.seed, order_seed=args.order_seed)
    print(f"Saved blind double-annotation sheet ({n_rows} rows, {len(papers)} papers, paper order seed "
          f"{args.order_seed}) to {out_path}")


if __name__ == "__main__":
    main()
