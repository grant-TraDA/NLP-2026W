"""Step 2b: duplicate and leakage check over the manifest and all frozen samples.

Outputs: results/leakage/overlap_report.json, results/leakage/manifest_title_duplicates.csv
Exit code 1 if any two splits share an anthology id or a normalised title. Declared supersets (sample
metadata `contains`, e.g. auto_1400 contains eda_350) are checked for full containment instead.
"""

import _bootstrap  # noqa: F401  (puts src/ on sys.path)

import argparse
import sys

from emnlp_audit import paths
from emnlp_audit.corpus.overlap import manifest_duplicates, split_overlap
from emnlp_audit.corpus.sampling import sample_papers
from emnlp_audit.files import read_csv, read_json, write_csv, write_json
from emnlp_audit.provenance import sha256_file
from emnlp_audit.runtime import measure_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="*", help="default: every data/samples/*.json")
    args = parser.parse_args()

    manifest = read_csv(paths.MANIFEST_PATH)
    files = sorted(paths.SAMPLES_DIR.glob("*.json"))
    objs = {p.stem: read_json(p) for p in files if not args.splits or p.stem in args.splits}
    splits = {k: sample_papers(v) for k, v in objs.items()}
    # declared supersets (e.g. auto_1400 contains eda_350): checked for containment, not counted as leakage
    nested = {k: v["metadata"]["contains"] for k, v in objs.items()
              if isinstance(v, dict) and v.get("metadata", {}).get("contains")}
    with measure_stage("leakage_check", "+".join(sorted(splits)), out_dir=paths.LEAKAGE_DIR,
                       n_items=len(manifest)):
        dup = manifest_duplicates(manifest)
        ovl = split_overlap(splits, manifest, nested=nested)
        report = {
            "manifest_sha256": sha256_file(paths.MANIFEST_PATH),
            "title_normalisation": "NFKD, accents removed, lower-case, non-alphanumeric runs -> one space",
            "manifest": {k: v for k, v in dup.items() if k != "duplicate_title_groups"},
            "split_overlap": ovl,
            "manifest_duplicate_title_groups": dup["duplicate_title_groups"],
        }
        write_json(paths.LEAKAGE_DIR / "overlap_report.json", report)
        rows = [{"normalized_title": g["normalized_title"], "kind": g["kind"], "anthology_id": p["anthology_id"],
                 "year": p["year"], "track": p["track"], "title": p["title"]}
                for g in dup["duplicate_title_groups"] for p in g["papers"]]
        write_csv(paths.LEAKAGE_DIR / "manifest_title_duplicates.csv", rows,
                  ["normalized_title", "kind", "anthology_id", "year", "track", "title"])

    print(f"Manifest: {dup['n_papers']} papers, {dup['n_duplicate_anthology_ids']} duplicate ids, "
          f"{dup['n_duplicate_title_groups']} duplicate-title groups {dup['duplicate_title_groups_by_kind']}")
    for pair, v in ovl["pairwise"].items():
        print(f"  {pair}: shared ids={len(v['shared_anthology_ids'])}, shared titles={len(v['shared_normalized_titles'])}")
    for pair, v in ovl["nested"].items():
        print(f"  {pair} (by design): {v['n_contained']}/{v['n_subset']} contained -> "
              f"{'OK' if v['fully_contained'] else 'ERROR'}")
    twins = {k: len(v) for k, v in ovl["sample_papers_with_title_twins_in_manifest"].items()}
    print(f"Sample papers with a same-title twin elsewhere in the manifest: {twins}")
    print(f"Leakage between/within splits: {'YES' if ovl['any_leakage'] else 'none'} -> {paths.LEAKAGE_DIR}")
    sys.exit(1 if ovl["any_leakage"] else 0)


if __name__ == "__main__":
    main()
