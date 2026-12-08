"""Step 4: run the rule-based baseline evaluator on a sample; results go to a new runs/<run_id>/.

With --reuse-if-identical <run_id>, the evaluations are compared with an existing run first; if every
(paper, item) status, compliance, quote and location is identical, no new run is created and the
existing run is reused (the comparison is written to results/<split>/rules_rerun_comparison.json).
"""

import _bootstrap  # noqa: F401  (puts src/ on sys.path)

import argparse
import datetime as dt
import sys

from emnlp_audit import paths
from emnlp_audit.evaluators import rules
from emnlp_audit.evaluators.runs import compare_evaluations, create_run_dir, make_run_id, resolve_run_dir
from emnlp_audit.files import load_rubric, load_sample, load_sample_metadata, read_json, write_json, write_records
from emnlp_audit.parsing.pdf_parser import parse_paper
from emnlp_audit.provenance import git_info, sha256_file
from emnlp_audit.runtime import measure_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="pilot_14")
    parser.add_argument("--rubric-version", default=paths.DEFAULT_RUBRIC_VERSION)
    parser.add_argument("--run-id", help="override the default <date>_<split>_<evaluator>_rubric-v<version>")
    parser.add_argument("--reuse-if-identical", metavar="RUN_ID", help="compare with this run; reuse it if identical")
    parser.add_argument("--unique", action="store_true", help="append -2, -3, ... if the run id already exists")
    args = parser.parse_args()

    if args.split.startswith("test"):
        sys.exit("Refusing to run an evaluator on the held-out test split before the evaluator is frozen.")
    rubric = load_rubric(args.rubric_version)
    papers = load_sample(args.split)

    with measure_stage("rules", args.split, n_items=len(papers), log=False) as rec:
        all_evals, parsers_used = [], set()
        for paper in papers:
            parsed = parse_paper(paper)
            parsers_used.add(parsed.get("parser", "none"))
            all_evals.extend(rules.evaluate_paper(paper, parsed, rubric))

    if args.reuse_if_identical:
        ref_dir = resolve_run_dir(args.reuse_if_identical)
        cmp = compare_evaluations(read_json(ref_dir / "evaluations.json"), all_evals)
        cmp.update({"reference_run": ref_dir.name, "new_evaluator": rules.EVALUATOR_NAME,
                    "new_parser": sorted(parsers_used), "compared_on": dt.date.today().isoformat()})
        write_json(paths.RESULTS_DIR / args.split / "rules_rerun_comparison.json", cmp)
        if cmp["identical"]:
            print(f"Re-run is identical to {ref_dir.name} on {cmp['n_compared']} records; reusing it (no new run).")
            rec.update(run_id=ref_dir.name, note="re-run identical to reference run; reused")
            from emnlp_audit.runtime import append_log
            append_log(dict(rec))
            return
        print(f"Re-run differs from {ref_dir.name} in {cmp['n_different']} of {cmp['n_compared']} records; "
              "creating a new run.")

    run_id = args.run_id or make_run_id(args.split, rules.EVALUATOR_NAME.replace("_", "-"), args.rubric_version)
    run_dir = create_run_dir(run_id, unique=args.unique)
    write_records(run_dir / "evaluations", all_evals)
    rec["run_id"] = run_dir.name
    write_json(run_dir / "runtime.json", dict(rec))
    from emnlp_audit.runtime import append_log
    append_log(dict(rec))
    write_json(run_dir / "config.json", {
        "run_id": run_dir.name,
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "evaluator": rules.EVALUATOR_NAME,
        "evaluator_class": "classical (deterministic regex/heading rules; no training, no hyperparameters)",
        "split": args.split,
        "sample_file": paths.to_repo_relative(paths.sample_path(args.split)),
        "sample_sha256": sha256_file(paths.sample_path(args.split)),
        "sample_seed": load_sample_metadata(args.split).get("random_seed", papers[0].get("random_seed")),
        "n_papers": len(papers),
        "rubric_version": rubric.get("rubric_version", args.rubric_version),
        "parser": sorted(parsers_used),
        "suspect_parse_guard": True,
        **git_info(),
    })
    print(f"Saved {len(all_evals)} evaluations to {run_dir}")


if __name__ == "__main__":
    main()
