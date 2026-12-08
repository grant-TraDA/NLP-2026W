"""Step 7: human-human agreement (Cohen's kappa) and evaluator-vs-reference validation.

Reference labels: annotator consensus, else data/annotations/<split>/adjudication.csv.
Bootstrap (from 2026-11-29): PRIMARY CIs = unstratified paper-level (cluster) bootstrap, 2,000
replicates, seed 42 (`bootstrap`); the year x track stratified version is kept as `bootstrap_year_stratified`
(sensitivity). Primary metric (from 2026-11-29): `overall.mean_item_macro_f1_all_labels`, the mean over items of the
macro-F1 averaged over the union of reference and predicted labels (scikit-learn's default). The
Phase 1 variant (classes with reference support only) is reported as secondary
`overall.mean_item_macro_f1`. For a run with a derived no-examples rubric, the cited/uncited split
(`prompt_example_overlap`) is computed against the units cited in the *source* rubric, with
`examples_in_prompt = false`, so few-shot and no-examples runs are split on the same units.
Outputs (results/<split>/):
  iaa_and_validation_<run>.json      full report (per item, bootstrap 95% CIs, error rates by
                                     year/period, disagreement direction, quote-evidence check)
  validation_<run>_errors_by_year.csv
  validation_<run>_confusion.csv
"""

import _bootstrap  # noqa: F401  (puts src/ on sys.path)

import argparse
import json

from emnlp_audit import paths
from emnlp_audit.analysis.iaa import load_double_annotations, load_human_evidence
from emnlp_audit.analysis.validation import full_validation, load_adjudicated_labels, sync_adjudication_sheet
from emnlp_audit.evaluators.runs import resolve_run_dir
from emnlp_audit.files import load_rubric, load_sample, read_json, write_csv, write_json
from emnlp_audit.runtime import measure_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="pilot_14")
    parser.add_argument("--run", required=True, help="run id under runs/ or a folder with evaluations.json")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sheet = paths.ANNOTATIONS_DIR / args.split / "annotation_sheet.csv"
    if not sheet.exists():
        raise SystemExit(f"Annotation sheet not found: {sheet}")
    grouped = load_double_annotations(sheet)
    if not grouped:
        print(f"No completed human annotations found yet in {sheet} (or by_annotator/).")
        return

    adj_path = paths.ANNOTATIONS_DIR / args.split / "adjudication.csv"
    unresolved = sync_adjudication_sheet(grouped, adj_path)
    if unresolved > 0:
        print(f"[INFO] {unresolved} annotator disagreement(s) need adjudication in {adj_path}.")

    run_dir = resolve_run_dir(args.run)
    # A folder outside runs/ (e.g. results/<split>/stability_<prefix>/majority_vote) is named after its
    # parent too, so two majority-vote folders do not write the same report file.
    run_name = run_dir.name if run_dir.resolve().parent == paths.RUNS_DIR.resolve() \
        else f"{run_dir.parent.name}_{run_dir.name}"
    run_cfg = read_json(run_dir / "config.json") if (run_dir / "config.json").exists() else {}
    if not run_cfg and "stability_" in run_name:  # majority vote of repeats: config of the first repeat
        cfgs = sorted(paths.RUNS_DIR.glob(run_dir.parent.name.removeprefix("stability_") + "_rep*/config.json"))
        run_cfg = read_json(cfgs[0]) if cfgs else {}
    rubric_version = run_cfg.get("rubric_version")
    if rubric_version and not paths.rubric_path(rubric_version).exists():
        rubric_version = rubric_version.split("-")[0]  # "1.0.0-poc" is stored as rubric_v1.0.0.json
    rubric = load_rubric(rubric_version) if rubric_version and paths.rubric_path(rubric_version).exists() else None
    examples_in_prompt = True
    if rubric and rubric.get("derived_from"):  # no-examples variant: split on the source rubric's cited units
        examples_in_prompt = False
        rubric = load_rubric(rubric["derived_from"]["rubric_version"])
    is_llm = bool(run_cfg.get("model") or run_cfg.get("provider"))
    meta = {p["anthology_id"]: {"year": int(p["year"]), "track": p["track"]} for p in load_sample(args.split)}
    out_dir = paths.RESULTS_DIR / args.split
    with measure_stage("validation", args.split, n_items=len(meta), run_id=run_name):
        report = full_validation(grouped, read_json(run_dir / "evaluations.json"), load_adjudicated_labels(adj_path),
                                 meta, human_rows=load_human_evidence(sheet), n_boot=args.n_boot, seed=args.seed,
                                 rubric=rubric)
        if "prompt_example_overlap" in report:
            report["prompt_example_overlap"]["examples_in_prompt"] = examples_in_prompt
        report = {"run": run_name, "split": args.split,
                  "primary_metric": "overall.mean_item_macro_f1_all_labels",
                  "secondary_metric": "overall.mean_item_macro_f1 (classes with reference support only; Phase 1)",
                  **report}
        write_json(out_dir / f"iaa_and_validation_{run_name}.json", report)

        rows = []
        for scope, block in [("year", report["error_rates"]["by_year"]),
                             ("period", report["error_rates"]["by_period"])]:
            for key, res in block.items():
                for item, v in res.items():
                    rows.append({"scope": scope, "group": key, "item": item, "errors": v["k"], "n": v["n"],
                                 "error_rate": v["rate"], "ci95_low": v["ci95_low"], "ci95_high": v["ci95_high"]})
        write_csv(out_dir / f"validation_{run_name}_errors_by_year.csv", rows)
        cm_rows = [{"item": iid, "reference": ref, **preds}
                   for iid, v in report["per_item"].items()
                   for ref, preds in v["confusion_matrix_reference_x_evaluator"].items()]
        write_csv(out_dir / f"validation_{run_name}_confusion.csv", cm_rows)

    b = report["bootstrap"]
    pe, ci = b["point_estimates"], b["cis"]
    cs = report["bootstrap_year_stratified"]["cis"]
    print(f"{run_name} on {args.split}: {report['n_units_compared']} units, {report['n_papers']} papers")
    for k, tag in (("overall.mean_item_macro_f1_all_labels", "PRIMARY"), ("overall.pooled_raw_agreement", ""),
                   ("overall.pooled_cohens_kappa", ""), ("overall.mean_item_macro_f1", "secondary, reference classes")):
        print(f"  {k}: {pe[k]} (95% CI {ci[k]['ci95_low']}-{ci[k]['ci95_high']}; year-stratified "
              f"{cs[k]['ci95_low']}-{cs[k]['ci95_high']})" + (f"  [{tag}]" if tag else ""))
    for iid, v in report["per_item"].items():
        print(f"  {iid}: macro-F1 (all labels) {v['evaluator_vs_reference_macro_f1_all_labels']} (reference classes "
              f"{v['evaluator_vs_reference_macro_f1']}), raw agr. "
              f"{v['evaluator_vs_reference_raw_agreement']}, human kappa {v['human_cohens_kappa']}")
    per = report["error_rates"]["by_period"]
    print("  error rate by period: " + json.dumps({k: (v["pooled"]["rate"], v["pooled"]["n"]) for k, v in per.items()}))
    ov = report.get("prompt_example_overlap")
    if ov and ov["cited_as_example"]["n_units"] and is_llm:
        ins, outs = ov["cited_as_example"], ov["not_cited"]
        where = "in the LLM prompt" if examples_in_prompt else "NOT in this run's prompt (no-examples variant)"
        print(f"  [{'WARN' if examples_in_prompt else 'INFO'}] {ins['n_units']} of {report['n_units_compared']} units "
              f"are cited as labelled examples in rubric v{ov['rubric_version']} ({where}): raw agr. "
              f"{ins['raw_agreement']['rate']} on them vs {outs['raw_agreement']['rate']} on the other "
              f"{outs['n_units']} (kappa {outs['cohens_kappa']})")
    print(f"-> {out_dir / ('iaa_and_validation_' + run_name + '.json')}")


if __name__ == "__main__":
    main()
