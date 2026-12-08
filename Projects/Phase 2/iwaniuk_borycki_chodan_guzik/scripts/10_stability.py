"""Step 10: label stability across repeated LLM runs (same model, prompt, settings).

Give the repeat runs explicitly (--runs) or a run-id prefix (--prefix, matched against runs/ and
taking every '<prefix>_rep<k>' folder). Outputs results/<split>/stability_<name>.json (flip rate per
item, % units with any disagreement, Fleiss' kappa, mean pairwise Cohen's kappa, per year) and
results/<split>/stability_<name>/majority_vote/evaluations.{json,csv} (majority-vote labels, which
07_validate.py accepts as --run <path>).
"""

import _bootstrap  # noqa: F401  (puts src/ on sys.path)

import argparse
import re

from emnlp_audit import paths
from emnlp_audit.analysis.stability import majority_records, stability_report
from emnlp_audit.evaluators.runs import resolve_run_dir
from emnlp_audit.files import read_json, write_csv, write_json, write_records
from emnlp_audit.runtime import measure_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="pilot_14")
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--runs", nargs="+")
    g.add_argument("--prefix", help="e.g. 2026-12-01_pilot_14_meta--muse-ember_rubric-v2.0.0_anon_effort-medium")
    parser.add_argument("--name", help="output name (default: derived from the runs)")
    args = parser.parse_args()

    if args.prefix:
        run_ids = sorted(p.name for p in paths.RUNS_DIR.iterdir()
                         if re.fullmatch(re.escape(args.prefix) + r"_rep\d+", p.name))
    else:
        run_ids = args.runs
    if len(run_ids) < 2:
        raise SystemExit(f"Need >= 2 repeat runs, found {run_ids}")
    runs = {r: read_json(resolve_run_dir(r) / "evaluations.json") for r in run_ids}
    name = args.name or re.sub(r"_rep\d+$", "", run_ids[0])
    out_dir = paths.RESULTS_DIR / args.split
    with measure_stage("stability", args.split, n_items=len(run_ids), run_id=name):
        report = stability_report(runs)
        units = report.pop("units")
        write_json(out_dir / f"stability_{name}.json", report)
        write_csv(out_dir / f"stability_{name}_units.csv",
                  [{**{k: v for k, v in u.items() if k != "labels"}, "labels": "|".join(u["labels"])} for u in units])
        report["units"] = units
        write_records(out_dir / f"stability_{name}" / "majority_vote" / "evaluations", majority_records(report, runs))
    o = report["overall"]
    print(f"{len(run_ids)} repeats, {o['n_units']} units: any-disagreement {o['flip_rate']}, "
          f"Fleiss kappa {o['fleiss_kappa']}, mean pairwise Cohen kappa {o['mean_pairwise_cohens_kappa']}")
    for iid, v in report["per_item"].items():
        print(f"  {iid}: flip rate {v['flip_rate']}, Fleiss {v['fleiss_kappa']}")
    print(f"-> {out_dir / ('stability_' + name + '.json')}")


if __name__ == "__main__":
    main()
