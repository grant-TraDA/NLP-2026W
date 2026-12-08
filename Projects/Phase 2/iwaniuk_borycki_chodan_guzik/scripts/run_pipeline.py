"""One-command pipeline runner: runs the numbered scripts for one split, each stage in its own process
(so the measured peak memory is attributable to that stage), then aggregates runtime/memory.

Stages (comma-separated, run in this order): download, parse, leakage, rules, validate, eda,
llm-dry-run, llm, runtime.

  # No API key needed: reproduces the rule-baseline validation on the pilot (headline number)
  uv run python scripts/run_pipeline.py --split pilot_14 --stages download,parse,rules,validate

  # No API key needed: EDA incl. the Limitations-heading rate per year on eda_350
  uv run python scripts/run_pipeline.py --split eda_350 --stages download,parse,leakage,rules,eda

For pilot_14 the rules stage re-runs the baseline and compares it with the archived reference run;
if identical, the reference run is validated (no new run folder), otherwise a new run is created.
"""

import _bootstrap  # noqa: F401  (puts src/ on sys.path)

import argparse
import subprocess
import sys
from pathlib import Path

from emnlp_audit import paths
from emnlp_audit.files import read_json

SCRIPTS = Path(__file__).resolve().parent
ORDER = ["download", "parse", "leakage", "rules", "validate", "eda", "llm-dry-run", "llm", "runtime"]
REFERENCE_RULES_RUN = {"pilot_14": "2026-11-16_pilot_14_rule-baseline-v1_rubric-v2.0.0"}
EXPECTED = {  # headline numbers of the reference run (README), checked after `validate`
    "pilot_14": {"overall.mean_item_macro_f1_all_labels": 0.4562,  # primary metric
                 "overall.pooled_raw_agreement": 0.7262, "overall.pooled_cohens_kappa": 0.578,
                 "overall.mean_item_macro_f1": 0.4781},  # secondary (reference classes only)
}


def run(script: str, *args: str) -> None:
    cmd = [sys.executable, str(SCRIPTS / script), *args]
    print(f"\n$ {' '.join(['python', 'scripts/' + script, *args])}", flush=True)
    res = subprocess.run(cmd, cwd=paths.REPO_ROOT)
    if res.returncode != 0:
        sys.exit(f"Stage failed: {script} (exit {res.returncode})")


def latest_rules_run(split: str) -> str:
    cands = sorted(p.name for p in paths.RUNS_DIR.glob(f"*_{split}_rule-baseline-*_rubric-v2.0.0*") if p.is_dir())
    if not cands:
        sys.exit(f"No rule-baseline run for {split}")
    return cands[-1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", required=True)
    p.add_argument("--stages", default="download,parse,rules,validate")
    p.add_argument("--llm-args", default="", help="extra arguments for the llm stage, e.g. '--repeats 3'")
    args = p.parse_args()
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = set(stages) - set(ORDER)
    if unknown:
        sys.exit(f"Unknown stages {unknown}; choose from {ORDER}")
    if args.split.startswith("test") and set(stages) & {"rules", "validate", "llm", "llm-dry-run"}:
        sys.exit("test_140 is held out: no evaluator runs until the evaluator is frozen.")

    validated_run, mismatch = None, False
    for stage in sorted(stages, key=ORDER.index):
        if stage == "download":
            run("02_draw_sample.py", "--split", args.split, "--download-only")
        elif stage == "parse":
            run("03_parse.py", "--split", args.split)
        elif stage == "leakage":
            run("02b_check_leakage.py")
        elif stage == "rules":
            ref = REFERENCE_RULES_RUN.get(args.split)
            if ref:
                run("04_run_rules.py", "--split", args.split, "--reuse-if-identical", ref, "--unique")
                cmp = read_json(paths.RESULTS_DIR / args.split / "rules_rerun_comparison.json")
                validated_run = ref if cmp["identical"] else latest_rules_run(args.split)
            else:
                run("04_run_rules.py", "--split", args.split, "--unique")
                validated_run = latest_rules_run(args.split)
        elif stage == "validate":
            validated_run = validated_run or REFERENCE_RULES_RUN.get(args.split) or latest_rules_run(args.split)
            run("07_validate.py", "--split", args.split, "--run", validated_run)
            exp = EXPECTED.get(args.split)
            if exp:
                rep = read_json(paths.RESULTS_DIR / args.split / f"iaa_and_validation_{validated_run}.json")
                got = rep["bootstrap"]["point_estimates"]
                reused = validated_run == REFERENCE_RULES_RUN.get(args.split)
                ok = all(abs(got[k] - v) < 1e-4 for k, v in exp.items())
                print(f"\nHeadline check vs README: {'MATCH' if ok else 'MISMATCH'} "
                      + ", ".join(f"{k}={got[k]} (expected {v})" for k, v in exp.items()))
                if not reused:
                    print(f"  The re-run rules differ from {REFERENCE_RULES_RUN[args.split]} (see "
                          f"results/{args.split}/rules_rerun_comparison.json); validated the new run {validated_run}.")
                if not ok:
                    mismatch = True
        elif stage == "eda":
            run("09_eda.py")
        elif stage == "llm-dry-run":
            run("05_run_llm.py", "--split", args.split, "--dry-run")
        elif stage == "llm":
            run("05_run_llm.py", "--split", args.split, *args.llm_args.split())
        elif stage == "runtime":
            pass
    run("11_runtime_summary.py")
    if mismatch:
        sys.exit("Headline numbers differ from the README (MISMATCH above).")


if __name__ == "__main__":
    main()
