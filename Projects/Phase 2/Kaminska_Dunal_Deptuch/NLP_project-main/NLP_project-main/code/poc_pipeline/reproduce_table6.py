"""Recompute Table 6 of the Phase 2 report (relevance results, AttackViz test split, PoC) on a CPU.

  python reproduce_table6.py          (from code/poc_pipeline, inside the venv; about 10 s after installation)

It copies the stored raw model outputs of the PoC run (results/poc/full_regrade/raw, requests, logs, manifest) to a
temporary directory, regrades them with the deterministic rubric (grade.py), recomputes every metric, bootstrap
interval and baseline (analyze.py, seed 0), prints Table 6 and checks that the recomputed metrics/rq1_summary.csv is
identical to the committed one. The repository itself is not modified. Exit code 0 = reproduced, 1 = differs.
"""
import filecmp
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUN = REPO / "results" / "poc" / "full_regrade"
EXTRA = REPO / "results" / "phase2_extra" / "run"
AUDIT = REPO / "results" / "phase2_extra" / "original_chart_audit.csv"
LABEL = {"M0": "M0 detection-only", "M1": "M1 plain", "M2": "M2 defect-aware", "M3": "M3 structured CoT",
         "M4": "M4 committee", "M2T": "M2-T (no image)", "B1": "B1 always relevant", "TP": "TP type prior",
         "B2": "B2 metadata LR", "QR": "Q-rule", "QT": "Q-text LR", "QTN": "Q-text LR, normalised"}


def ci(s):
    lo, hi = (float(x) for x in s.strip("[]").split(","))
    return f"[{lo:.2f}, {hi:.2f}]"


def main():
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "full_regrade"
        shutil.copytree(RUN, run, ignore=shutil.ignore_patterns("graded", "figures", "REPORT.md"))
        for f in (run / "metrics").iterdir():           # keep only the recorded CPU timings (inputs, not results)
            if not f.name.startswith("cpu_timing"):
                f.unlink()
        py = sys.executable
        subprocess.run([py, "grade.py", "--run-dir", str(run)], cwd=HERE, check=True, stdout=subprocess.DEVNULL)
        subprocess.run([py, "analyze.py", "--run-dir", str(run), "--extra-run", str(EXTRA), "--audit", str(AUDIT)],
                       cwd=HERE, check=True, stdout=subprocess.DEVNULL)
        new, old = run / "metrics" / "rq1_summary.csv", RUN / "metrics" / "rq1_summary.csv"
        same = filecmp.cmp(new, old, shallow=False)
        s = pd.read_csv(new).set_index("method")
    print("Table 6: relevance on the misleading charts, AttackViz test split, PoC (68 items, 136 questions)")
    print(f"{'method':<24}{'macro-F1 [95% CI]':<22}{'acc.':>6}{'MCC':>7}{'pair':>7}")
    for m in [m for m in LABEL if m in s.index]:
        r = s.loc[m]
        print(f"{LABEL[m]:<24}{r.macro_f1:.2f} {ci(r.macro_f1_ci):<17}{r.accuracy:>6.2f}{r.mcc:>7.2f}"
              f"{r.pair_accuracy:>7.2f}")
    print(f"identical to results/poc/full_regrade/metrics/rq1_summary.csv: {'yes' if same else 'NO'}"
          f"  ({time.time() - t0:.1f} s)")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
