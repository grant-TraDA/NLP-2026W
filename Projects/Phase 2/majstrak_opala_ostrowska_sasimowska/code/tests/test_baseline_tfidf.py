import subprocess
import sys

import pandas as pd

from src.periods import ROOT


def test_public_tfidf_reproduces_reported_scores(tmp_path):
    output = tmp_path / "baseline.csv"
    subprocess.run(
        [sys.executable, "-m", "scripts.baseline_tfidf", "--out", str(output)],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    expected = pd.read_csv(ROOT / "reports/baseline_tfidf.csv").drop(columns="seconds")
    actual = pd.read_csv(output).drop(columns="seconds")
    pd.testing.assert_frame_equal(actual, expected)
