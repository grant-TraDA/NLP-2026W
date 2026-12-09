#!/usr/bin/env python3
"""Score frozen validation-selected A, B and C models on a manifest's test split."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version

import pandas as pd

from clickbait.config import load_config, repo_root
from clickbait.evaluation import evaluate_frozen_test
from clickbait.metrics import hardware_and_memory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, help="Manifest basename, e.g. temporal_main")
    parser.add_argument("--systems", nargs="+", choices=["A", "B", "C"], default=["A", "B", "C"])
    parser.add_argument("--verify", action="store_true", help="Reload models and verify saved predictions match exactly")
    args = parser.parse_args()
    systems = tuple(dict.fromkeys(args.systems))

    cfg = load_config()
    root = repo_root()
    summary, preds = evaluate_frozen_test(root, cfg, args.split, systems=systems)

    tag = "".join(s.lower() for s in systems)
    test_dir = root / "results" / "test"
    run_dir = test_dir / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    pred_path = run_dir / f"{tag}_{args.split}_test_predictions.parquet"
    summary_path = test_dir / f"{tag}_{args.split}_test.json"

    if args.verify:
        saved = pd.read_parquet(pred_path)
        pd.testing.assert_frame_equal(preds, saved, check_exact=True)
        print(f"Verified exact reload match for {systems} on {args.split}/test ({len(preds)} rows)")
        return

    preds.to_parquet(pred_path, index=False)
    runtime = hardware_and_memory()
    summary.update({
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": shlex.join(["uv", "run", "--locked", "python", *sys.argv]),
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "code_dirty": bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--", "src", "scripts", "configs", "resources", "pyproject.toml", "uv.lock"],
            cwd=root, text=True,
        ).strip()),
        "python_version": platform.python_version(),
        "package_versions": {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow")},
        "hardware": runtime["hardware"],
        "peak_rss_bytes": runtime["peak_rss_bytes"],
        "measurement": {
            "test_inference": "feature loading/construction plus predict_proba and predict; cached MiniLM embeddings",
            "peak_rss": "process-wide high-water host RSS for this test evaluation run",
        },
        "predictions": str(pred_path.relative_to(root)),
        "predictions_sha256": hashlib.sha256(pred_path.read_bytes()).hexdigest(),
    })
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    parts = [f"{s}={summary['systems'][s]['test']['macro_f1']:.6f}" for s in systems]
    delta = summary.get("delta_macro_f1_C_minus_B")
    delta_str = f"; C-B={delta:+.6f}" if delta is not None else ""
    print(f"{args.split}/test (n={summary['n_test']}): " + ", ".join(parts) + delta_str)
    tuned = summary.get("supplementary_val_threshold", {})
    if "delta_macro_f1_C_minus_B" in tuned:
        t_parts = [f"{s}={tuned['systems'][s]['test']['macro_f1']:.4f} (t={tuned['systems'][s]['val_threshold']:.3f})" for s in systems]
        print("  val-tuned threshold: " + ", ".join(t_parts) + f"; C-B={tuned['delta_macro_f1_C_minus_B']:+.4f}")
    eq = summary.get("supplementary_equalized_scaling", {})
    if "delta_macro_f1_C_minus_B" in eq:
        eb = eq["systems"]["B"]["test"]["macro_f1"]
        ec = eq["systems"]["C"]["test"]["macro_f1"]
        print(f"  equalized scaling: B_std={eb:.4f}, C_std={ec:.4f}; C-B={eq['delta_macro_f1_C_minus_B']:+.4f}")
    print(f"Wrote {summary_path.relative_to(root)}")


if __name__ == "__main__":
    main()
