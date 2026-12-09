#!/usr/bin/env python3
"""Fit system A, B or C on a manifest's training rows and score validation only."""
import argparse
import hashlib
import json
import pickle
import platform
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version

import pandas as pd

from clickbait.config import load_config, repo_root
from clickbait.cues import CUE_NAMES
from clickbait.embeddings import EMBEDDING_DIM
from clickbait.metrics import hardware_and_memory
from clickbait.models.neural import train_neural_validation
from clickbait.models.system_a import train_system_a_validation
from clickbait.splits import load_manifest
from clickbait.tuning import TuningConvergenceError


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=["A", "B", "C"], required=True)
    parser.add_argument("--split", required=True, help="Manifest basename, e.g. temporal_main")
    args = parser.parse_args()
    cfg = load_config()
    root = repo_root()
    source = root / cfg["paths"]["data_processed"] / "posts.parquet"
    manifest_path = root / cfg["paths"]["splits"] / f"{args.split}.json"
    manifest = load_manifest(manifest_path)
    posts = pd.read_parquet(
        source, columns=["post_id", "post_text", "label"],
        filters=[("post_id", "in", manifest.train_ids + manifest.val_ids)],
    ).set_index("post_id")
    train = posts.loc[manifest.train_ids].reset_index()
    val = posts.loc[manifest.val_ids].reset_index()
    cache_dir = root / cfg["paths"]["cache"] / "embeddings"
    results_dir = root / cfg["paths"]["results"]
    run_dir = results_dir / "runs" / f"{args.system.lower()}_{manifest.name}_validation"
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        if args.system == "A":
            model, summary, predictions = train_system_a_validation(train, val, cfg)
        else:
            model, summary, predictions = train_neural_validation(train, val, cache_dir, cfg, args.system)
    except TuningConvergenceError as error:
        failure = run_dir / "tuning_failure.json"
        failure.write_text(json.dumps({
            "system": args.system, "split": manifest.name, "status": "failed",
            "config": cfg, "candidates": error.candidates,
        }, indent=2) + "\n", encoding="utf-8")
        raise SystemExit(f"{error}; details: {failure.relative_to(root)}") from error

    model_path = run_dir / "model.pkl"
    predictions_path = run_dir / "validation_predictions.parquet"
    with model_path.open("wb") as f:
        pickle.dump(model, f)
    predictions.to_parquet(predictions_path, index=False)
    runtime = hardware_and_memory()
    summary.update({
        "split": manifest.name, "split_type": manifest.split_type,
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
        "measurement": {"peak_rss": "process-wide high-water host RSS for this validation run"},
        "config": cfg,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "uv_lock_sha256": hashlib.sha256((root / "uv.lock").read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "validation_predictions_sha256": hashlib.sha256(predictions_path.read_bytes()).hexdigest(),
        "artifacts": {
            "model": str(model_path.relative_to(root)),
            "validation_predictions": str(predictions_path.relative_to(root)),
        },
    })
    if args.system == "C":
        coefs = model.named_steps["classifier"].coef_[0, EMBEDDING_DIM:]
        summary["cue_weights"] = dict(zip(CUE_NAMES, [float(w) for w in coefs], strict=True))
    if args.system != "A":
        summary["embedding_archive_sha256"] = json.loads(
            (cache_dir / "meta.json").read_text(encoding="utf-8"))["archive_sha256"]
    summary_path = results_dir / f"system_{args.system.lower()}_{manifest.name}_validation.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{args.system} {manifest.name}/val: macro_f1={summary['validation']['macro_f1']:.6f}; best_C={summary['best_C']:.6g}")
    print(f"All {len(summary['tuning']['candidates'])} candidates converged; wrote {summary_path.relative_to(root)}")


if __name__ == "__main__":
    main()
