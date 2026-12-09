"""Frozen test-set scoring for validation-selected A, B and C models."""

from __future__ import annotations

import hashlib
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from clickbait.embeddings import EMBEDDING_DIM
from clickbait.metrics import evaluate_split, tune_threshold
from clickbait.models.neural import load_neural_inputs
from clickbait.splits import load_manifest
from clickbait.tuning import fit_lr, make_lr, tune_lr_c


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_frozen(
    root: Path,
    results_dir: Path,
    manifest,
    system: str,
    expected_hashes: dict[str, str],
) -> tuple[Any, dict[str, Any], pd.DataFrame]:
    summary_path = results_dir / f"system_{system.lower()}_{manifest.name}_validation.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing validation summary for {system}: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("system") != system or summary.get("split") != manifest.name:
        raise ValueError(f"Validation summary mismatch for {system} on {manifest.name}")
    if summary.get("evaluation_partition") != "val":
        raise ValueError(f"Expected validation-only summary for {system}")
    for key in ("source_sha256", "manifest_sha256", "uv_lock_sha256"):
        if summary.get(key) != expected_hashes[key]:
            raise ValueError(f"{system} validation {key} does not match current inputs")
    if system != "A" and summary.get("embedding_archive_sha256") != expected_hashes["embedding_archive_sha256"]:
        raise ValueError(f"{system} embedding_archive_sha256 does not match current cache")

    model_path = root / summary["artifacts"]["model"]
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing frozen model for {system}: {model_path}")
    if "model_sha256" in summary and _sha256(model_path) != summary["model_sha256"]:
        raise ValueError(f"{system} model file does not match recorded model_sha256")
    with model_path.open("rb") as f:
        model = pickle.load(f)

    val_pred_path = root / summary["artifacts"]["validation_predictions"]
    if not val_pred_path.is_file():
        raise FileNotFoundError(f"Missing validation predictions for {system}: {val_pred_path}")
    if "validation_predictions_sha256" in summary and _sha256(val_pred_path) != summary["validation_predictions_sha256"]:
        raise ValueError(f"{system} validation_predictions file does not match validation_predictions_sha256")
    val_preds = pd.read_parquet(val_pred_path)
    if val_preds["post_id"].tolist() != manifest.val_ids:
        raise ValueError(f"{system} validation predictions IDs do not match manifest.val_ids")
    return model, summary, val_preds


def _equalized_scaling_diagnostic(
    posts_all: pd.DataFrame,
    manifest,
    cache_dir: Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Supplementary check: StandardScaler on ALL features (embeddings + cues) in B and C."""
    train = posts_all.loc[manifest.train_ids].reset_index()
    val = posts_all.loc[manifest.val_ids].reset_index()
    test = posts_all.loc[manifest.test_ids].reset_index()
    y_train, y_val, y_test = train["label"].to_numpy(), val["label"].to_numpy(), test["label"].to_numpy()
    seed = int(cfg["random_seed"])
    # Include C=0.001 because standardizing 384 unit-normed dims raises their variance ~400x.
    ext_cfg = {**cfg, "grid_search": {**cfg["grid_search"], "C": sorted({0.001, *cfg["grid_search"]["C"]})}}

    out: dict[str, Any] = {"systems": {}}
    for s in ("B", "C"):
        x_tr = load_neural_inputs(train, cache_dir, cfg, s)
        x_va = load_neural_inputs(val, cache_dir, cfg, s)
        x_te = load_neural_inputs(test, cache_dir, cfg, s)
        scaler = StandardScaler().fit(x_tr)
        x_tr_s, x_va_s, x_te_s = scaler.transform(x_tr), scaler.transform(x_va), scaler.transform(x_te)
        best_c, best_val_f1, _ = tune_lr_c(x_tr_s, y_train, x_va_s, y_val, ext_cfg, seed)
        clf = fit_lr(make_lr(best_c, ext_cfg, seed), x_tr_s, y_train)
        p_te = clf.predict_proba(x_te_s)[:, 1]
        y_te = (p_te > 0.5).astype(int)
        out["systems"][s] = {
            "selected_C": best_c,
            "validation_macro_f1": best_val_f1,
            "test": evaluate_split(y_test, p_te, y_te),
        }
    out["delta_macro_f1_C_minus_B"] = (
        out["systems"]["C"]["test"]["macro_f1"] - out["systems"]["B"]["test"]["macro_f1"]
    )
    out["delta_ap_C_minus_B"] = (
        out["systems"]["C"]["test"]["average_precision"] - out["systems"]["B"]["test"]["average_precision"]
    )
    return out


def evaluate_frozen_test(
    root: Path,
    cfg: dict[str, Any],
    split_name: str,
    systems: tuple[str, ...] = ("A", "B", "C"),
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Verify frozen validation artifacts and score manifest.test_ids in exact ID order."""
    source = root / cfg["paths"]["data_processed"] / "posts.parquet"
    manifest_path = root / cfg["paths"]["splits"] / f"{split_name}.json"
    cache_dir = root / cfg["paths"]["cache"] / "embeddings"
    val_dir = root / cfg["paths"]["results"]
    manifest = load_manifest(manifest_path)

    expected_hashes = {
        "source_sha256": _sha256(source),
        "manifest_sha256": _sha256(manifest_path),
        "uv_lock_sha256": _sha256(root / "uv.lock"),
    }
    if any(s != "A" for s in systems):
        expected_hashes["embedding_archive_sha256"] = json.loads(
            (cache_dir / "meta.json").read_text(encoding="utf-8")
        )["archive_sha256"]

    t0 = time.perf_counter()
    loaded = {s: _load_frozen(root, val_dir, manifest, s, expected_hashes) for s in systems}
    load_seconds = time.perf_counter() - t0

    posts = pd.read_parquet(
        source, columns=["post_id", "post_text", "label"],
        filters=[("post_id", "in", manifest.test_ids)],
    ).set_index("post_id")
    test = posts.loc[manifest.test_ids].reset_index()
    y_true = test["label"].to_numpy()

    features: dict[str, Any] = {}
    timing: dict[str, Any] = {"load_and_verify_frozen": load_seconds}
    for s in systems:
        start = time.perf_counter()
        features[s] = test["post_text"] if s == "A" else load_neural_inputs(test, cache_dir, cfg, s)
        timing[f"features_{s}"] = time.perf_counter() - start
    if "B" in features and "C" in features:
        if not np.array_equal(features["B"], features["C"][:, :EMBEDDING_DIM]):
            raise ValueError("B and C test embeddings are not identical")

    preds = pd.DataFrame({"post_id": test["post_id"].to_numpy(), "partition": "test", "y_true": y_true})
    sys_results: dict[str, Any] = {}
    tuned_results: dict[str, Any] = {}
    for s in systems:
        model, val_summary, val_preds = loaded[s]
        start = time.perf_counter()
        y_prob = model.predict_proba(features[s])[:, 1]
        y_pred = (y_prob > 0.5).astype(int)
        timing[f"predict_{s}"] = time.perf_counter() - start

        y_val = val_preds["y_true"].to_numpy()
        p_val = val_preds["p_clickbait"].to_numpy()
        preds[f"y_pred_{s}"] = y_pred
        preds[f"p_clickbait_{s}"] = y_prob

        sys_results[s] = {
            "selected_C": val_summary["best_C"],
            "validation_macro_f1": val_summary["validation"]["macro_f1"],
            "model_sha256": val_summary.get("model_sha256"),
            "test": evaluate_split(y_true, y_prob, y_pred),
        }

        val_t, val_t_f1 = tune_threshold(y_val, p_val)
        y_pred_t = (y_prob > val_t).astype(int)
        tuned_results[s] = {
            "val_threshold": val_t,
            "val_macro_f1_at_threshold": val_t_f1,
            "test": evaluate_split(y_true, y_prob, y_pred_t),
        }

    summary: dict[str, Any] = {
        "split": manifest.name,
        "split_type": manifest.split_type,
        "evaluation_partition": "test",
        "n_test": len(test),
        "positive_count": int(y_true.sum()),
        "positive_rate": float(y_true.mean()),
        "systems": sys_results,
        "supplementary_val_threshold": {"systems": tuned_results},
        "timing_seconds": timing,
        **expected_hashes,
    }
    if "B" in sys_results and "C" in sys_results:
        summary["delta_macro_f1_C_minus_B"] = (
            sys_results["C"]["test"]["macro_f1"] - sys_results["B"]["test"]["macro_f1"]
        )
        summary["delta_ap_C_minus_B"] = (
            sys_results["C"]["test"]["average_precision"] - sys_results["B"]["test"]["average_precision"]
        )
        b_ok = preds["y_pred_B"].to_numpy() == y_true
        c_ok = preds["y_pred_C"].to_numpy() == y_true
        summary["disagreements_C_vs_B"] = {
            "c_fixes_b": int((~b_ok & c_ok).sum()),
            "c_breaks_b": int((b_ok & ~c_ok).sum()),
            "both_correct": int((b_ok & c_ok).sum()),
            "both_wrong": int((~b_ok & ~c_ok).sum()),
        }
        summary["supplementary_val_threshold"]["delta_macro_f1_C_minus_B"] = (
            tuned_results["C"]["test"]["macro_f1"] - tuned_results["B"]["test"]["macro_f1"]
        )
        all_ids = manifest.train_ids + manifest.val_ids + manifest.test_ids
        posts_all = pd.read_parquet(
            source, columns=["post_id", "post_text", "label"],
            filters=[("post_id", "in", all_ids)],
        ).set_index("post_id")
        summary["supplementary_equalized_scaling"] = _equalized_scaling_diagnostic(
            posts_all, manifest, cache_dir, cfg
        )
    return summary, preds
