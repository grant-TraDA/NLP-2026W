"""Analysis utilities for multilingual Debate-to-Detect experiment JSON files.

Expected layout:
experiments/<experiment_name>/{pl,bg,ru}_test_*.json
Optional measured resource reports: resources_pl.json, resources_bg.json, ...
Each language JSON should contain `selection`, `metrics`, and `results`.
"""
from __future__ import annotations

import itertools
import json
import os
import platform
import random
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

METRIC_COLUMNS = ["accuracy", "macro_f1", "f1_negative", "f1_positive", "precision_positive", "recall_positive", "precision_negative", "recall_negative"]


def _read_json(path: Path) -> Optional[dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _config(data: dict[str, Any]) -> dict[str, Any]:
    metrics_block = data.get("metrics", {})
    if isinstance(metrics_block, dict) and isinstance(metrics_block.get("config"), dict):
        return metrics_block["config"]
    if isinstance(data.get("config"), dict):
        return data["config"]
    results = data.get("results", [])
    if results and isinstance(results[0], dict) and isinstance(results[0].get("config"), dict):
        return results[0]["config"]
    return {}


def _language(data: dict[str, Any], path: Path) -> str:
    value = data.get("language")
    if isinstance(value, str) and value.strip():
        return value.strip().lower()
    match = re.match(r"([a-z]{2})[_-]", path.stem.lower())
    return match.group(1) if match else "unknown"


def _as_binary(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"0", "false", "no", "negative", "no_persuasion"}:
            return 0
        if v in {"1", "true", "yes", "positive", "persuasion_present"}:
            return 1
    return None


def _gold_label(item: dict[str, Any]) -> Optional[int]:
    gold = _as_binary(item.get("gold_label"))
    if gold is not None:
        return gold
    labels = item.get("gold_labels")
    if isinstance(labels, list):
        return int(bool(labels))
    return None


def _sample_records(data: dict[str, Any]) -> list[dict[str, Any]]:
    rows = data.get("results", [])
    return [x for x in rows if isinstance(x, dict)] if isinstance(rows, list) else []


def _metrics_from_pairs(pairs: list[tuple[int, int]]) -> dict[str, Any]:
    tp = sum(g == 1 and p == 1 for g, p in pairs)
    tn = sum(g == 0 and p == 0 for g, p in pairs)
    fp = sum(g == 0 and p == 1 for g, p in pairs)
    fn = sum(g == 1 and p == 0 for g, p in pairs)
    div = lambda a, b: a / b if b else 0.0
    precision_pos, recall_pos = div(tp, tp + fp), div(tp, tp + fn)
    precision_neg, recall_neg = div(tn, tn + fn), div(tn, tn + fp)
    f1_pos = div(2 * precision_pos * recall_pos, precision_pos + recall_pos)
    f1_neg = div(2 * precision_neg * recall_neg, precision_neg + recall_neg)
    n = len(pairs)
    return {
        "n_valid": n, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": div(tp + tn, n), "macro_f1": (f1_neg + f1_pos) / 2,
        "f1_negative": f1_neg, "f1_positive": f1_pos,
        "precision_positive": precision_pos, "recall_positive": recall_pos,
        "precision_negative": precision_neg, "recall_negative": recall_neg,
        "specificity": recall_neg, "balanced_accuracy": (recall_pos + recall_neg) / 2,
    }


def _selected_count(data: dict[str, Any], samples: list[dict[str, Any]]) -> int:
    selection = data.get("selection", {})
    n = selection.get("n_total") if isinstance(selection, dict) else None
    try:
        return int(n) if n is not None else len(samples)
    except (TypeError, ValueError):
        return len(samples)


def _runtime_summary(samples: list[dict[str, Any]], data: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    runtimes = [x.get("runtime", {}) for x in samples if isinstance(x.get("runtime"), dict)]
    def total(key: str) -> float:
        return sum(float(r.get(key) or 0) for r in runtimes)
    model_loads = [float(r.get("model_load_time_seconds") or 0) for r in runtimes]
    n = len(samples)
    wall = total("wall_time_seconds")
    gen = total("generation_seconds_this_run")
    calls = sum(int(r.get("llm_calls") or 0) for r in runtimes)
    prompt_tokens = sum(int(r.get("prompt_tokens") or 0) for r in runtimes)
    completion_tokens = sum(int(r.get("completion_tokens") or 0) for r in runtimes)
    cache_hits = sum(int(r.get("cache_hits") or 0) for r in runtimes)
    if not runtimes and data is not None:
        outer = data.get("metrics", {}) if isinstance(data.get("metrics"), dict) else {}
        summary = outer.get("runtime", {}) if isinstance(outer.get("runtime"), dict) else {}
        if summary:
            wall = float(summary.get("total_wall_time_seconds") or 0)
            calls = int(summary.get("total_llm_calls") or 0)
            prompt_tokens = int(summary.get("total_prompt_tokens") or 0)
            completion_tokens = int(summary.get("total_completion_tokens") or 0)
            n = int(summary.get("samples") or len(samples))
            return {"n_samples_with_runtime": n, "wall_time_seconds_sum": wall,
                    "wall_time_minutes_sum": wall / 60, "generation_seconds_sum": 0.0,
                    "model_load_time_seconds": 0.0, "llm_calls": calls,
                    "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                    "cache_hits": 0, "wall_seconds_per_sample": wall / n if n else 0.0,
                    "generation_seconds_per_sample": 0.0, "llm_calls_per_sample": calls / n if n else 0.0}
    return {
        "n_samples_with_runtime": len(runtimes), "wall_time_seconds_sum": wall,
        "wall_time_minutes_sum": wall / 60, "generation_seconds_sum": gen,
        "model_load_time_seconds": max(model_loads, default=0.0),
        "llm_calls": calls, "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens, "cache_hits": cache_hits,
        "wall_seconds_per_sample": wall / n if n else 0.0,
        "generation_seconds_per_sample": gen / n if n else 0.0,
        "llm_calls_per_sample": calls / n if n else 0.0,
    }


def _extract_run(experiment: str, path: Path, data: dict[str, Any]) -> dict[str, Any]:
    samples = _sample_records(data)
    lang = _language(data, path)
    config = _config(data)
    valid_pairs, sample_rows = [], []
    invalid_judgements = 0
    for item in samples:
        gold, pred = _gold_label(item), _as_binary(item.get("prediction"))
        valid_flag = item.get("valid_judgement")
        if valid_flag is False or pred is None:
            invalid_judgements += 1
        if gold is not None and pred is not None and valid_flag is not False:
            valid_pairs.append((gold, pred))
        sample_rows.append({
            "experiment": experiment, "language": lang,
            "selected_row_indices": str(item.get("selected_row_indices", "")), "gold_label": gold,
            "prediction": pred, "valid_judgement": bool(valid_flag) if valid_flag is not None else pred is not None,
            "outcome": ("INVALID" if valid_flag is False or gold is None or pred is None else
                        "TP" if gold == 1 and pred == 1 else "TN" if gold == 0 and pred == 0 else
                        "FP" if gold == 0 and pred == 1 else "FN"),
            "gold_labels": item.get("gold_labels", []), "affirmative_total": item.get("affirmative_total"),
            "negative_total": item.get("negative_total"),
            "judge_margin": (item.get("affirmative_total") - item.get("negative_total")
                             if isinstance(item.get("affirmative_total"), (int, float)) and isinstance(item.get("negative_total"), (int, float)) else None),
            "judge_rationales": " | ".join(
                f"{x.get('dimension', 'dimension')}: {x.get('rationale', '')}"
                for x in item.get("judge_scores", []) if isinstance(x, dict)
            ) if isinstance(item.get("judge_scores"), list) else "",
            "judge_scores": item.get("judge_scores", []), "runtime": item.get("runtime", {}),
        })
    selected = _selected_count(data, samples)
    scores = _metrics_from_pairs(valid_pairs)
    selection = data.get("selection", {}) if isinstance(data.get("selection"), dict) else {}
    def _count_or_none(value: Any) -> Optional[int]:
        try:
            return int(value) if value is not None else None
        except (TypeError, ValueError):
            return None
    scores.update({
        "experiment": experiment, "language": lang, "scope": "Language",
        "n_selected": selected, "n_invalid": max(0, selected - len(valid_pairs)),
        "accuracy_all_selected": (scores["tn"] + scores["tp"]) / selected if selected else 0.0,
        "invalid_judgements_reported": invalid_judgements,
        "coverage": len(valid_pairs) / selected if selected else 0.0,
        "gold_positive_selected": _count_or_none(selection.get("n_positive")),
        "gold_negative_selected": _count_or_none(selection.get("n_negative")),
        "gold_positive_valid": sum(g == 1 for g, _ in valid_pairs),
        "source_file": str(path),
    })
    return {"experiment": experiment, "language": lang, "path": path, "data": data,
            "config": config, "samples": samples, "sample_rows": sample_rows,
            "pairs": valid_pairs, "metrics_row": scores,
            "runtime_row": {"experiment": experiment, "language": lang, **_runtime_summary(samples, data)}}


def discover_experiments(root: str | Path, pattern: str = "*.json") -> list[dict[str, Any]]:
    """Load result JSONs recursively; skip JSON files without a `results` array."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Experiment folder does not exist: {root}")
    runs = []
    for path in sorted(root.rglob(pattern)):
        data = _read_json(path)
        if not data or not isinstance(data.get("results"), list):
            continue
        relative = path.relative_to(root)
        experiment = relative.parts[0] if len(relative.parts) > 1 else root.name
        runs.append(_extract_run(experiment, path, data))
    if not runs:
        raise ValueError(f"No JSON files containing a 'results' list were found under {root}")
    return runs


def _aggregate_rows(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [r["metrics_row"].copy() for r in runs]
    for experiment in sorted({r["experiment"] for r in runs}):
        group = [r for r in runs if r["experiment"] == experiment]
        all_pairs = list(itertools.chain.from_iterable(r["pairs"] for r in group))
        selected = sum(r["metrics_row"]["n_selected"] for r in group)
        pooled = _metrics_from_pairs(all_pairs)
        pooled.update({"experiment": experiment, "language": "ALL", "scope": "Total (pooled)",
                       "n_selected": selected, "n_invalid": max(0, selected - len(all_pairs)),
                       "accuracy_all_selected": (pooled["tn"] + pooled["tp"]) / selected if selected else 0.0,
                       "invalid_judgements_reported": sum(r["metrics_row"]["invalid_judgements_reported"] for r in group),
                       "coverage": len(all_pairs) / selected if selected else 0.0,
                       "gold_positive_selected": sum((r["metrics_row"].get("gold_positive_selected") or 0) for r in group),
                       "gold_negative_selected": sum((r["metrics_row"].get("gold_negative_selected") or 0) for r in group),
                       "gold_positive_valid": sum(g == 1 for g, _ in all_pairs), "source_file": ""})
        rows.append(pooled)
        valid_language_rows = [r["metrics_row"] for r in group if r["pairs"]]
        if valid_language_rows:
            mean = {k: sum(float(r.get(k, 0) or 0) for r in valid_language_rows) / len(valid_language_rows) for k in METRIC_COLUMNS}
            mean.update({"experiment": experiment, "language": "ALL", "scope": "Mean across languages",
                         "n_selected": selected, "n_valid": sum(len(r["pairs"]) for r in group),
                         "n_invalid": max(0, selected - sum(len(r["pairs"]) for r in group)),
                         "accuracy_all_selected": sum(r["metrics_row"]["accuracy_all_selected"] for r in group) / len(group) if group else 0.0,
                         "coverage": len(all_pairs) / selected if selected else 0.0,
                         "tn": None, "fp": None, "fn": None, "tp": None,
                         "gold_positive_selected": None, "gold_negative_selected": None,
                         "gold_positive_valid": None, "source_file": ""})
            rows.append(mean)
    return rows


def _bootstrap_intervals(pairs: list[tuple[int, int]], n_bootstrap: int = 1000, seed: int = 42) -> dict[str, Any]:
    """Percentile 95% intervals for accuracy, macro-F1 and positive-class F1."""
    if not pairs:
        return {"ci_accuracy_low": None, "ci_accuracy_high": None,
                "ci_macro_f1_low": None, "ci_macro_f1_high": None,
                "ci_f1_positive_low": None, "ci_f1_positive_high": None}
    rng = random.Random(seed)
    values = {k: [] for k in ("accuracy", "macro_f1", "f1_positive")}
    for _ in range(n_bootstrap):
        sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        metrics = _metrics_from_pairs(sample)
        for key in values:
            values[key].append(metrics[key])
    output = {}
    for key, vals in values.items():
        low, high = pd.Series(vals).quantile([0.025, 0.975]).tolist()
        output[f"ci_{key}_low"], output[f"ci_{key}_high"] = low, high
    return output


def _uncertainty_table(runs: list[dict[str, Any]], n_bootstrap: int = 1000) -> pd.DataFrame:
    rows = []
    for run in runs:
        rows.append({"experiment": run["experiment"], "language": run["language"],
                     "n_valid": len(run["pairs"]), **_bootstrap_intervals(run["pairs"], n_bootstrap)})
    for experiment in sorted({r["experiment"] for r in runs}):
        group = [r for r in runs if r["experiment"] == experiment]
        pairs = list(itertools.chain.from_iterable(r["pairs"] for r in group))
        rows.append({"experiment": experiment, "language": "ALL", "n_valid": len(pairs),
                     **_bootstrap_intervals(pairs, n_bootstrap)})
    return pd.DataFrame(rows)


def _judge_tables(runs: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dim_values: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    sample_consistency, distribution_records = [], []
    for run in runs:
        for item in run["samples"]:
            values = []
            for score in item.get("judge_scores", []) if isinstance(item.get("judge_scores"), list) else []:
                if not isinstance(score, dict):
                    continue
                a, n = score.get("affirmative"), score.get("negative")
                if not isinstance(a, (int, float)) or not isinstance(n, (int, float)):
                    continue
                dim = str(score.get("dimension", "unknown"))
                record = {"affirmative": float(a), "negative": float(n), "margin": float(a) - float(n),
                          "rationale": score.get("rationale", ""), "score_sum_ok": float(a) + float(n) == 7}
                dim_values.setdefault((run["experiment"], run["language"], dim), []).append(record)
                distribution_records.append({"experiment": run["experiment"], "language": run["language"],
                                             "dimension": dim, "score_split": f"{int(a)}:{int(n)}",
                                             "affirmative": int(a), "negative": int(n)})
                values.append(record)
            if values:
                margins = [x["margin"] for x in values]
                winners = [1 if x > 0 else -1 if x < 0 else 0 for x in margins]
                sample_consistency.append({
                    "experiment": run["experiment"], "language": run["language"],
                    "selected_row_indices": str(item.get("selected_row_indices", "")), "n_dimensions": len(values),
                    "mean_affirmative": sum(x["affirmative"] for x in values) / len(values),
                    "mean_negative": sum(x["negative"] for x in values) / len(values),
                    "mean_margin": sum(margins) / len(margins),
                    "margin_range": max(margins) - min(margins),
                    "dimension_std_margin": pd.Series(margins).std(ddof=0),
                    "all_dimensions_same_winner": len(set(winners)) == 1,
                    "unique_score_splits": len({(x["affirmative"], x["negative"]) for x in values}),
                    "all_dimensions_same_score_split": len({(x["affirmative"], x["negative"]) for x in values}) == 1,
                    "judge_rationales": " | ".join(f"{idx + 1}: {x['rationale']}" for idx, x in enumerate(values)),
                    "affirmative_dimensions": sum(x > 0 for x in margins),
                    "negative_dimensions": sum(x < 0 for x in margins),
                    "tied_dimensions": sum(x == 0 for x in margins),
                    "gold_label": _gold_label(item), "prediction": _as_binary(item.get("prediction")),
                })
    dim_rows = []
    for (experiment, language, dimension), values in sorted(dim_values.items()):
        margins = [x["margin"] for x in values]
        dim_rows.append({"experiment": experiment, "language": language, "dimension": dimension,
                         "n_scores": len(values), "mean_affirmative": sum(x["affirmative"] for x in values) / len(values),
                         "mean_negative": sum(x["negative"] for x in values) / len(values),
                         "mean_margin_A_minus_N": sum(margins) / len(margins),
                         "median_margin": pd.Series(margins).median(), "std_margin": pd.Series(margins).std(ddof=0),
                         "affirmative_win_pct": 100 * sum(x > 0 for x in margins) / len(margins),
                         "negative_win_pct": 100 * sum(x < 0 for x in margins) / len(margins),
                         "tie_pct": 100 * sum(x == 0 for x in margins) / len(margins),
                         "score_sum_valid_pct": 100 * sum(x["score_sum_ok"] for x in values) / len(values)})
    for (experiment, dimension), grouped in _pool_dimension_values(dim_values).items():
        values = list(itertools.chain.from_iterable(grouped.values()))
        margins = [x["margin"] for x in values]
        dim_rows.append({"experiment": experiment, "language": "ALL", "dimension": dimension,
                         "n_scores": len(values), "mean_affirmative": sum(x["affirmative"] for x in values) / len(values),
                         "mean_negative": sum(x["negative"] for x in values) / len(values),
                         "mean_margin_A_minus_N": sum(margins) / len(margins),
                         "median_margin": pd.Series(margins).median(), "std_margin": pd.Series(margins).std(ddof=0),
                         "affirmative_win_pct": 100 * sum(x > 0 for x in margins) / len(margins),
                         "negative_win_pct": 100 * sum(x < 0 for x in margins) / len(margins),
                         "tie_pct": 100 * sum(x == 0 for x in margins) / len(margins),
                         "score_sum_valid_pct": 100 * sum(x["score_sum_ok"] for x in values) / len(values)})
    consistency_rows = []
    if sample_consistency:
        consistency_df = pd.DataFrame(sample_consistency)
        for (experiment, language), group in consistency_df.groupby(["experiment", "language"]):
            consistency_rows.append({"experiment": experiment, "language": language, "n_samples_with_scores": len(group),
                                     "all_dimensions_same_winner_pct": 100 * group["all_dimensions_same_winner"].mean(),
                                     "mean_dimension_std_margin": group["dimension_std_margin"].mean(),
                                     "identical_score_split_all_dimensions_pct": 100 * group["all_dimensions_same_score_split"].mean(),
                                     "mean_unique_score_splits_per_sample": group["unique_score_splits"].mean(),
                                     "mean_absolute_margin": group["mean_margin"].abs().mean(),
                                     "mean_affirmative_score": group["mean_affirmative"].mean(),
                                     "mean_negative_score": group["mean_negative"].mean()})
        for experiment, group in consistency_df.groupby("experiment"):
            consistency_rows.append({"experiment": experiment, "language": "ALL", "n_samples_with_scores": len(group),
                                     "all_dimensions_same_winner_pct": 100 * group["all_dimensions_same_winner"].mean(),
                                     "mean_dimension_std_margin": group["dimension_std_margin"].mean(),
                                     "identical_score_split_all_dimensions_pct": 100 * group["all_dimensions_same_score_split"].mean(),
                                     "mean_unique_score_splits_per_sample": group["unique_score_splits"].mean(),
                                     "mean_absolute_margin": group["mean_margin"].abs().mean(),
                                     "mean_affirmative_score": group["mean_affirmative"].mean(),
                                     "mean_negative_score": group["mean_negative"].mean()})
    distribution_df = pd.DataFrame(distribution_records)
    if not distribution_df.empty:
        distribution_df = (distribution_df.groupby(["experiment", "language", "dimension", "score_split", "affirmative", "negative"])
                           .size().reset_index(name="count"))
        distribution_df["percent_within_dimension"] = 100 * distribution_df["count"] / distribution_df.groupby(["experiment", "language", "dimension"])["count"].transform("sum")
    return pd.DataFrame(dim_rows), pd.DataFrame(consistency_rows), pd.DataFrame(sample_consistency), distribution_df


def _pool_dimension_values(dim_values: dict[tuple[str, str, str], list[dict[str, Any]]]) -> dict[tuple[str, str], dict[str, list[dict[str, Any]]]]:
    pooled: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = {}
    for (experiment, language, dimension), values in dim_values.items():
        pooled.setdefault((experiment, dimension), {})[language] = values
    return pooled


def _technique_recall(runs: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for run in runs:
        counts: dict[str, list[int]] = {}
        for item in run["samples"]:
            pred = _as_binary(item.get("prediction"))
            if pred is None or item.get("valid_judgement") is False:
                continue
            labels = item.get("gold_labels", [])
            if not isinstance(labels, list):
                continue
            for label in labels:
                counts.setdefault(str(label), []).append(pred)
        for label, preds in sorted(counts.items()):
            rows.append({"experiment": run["experiment"], "language": run["language"],
                         "gold_technique": label, "support": len(preds),
                         "binary_detection_recall_for_technique": sum(preds) / len(preds) if preds else 0.0})
    return pd.DataFrame(rows)


def _resource_reports(runs: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    seen = set()
    for run in runs:
        exp_dir = run["path"].parent
        candidates = [exp_dir / f"resources_{run['language']}.json", exp_dir / f"resource_measurements_{run['language']}.json", exp_dir / "resources.json"]
        for path in candidates:
            if path in seen or not path.exists():
                continue
            seen.add(path)
            report = _read_json(path)
            if report:
                resource_language = run["language"] if path.name in {f"resources_{run['language']}.json", f"resource_measurements_{run['language']}.json"} else "ALL"
                row = {"experiment": run["experiment"], "language": resource_language, "resource_file": str(path)}
                row.update({k: v for k, v in report.items() if not isinstance(v, (dict, list))})
                devices = report.get("gpu_devices", [])
                if isinstance(devices, list) and devices:
                    row["gpu_names"] = "; ".join(str(x.get("name", "")) for x in devices)
                    row["gpu_peak_allocated_gb"] = max((x.get("peak_allocated_gb", 0) or 0 for x in devices), default=0)
                    row["gpu_peak_reserved_gb"] = max((x.get("peak_reserved_gb", 0) or 0 for x in devices), default=0)
                    row["gpu_total_vram_gb"] = sum((x.get("total_vram_gb", 0) or 0 for x in devices), 0)
                rows.append(row)
    return pd.DataFrame(rows)


def _config_table(runs: list[dict[str, Any]]) -> pd.DataFrame:
    rows, seen = [], set()
    keys = ["model_name", "load_in_4bit", "max_input_tokens", "max_new_tokens_debate", "max_new_tokens_judge",
            "temperature_debate", "temperature_profile", "temperature_deterministic", "num_agents_per_side",
            "free_debate_rounds", "use_shared_memory", "summarize_before_every_turn", "seed", "task_mode"]
    for run in runs:
        signature = (run["experiment"], run["language"])
        if signature in seen:
            continue
        seen.add(signature)
        row = {"experiment": run["experiment"], "language": run["language"], "config_file": str(run["path"])}
        row.update({k: run["config"].get(k) for k in keys})
        rows.append(row)
    return pd.DataFrame(rows)


def analyze_experiments(root: str | Path) -> dict[str, pd.DataFrame]:
    """Return all comparison tables. Metrics are recalculated from per-sample results."""
    runs = discover_experiments(root)
    main = pd.DataFrame(_aggregate_rows(runs))
    preferred = ["experiment", "scope", "language", "n_selected", "n_valid", "n_invalid", "coverage", "accuracy_all_selected", *METRIC_COLUMNS,
                 "tn", "fp", "fn", "tp", "gold_positive_selected", "gold_negative_selected", "gold_positive_valid"]
    main = main[[c for c in preferred if c in main.columns] + [c for c in main.columns if c not in preferred]]
    judge_dims, judge_consistency, judge_samples, judge_distribution = _judge_tables(runs)
    errors = pd.DataFrame([x for r in runs for x in r["sample_rows"]])
    if not errors.empty:
        errors = errors[errors["outcome"].isin(["FP", "FN", "INVALID"])].drop(columns=["judge_scores", "runtime"], errors="ignore")
    runtime = pd.DataFrame([r["runtime_row"] for r in runs])
    resources = _resource_reports(runs)
    return {
        "main_metrics": main, "judge_by_dimension": judge_dims,
        "judge_consistency": judge_consistency, "judge_by_sample": judge_samples,
        "judge_score_distribution": judge_distribution,
        "runtime": runtime, "resources": resources, "errors": errors,
        "confidence_intervals": _uncertainty_table(runs),
        "technique_recall": _technique_recall(runs),
        "config": _config_table(runs),
    }


def export_report(tables: dict[str, pd.DataFrame], output_dir: str | Path, excel_name: str = "d2d_experiment_comparison.xlsx") -> Path:
    """Write one Excel workbook plus one CSV per table."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    excel_path = out / excel_name
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        for name, frame in tables.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False)
    for name, frame in tables.items():
        frame.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    return excel_path


def start_resource_monitoring(sample_interval_seconds: float = 0.25) -> dict[str, Any]:
    """Start resource measurement immediately before model loading/evaluation."""
    state: dict[str, Any] = {
        "started_at": datetime.now(timezone.utc).isoformat(), "start_clock": time.perf_counter(),
        "sample_interval_seconds": sample_interval_seconds, "peak_rss_bytes": 0,
        "rss_start_bytes": None, "stop_event": threading.Event(), "thread": None,
    }
    state["hardware"] = {"platform": platform.platform(), "python": platform.python_version(),
                         "cpu": platform.processor() or platform.machine(), "logical_cpu_count": os.cpu_count()}
    try:
        import psutil
        process = psutil.Process(os.getpid())
        state["process"] = process
        state["rss_start_bytes"] = process.memory_info().rss
        state["peak_rss_bytes"] = state["rss_start_bytes"]
        state["hardware"]["system_ram_gb"] = round(psutil.virtual_memory().total / (1024 ** 3), 2)
        def sample_rss() -> None:
            while not state["stop_event"].wait(sample_interval_seconds):
                try:
                    state["peak_rss_bytes"] = max(state["peak_rss_bytes"], process.memory_info().rss)
                except Exception:
                    pass
        thread = threading.Thread(target=sample_rss, daemon=True)
        state["thread"] = thread
        thread.start()
    except Exception:
        state["hardware"]["psutil_available"] = False
    try:
        import torch
        state["hardware"]["torch_version"] = torch.__version__
        state["hardware"]["cuda_available"] = torch.cuda.is_available()
        state["hardware"]["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            state["hardware"]["gpu_devices"] = []
            for i in range(torch.cuda.device_count()):
                torch.cuda.synchronize(i)
                torch.cuda.reset_peak_memory_stats(i)
                props = torch.cuda.get_device_properties(i)
                state["hardware"]["gpu_devices"].append({"index": i, "name": props.name,
                    "total_vram_gb": round(props.total_memory / (1024 ** 3), 3)})
    except Exception as exc:
        state["hardware"]["torch_error"] = str(exc)
    return state


def finish_resource_monitoring(state: dict[str, Any], output_path: str | Path) -> dict[str, Any]:
    """Stop measurement and save elapsed time, CPU RSS and peak per-GPU memory."""
    state["stop_event"].set()
    thread = state.get("thread")
    if thread is not None:
        thread.join(timeout=2)
    elapsed = time.perf_counter() - state["start_clock"]
    report: dict[str, Any] = {"started_at": state["started_at"],
        "finished_at": datetime.now(timezone.utc).isoformat(), "measured_wall_time_seconds": round(elapsed, 3),
        "sample_interval_seconds": state["sample_interval_seconds"], **state["hardware"]}
    process = state.get("process")
    if process is not None:
        try:
            rss_end = process.memory_info().rss
            report["rss_start_gb"] = round(state["rss_start_bytes"] / (1024 ** 3), 3)
            report["rss_end_gb"] = round(rss_end / (1024 ** 3), 3)
            report["peak_rss_sampled_gb"] = round(max(state["peak_rss_bytes"], rss_end) / (1024 ** 3), 3)
        except Exception:
            pass
    try:
        import torch
        if torch.cuda.is_available():
            devices = []
            for i in range(torch.cuda.device_count()):
                torch.cuda.synchronize(i)
                props = torch.cuda.get_device_properties(i)
                devices.append({"index": i, "name": props.name,
                    "total_vram_gb": round(props.total_memory / (1024 ** 3), 3),
                    "peak_allocated_gb": round(torch.cuda.max_memory_allocated(i) / (1024 ** 3), 3),
                    "peak_reserved_gb": round(torch.cuda.max_memory_reserved(i) / (1024 ** 3), 3)})
            report["gpu_devices"] = devices
    except Exception as exc:
        report["gpu_memory_error"] = str(exc)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Compare multilingual D2D experiment JSON results.")
    parser.add_argument("experiments_root", help="Folder containing one subfolder per experiment")
    parser.add_argument("--output", default="d2d_analysis", help="Folder for Excel/CSV reports")
    args = parser.parse_args()
    tables = analyze_experiments(args.experiments_root)
    path = export_report(tables, args.output)
    print(f"Saved report: {path}")
    print(tables["main_metrics"].to_string(index=False))
