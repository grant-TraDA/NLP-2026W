"""
Experiment registry: one place with the names and result paths used by the analysis notebooks in notebooks/.

Changing the results folder = changing one line (RESULTS_DIR) or setting the SLAVIC_RESULTS environment variable.
Description of the experiments: notebooks/README.md.
"""
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(os.environ.get("SLAVIC_RESULTS", PROJECT_DIR / "results"))
DATA_DIR = Path(os.environ.get("SLAVIC_DATA", PROJECT_DIR / "data"))

# Approach name -> evaluations.csv file, run directory or directory with seed_*
EXPERIMENTS = {
    # ST1: detection (4 pipelines) + the always-positive reference (predicts 1 for every sentence; written by
    # calculate_f1.py from the gold labels -- shown with every ST1 result)
    "st1": {
        "Always positive": RESULTS_DIR / "st1_always_positive",
        "TF-IDF": RESULTS_DIR / "detection_tfidf",
        "XLM-R feat": RESULTS_DIR / "detection_xlm_features",
        "FT V1": RESULTS_DIR / "detection_xlm_finetune",
        "FT V2": RESULTS_DIR / "detection_xlm_finetune_v2",
    },
    # ST2: classification (5 pipelines; V1 in two threshold variants)
    "st2": {
        # all 25 techniques for every sentence (score without learning); written by evaluate_fixed_threshold.py
        "All labels": RESULTS_DIR / "st2_all_labels",
        "TF-IDF": RESULTS_DIR / "classification_tfidf",
        "XLM-R feat": RESULTS_DIR / "classification_xlm_features",
        "FT V1 (th=0.3)": RESULTS_DIR / "classification_xlm_finetune" / "evaluations.csv",
        "FT V1 (tuned th)": RESULTS_DIR / "classification_xlm_finetune" / "evaluation_adjusted_th.csv",
        "FT V2 BCE": RESULTS_DIR / "classification_xlm_finetune_v2_bce",
        "FT V2 ASL": RESULTS_DIR / "classification_xlm_finetune_v2_asl",
    },
}

# E2 / T2: fixed threshold 0.3 vs per-label thresholds tuned on valid, for V1 and V2 (separate from "st2" so the
# main ST2 tables keep one entry per model). V2 at 0.3 = evaluations_th03.csv from evaluate_fixed_threshold.py.
THRESHOLDS = {
    "FT V1 (th=0.3)": RESULTS_DIR / "classification_xlm_finetune" / "evaluations.csv",
    "FT V1 (tuned th)": RESULTS_DIR / "classification_xlm_finetune" / "evaluation_adjusted_th.csv",
    "FT V2 BCE (th=0.3)": RESULTS_DIR / "classification_xlm_finetune_v2_bce" / "evaluations_th03.csv",
    "FT V2 BCE (tuned th)": RESULTS_DIR / "classification_xlm_finetune_v2_bce" / "evaluations.csv",
    "FT V2 ASL (th=0.3)": RESULTS_DIR / "classification_xlm_finetune_v2_asl" / "evaluations_th03.csv",
    "FT V2 ASL (tuned th)": RESULTS_DIR / "classification_xlm_finetune_v2_asl" / "evaluations.csv",
}

# ST1 decision rules: V1 (separate folders in results/) and V2 (run_st1_v2.sh)
ST1_RULES = {
    "V1": RESULTS_DIR,  # st1_rules_xlm_finetune/, st1_selective_or_.../, st1_prob_blending_.../
    "V2 BCE": RESULTS_DIR / "st1_v2_bce",  # seed_*/{rules,selective_or,prob_blending}/
    "V2 ASL": RESULTS_DIR / "st1_v2_asl",
}

# Directories with runtime_metrics.csv / learned_thresholds.csv / training_history.csv
RUN_DIRS = {
    "st1": {
        "TF-IDF": RESULTS_DIR / "detection_tfidf",
        "XLM-R feat": RESULTS_DIR / "detection_xlm_features",
        "FT V1": RESULTS_DIR / "detection_xlm_finetune",
        "FT V2": RESULTS_DIR / "detection_xlm_finetune_v2",
    },
    "st2": {
        "TF-IDF": RESULTS_DIR / "classification_tfidf",
        "XLM-R feat": RESULTS_DIR / "classification_xlm_features",
        "FT V1": RESULTS_DIR / "classification_xlm_finetune",
        "FT V2 BCE": RESULTS_DIR / "classification_xlm_finetune_v2_bce",
        "FT V2 ASL": RESULTS_DIR / "classification_xlm_finetune_v2_asl",
    },
}

# Consecutive fix steps ("ladder") and reference levels
LADDER = {
    "st1": {"steps": ["FT V1", "FT V2"], "references": ["Always positive", "TF-IDF", "XLM-R feat"]},
    "st2": {"steps": ["FT V1 (th=0.3)", "FT V1 (tuned th)", "FT V2 BCE", "FT V2 ASL"],
            "references": ["All labels", "TF-IDF", "XLM-R feat"]},
}


def _exists(path) -> bool:
    """Existing path, or a file (e.g. classification_xlm_finetune/evaluations.csv) that now lives in seed_* folders."""
    path = Path(path)
    if path.exists():
        return True
    return bool(path.suffix) and any((d / path.name).exists() for d in path.parent.glob("seed_*") if d.is_dir())


def available(mapping: dict, verbose: bool = True) -> dict:
    """Returns only the entries whose paths exist (e.g. V2 before it has been run on the cluster)."""
    out = {}
    for name, path in mapping.items():
        if _exists(path):
            out[name] = path
        elif verbose:
            print(f"[no results] {name}: {path}")
    return out
