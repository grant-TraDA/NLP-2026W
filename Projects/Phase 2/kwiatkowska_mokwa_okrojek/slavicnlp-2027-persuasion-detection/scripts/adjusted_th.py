import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

CURRENT_DIR = Path(__file__).resolve().parent
ROOT_DIR = CURRENT_DIR.parent
sys.path.extend([str(ROOT_DIR), str(CURRENT_DIR)])

from baseline import (
    get_all_classes,
    prepare_multiclassification_data,
    create_evaluation
)
from xlm_classifier import TextClassificationDataset, set_seed


def predict_probs_from_saved_model(model_dir: Path, texts, batch_size=32, max_length=160, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()

    dataset = TextClassificationDataset(texts, None, tokenizer, max_length=max_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_probs = []
    with torch.inference_mode():
        for batch in loader:
            inputs = {k: v.to(device) for k, v in batch.items()}
            logits = model(**inputs).logits
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)

    model.to("cpu")
    del model, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return np.vstack(all_probs)


def find_per_label_thresholds(
        y_true: np.ndarray,
        y_probs: np.ndarray,
        classes: list,
        min_positives: int = 5,
        fallback_threshold: float = 0.3,
        tune_global_fallback: bool = False
):
    num_classes = y_true.shape[1]
    grid = np.arange(0.05, 0.96, 0.01)

    if tune_global_fallback:
        best_global_f1 = -1.0
        for th in grid:
            preds = (y_probs >= th).astype(int)
            score = f1_score(y_true, preds, average="macro", zero_division=0.0)
            if score > best_global_f1:
                best_global_f1 = score
                fallback_threshold = round(float(th), 4)

    thresholds = np.full(num_classes, fallback_threshold, dtype=float)
    stats = []

    for c in range(num_classes):
        pos_count = int(y_true[:, c].sum())
        if pos_count < min_positives:
            method = f"fallback_global ({fallback_threshold})"
            best_th = fallback_threshold
            best_f1 = f1_score(y_true[:, c], (y_probs[:, c] >= best_th).astype(int), zero_division=0.0)
        else:
            method = "per_label_tuned"
            best_f1 = -1.0
            best_th = fallback_threshold
            for th in grid:
                preds_c = (y_probs[:, c] >= th).astype(int)
                score = f1_score(y_true[:, c], preds_c, zero_division=0.0)
                if score > best_f1 or (np.isclose(score, best_f1) and abs(th - 0.3) < abs(best_th - 0.3)):
                    best_f1 = score
                    best_th = round(float(th), 4)

        thresholds[c] = best_th
        stats.append({
            "Class": classes[c],
            "Val_Positives": pos_count,
            "Method": method,
            "Threshold": best_th,
            "Val_Class_F1": round(float(best_f1), 4)
        })

    return thresholds, pd.DataFrame(stats)


def run_threshold_adjustment(
        results_dir: Path,
        data_dir: Path,
        languages: list,
        task_languages: list,
        joint_configs: list,
        min_positives: int = 5,
        fallback_threshold: float = 0.3,
        tune_global_fallback: bool = False,
        seed: int = 42
):
    set_seed(seed)
    models_dir = results_dir / "models"
    if not models_dir.exists():
        raise FileNotFoundError(f"Directory with models was not found: {models_dir}")

    global_classes = get_all_classes(languages, data_dir=str(data_dir))
    task_str = ", ".join(task_languages)

    datasets = {}
    for lang in languages:
        datasets[lang] = prepare_multiclassification_data(
            str(data_dir / lang), lang, global_classes=global_classes
        )

    evaluations = pd.DataFrame()
    all_threshold_logs = []

    def record_eval(df_new):
        nonlocal evaluations
        evaluations = pd.concat([evaluations, df_new], ignore_index=True)

    pooled_task = {"y_valid": [], "y_pred_valid": [], "y_test": [], "y_pred_test": []}

    for train_lang in languages:
        model_path = models_dir / f"mono_{train_lang}"
        if not model_path.exists():
            print(f"[SKIPPED] No model: {model_path}")
            continue

        print(f"\n---> Model: mono_{train_lang} (threshold tuning on valid: {train_lang})")

        probs_valid_by_lang = {}
        probs_test_by_lang = {}
        for lang in languages:
            _, _, X_v, _, X_te, _, _ = datasets[lang]
            probs_valid_by_lang[lang] = predict_probs_from_saved_model(model_path, X_v)
            probs_test_by_lang[lang] = predict_probs_from_saved_model(model_path, X_te)

        y_val_train_lang = datasets[train_lang][3]
        p_val_train_lang = probs_valid_by_lang[train_lang]

        thresholds, df_th_stats = find_per_label_thresholds(
            y_true=y_val_train_lang,
            y_probs=p_val_train_lang,
            classes=global_classes,
            min_positives=min_positives,
            fallback_threshold=fallback_threshold,
            tune_global_fallback=tune_global_fallback
        )
        df_th_stats.insert(0, "Val_Pool_Langs", train_lang)
        df_th_stats.insert(0, "Model", f"mono_{train_lang}")
        all_threshold_logs.append(df_th_stats)

        _, _, _, y_valid_in, _, y_test_in, _ = datasets[train_lang]
        y_pred_valid_in = (probs_valid_by_lang[train_lang] >= thresholds).astype(int)
        y_pred_test_in = (probs_test_by_lang[train_lang] >= thresholds).astype(int)

        record_eval(create_evaluation(
            y_valid_in, y_pred_valid_in, y_test_in, y_pred_test_in,
            f"{train_lang} -> {train_lang}", global_classes
        ))

        if train_lang in task_languages:
            pooled_task["y_valid"].append(y_valid_in)
            pooled_task["y_pred_valid"].append(y_pred_valid_in)
            pooled_task["y_test"].append(y_test_in)
            pooled_task["y_pred_test"].append(y_pred_test_in)

        cross_pooled_task = {"y_valid": [], "y_pred_valid": [], "y_test": [], "y_pred_test": []}
        for eval_lang in languages:
            if train_lang == eval_lang:
                continue
            _, _, _, y_valid_ev, _, y_test_ev, _ = datasets[eval_lang]
            y_pred_v_cross = (probs_valid_by_lang[eval_lang] >= thresholds).astype(int)
            y_pred_t_cross = (probs_test_by_lang[eval_lang] >= thresholds).astype(int)

            record_eval(create_evaluation(
                y_valid_ev, y_pred_v_cross, y_test_ev, y_pred_t_cross,
                f"Model {train_lang} -> {eval_lang}", global_classes
            ))

            if eval_lang in task_languages:
                cross_pooled_task["y_valid"].append(y_valid_ev)
                cross_pooled_task["y_pred_valid"].append(y_pred_v_cross)
                cross_pooled_task["y_test"].append(y_test_ev)
                cross_pooled_task["y_pred_test"].append(y_pred_t_cross)

        eval_task_langs = [l for l in task_languages if l != train_lang]
        if eval_task_langs:
            record_eval(create_evaluation(
                np.vstack(cross_pooled_task["y_valid"]), np.vstack(cross_pooled_task["y_pred_valid"]),
                np.vstack(cross_pooled_task["y_test"]), np.vstack(cross_pooled_task["y_pred_test"]),
                f"Model {train_lang} -> Task ({', '.join(eval_task_langs)})", global_classes
            ))

    if pooled_task["y_valid"]:
        record_eval(create_evaluation(
            np.vstack(pooled_task["y_valid"]), np.vstack(pooled_task["y_pred_valid"]),
            np.vstack(pooled_task["y_test"]), np.vstack(pooled_task["y_pred_test"]),
            f"Independent Models ({'/'.join(task_languages)}) -> Pooled ({task_str})", global_classes
        ))

    for cfg in joint_configs:
        cfg_str = ", ".join(cfg)
        cfg_slug = "_".join(cfg)
        model_path = models_dir / f"joint_{cfg_slug}"

        if not model_path.exists():
            print(f"[SKIPPED] No model: {model_path}")
            continue

        print(f"\n---> Model: joint_{cfg_slug} (hreshold tuning on pooled valid: {cfg_str})")

        probs_valid_by_lang = {}
        probs_test_by_lang = {}
        for lang in languages:
            _, _, X_v, _, X_te, _, _ = datasets[lang]
            probs_valid_by_lang[lang] = predict_probs_from_saved_model(model_path, X_v)
            probs_test_by_lang[lang] = predict_probs_from_saved_model(model_path, X_te)

        y_val_pool = np.vstack([datasets[l][3] for l in cfg])
        p_val_pool = np.vstack([probs_valid_by_lang[l] for l in cfg])

        thresholds, df_th_stats = find_per_label_thresholds(
            y_true=y_val_pool,
            y_probs=p_val_pool,
            classes=global_classes,
            min_positives=min_positives,
            fallback_threshold=fallback_threshold,
            tune_global_fallback=tune_global_fallback
        )
        df_th_stats.insert(0, "Val_Pool_Langs", cfg_str)
        df_th_stats.insert(0, "Model", f"joint_{cfg_slug}")
        all_threshold_logs.append(df_th_stats)

        y_v_t = np.vstack([datasets[l][3] for l in task_languages])
        y_te_t = np.vstack([datasets[l][5] for l in task_languages])
        y_pv_task = (np.vstack([probs_valid_by_lang[l] for l in task_languages]) >= thresholds).astype(int)
        y_pt_task = (np.vstack([probs_test_by_lang[l] for l in task_languages]) >= thresholds).astype(int)

        record_eval(create_evaluation(
            y_v_t, y_pv_task, y_te_t, y_pt_task,
            f"Joint Model ({cfg_str}) -> ({task_str})", global_classes
        ))

        for lang in languages:
            _, _, _, y_v, _, y_t, _ = datasets[lang]
            y_pv = (probs_valid_by_lang[lang] >= thresholds).astype(int)
            y_pt = (probs_test_by_lang[lang] >= thresholds).astype(int)
            record_eval(create_evaluation(
                y_v, y_pv, y_t, y_pt,
                f"Joint Model ({cfg_str}) -> {lang}", global_classes
            ))

    out_eval_file = results_dir / "evaluation_adjusted_th.csv"
    out_th_file = results_dir / "learned_thresholds.csv"

    evaluations.to_csv(out_eval_file, index=False)
    pd.concat(all_threshold_logs, ignore_index=True).to_csv(out_th_file, index=False)

    print(f"\n[Success] Evaluation saved after threshold tuning: {out_eval_file}")
    print(f"[Success] Saved tuned thresholds: {out_th_file}")
    return evaluations


if __name__ == "__main__":
    langs = ["AR", "BG", "EN", "PL", "RU"]
    task_langs = ["BG", "PL", "RU"]

    joint_configs = [
        ["BG", "PL", "RU"],
        ["BG", "EN", "PL", "RU"],
        ["AR", "BG", "PL", "RU"],
        ["AR", "BG", "EN", "PL", "RU"],
    ]

    # Defaults = the settings behind the original V1 "tuned th" results (learned_thresholds.csv with
    # Method = per_label_tuned / fallback_global (0.3)). --results_dir points at one seed folder of a V1 run.
    import argparse

    parser = argparse.ArgumentParser(description="V1 ST2: per-label thresholds tuned on valid (saved models)")
    parser.add_argument("--results_dir", default=str(ROOT_DIR / "results" / "classification_xlm_finetune"),
                        help="run folder that contains models/ (e.g. ../results/classification_xlm_finetune/seed_42)")
    parser.add_argument("--data_dir", default=str(ROOT_DIR / "data"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_threshold_adjustment(
        results_dir=Path(args.results_dir),
        data_dir=Path(args.data_dir),
        languages=langs,
        task_languages=task_langs,
        joint_configs=joint_configs,
        min_positives=5,
        fallback_threshold=0.3,
        tune_global_fallback=False,
        seed=args.seed
    )
