#!/usr/bin/env python3

import argparse
import ast
import gc
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.xlm_classifier import XLMFineTunedClassifier, XLMFineTunedClassifierV2, set_seed


def free_memory(*objs):
    for obj in objs:
        if obj is None:
            continue
        if hasattr(obj, "cleanup") and callable(obj.cleanup):
            obj.cleanup()
        elif hasattr(obj, "model") and hasattr(obj.model, "to"):
            obj.model.to("cpu")
            del obj.model
        del obj

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def load_xlm_finetuned(model_path: Path, multilabel: bool, device: str, seed: int) -> XLMFineTunedClassifier:
    if not model_path.exists():
        raise FileNotFoundError(f"The directory was not found for model: {model_path}")

    if (model_path / "v2_meta.json").exists():
        return XLMFineTunedClassifierV2.load(model_path, device=device)

    if hasattr(XLMFineTunedClassifier, "load") and callable(getattr(XLMFineTunedClassifier, "load")):
        return XLMFineTunedClassifier.load(model_path, multilabel=multilabel, device=device)

    clf = XLMFineTunedClassifier(
        model_name=str(model_path),
        multilabel=multilabel,
        device=device,
        seed=seed,
    )
    clf.tokenizer = AutoTokenizer.from_pretrained(model_path)
    clf.model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
    clf.model.eval()
    return clf


def load_model_artifact(
        model_path: Path,
        model_type: str,
        multilabel: bool,
        device: str,
        seed: int,
        shared_xlm_vectorizer=None,
):
    if model_type == "xlm_finetune":
        return load_xlm_finetuned(model_path, multilabel=multilabel, device=device, seed=seed)

    if model_type in ("tfidf", "xlm_features"):
        joblib_file = Path(f"{model_path}.joblib")
        if not joblib_file.exists():
            raise FileNotFoundError(f"The file was not found for model joblib: {joblib_file}")
        pipeline = joblib.load(joblib_file)

        if model_type == "xlm_features" and shared_xlm_vectorizer is not None:
            if hasattr(pipeline, "named_steps") and "xlm_features" in pipeline.named_steps:
                old_vec = pipeline.named_steps["xlm_features"]
                pipeline.named_steps["xlm_features"] = shared_xlm_vectorizer
                free_memory(old_vec)
        return pipeline

    raise ValueError(f"Unsupported --model_type: {model_type}")


def get_max_cls_prob(cls_model, X) -> np.ndarray:
    if hasattr(cls_model, "predict_proba") and callable(cls_model.predict_proba):
        probs = cls_model.predict_proba(X)
    elif hasattr(cls_model, "_predict_probs") and callable(cls_model._predict_probs):
        probs = cls_model._predict_probs(X)
    else:
        raise AttributeError(f"Model {type(cls_model).__name__} doesn't have method predict_proba or _predict_probs.")

    probs = np.asarray(probs)
    if probs.ndim == 1:
        return probs.ravel()
    return probs.max(axis=1)


def load_data(path: Path, language=None) -> pd.DataFrame:
    frames = []
    for split in ["train", "valid", "test"]:
        file_path = path / f"{split}.csv"
        part = pd.read_csv(file_path)
        part["split"] = split
        if language is not None:
            part["language"] = language
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def prepare_detection_data(data_path: Path, language: str):
    df = load_data(data_path, language=language)
    df["techniques"] = df["techniques"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
    df["content"] = df["content"].fillna("")
    df["label_binary"] = df["techniques"].apply(lambda x: 1 if len(x) > 0 else 0)

    valid_df = df[df["split"] == "valid"]
    test_df = df[df["split"] == "test"]

    return (
        valid_df["content"].tolist(),
        valid_df["label_binary"].to_numpy(dtype=int),
        test_df["content"].tolist(),
        test_df["label_binary"].to_numpy(dtype=int),
    )


def tune_tau_high_on_validation(
        y_val_true: np.ndarray,
        y_val_det: np.ndarray,
        val_max_cls_prob: np.ndarray,
        tau_min: float = 0.30,
        tau_max: float = 0.98,
        tau_step: float = 0.02,
        select_metric: str = "macro",
) -> tuple[float, float, float, int]:
    average = "binary" if select_metric == "positive" else "macro"
    base_val_f1 = f1_score(y_val_true, y_val_det, average=average, zero_division=0.0)
    best_tau = 1.01
    best_val_f1 = base_val_f1

    grid = np.arange(tau_max, tau_min - 1e-9, -tau_step)
    for tau in grid:
        tau_val = round(float(tau), 4)
        y_cand = np.logical_or(y_val_det, val_max_cls_prob >= tau_val).astype(int)
        score = f1_score(y_val_true, y_cand, average=average, zero_division=0.0)
        if score > best_val_f1 + 1e-6:
            best_val_f1 = score
            best_tau = tau_val

    y_best_val = np.logical_or(y_val_det, val_max_cls_prob >= best_tau).astype(int)
    added_pos = int(np.sum((y_best_val == 1) & (y_val_det == 0)))
    return best_tau, round(base_val_f1, 4), round(best_val_f1, 4), added_pos


def apply_selective_or(y_det: np.ndarray, max_cls_prob: np.ndarray, tau_high: float) -> np.ndarray:
    return np.logical_or(y_det, max_cls_prob >= tau_high).astype(int)


def create_evaluation(y_valid, y_pred_valid, y_test, y_pred_test, language) -> pd.DataFrame:
    records = []
    for set_name, y_t, y_p in [("Validation", y_valid, y_pred_valid), ("Test", y_test, y_pred_test)]:
        records.extend([
            {
                "Language": language,
                "Set": set_name,
                "Target": "Overall",
                "Metric": "Macro-F1",
                "Value": round(f1_score(y_t, y_p, average="macro", zero_division=0.0), 4),
            },
            {
                "Language": language,
                "Set": set_name,
                "Target": "Overall",
                "Metric": "Micro-F1",
                "Value": round(f1_score(y_t, y_p, average="micro", zero_division=0.0), 4),
            },
            {
                "Language": language,
                "Set": set_name,
                "Target": "Overall",
                "Metric": "Exact Match Ratio",
                "Value": round(accuracy_score(y_t, y_p), 4),
            },
            {
                "Language": language,
                "Set": set_name,
                "Target": "Overall",
                "Metric": "Precision (1)",
                "Value": round(precision_score(y_t, y_p, zero_division=0.0), 4),
            },
            {
                "Language": language,
                "Set": set_name,
                "Target": "Overall",
                "Metric": "Recall (1)",
                "Value": round(recall_score(y_t, y_p, zero_division=0.0), 4),
            },
            {
                # official ST1 metric: F1 of the positive class only
                "Language": language,
                "Set": set_name,
                "Target": "Overall",
                "Metric": "Positive-F1",
                "Value": round(f1_score(y_t, y_p, average="binary", pos_label=1, zero_division=0.0), 4),
            },
            {
                # F1 of the negative class (full ST1 table)
                "Language": language,
                "Set": set_name,
                "Target": "Overall",
                "Metric": "F1 (0)",
                "Value": round(f1_score(y_t, y_p, average="binary", pos_label=0, zero_division=0.0), 4),
            },
        ])
    return pd.DataFrame(records)


def parse_joint_configs(raw_configs: list[str] | None) -> list[list[str]]:
    if not raw_configs:
        return [
            ["BG", "PL", "RU"],
            ["BG", "EN", "PL", "RU"],
            ["AR", "BG", "PL", "RU"],
            ["AR", "BG", "EN", "PL", "RU"],
        ]
    parsed = []
    for item in raw_configs:
        langs = [tok.strip() for tok in item.replace("_", ",").split(",") if tok.strip()]
        if langs:
            parsed.append(langs)
    return parsed


def run_evaluation(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    det_models_dir = Path(args.det_models_dir) if args.det_models_dir else None
    cls_models_dir = Path(args.cls_models_dir)
    output_dir = Path(args.output_dir)
    data_dir = Path(args.data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    existing_npz = None
    if args.existing_predictions_npz:
        npz_path = Path(args.existing_predictions_npz)
        if not npz_path.exists():
            raise FileNotFoundError(f"predictions_abc.npz file not found: {npz_path}")
        existing_npz = np.load(npz_path)
        print(f"Loaded ready predictions of detector (a) from: {npz_path}")
    elif det_models_dir is None:
        raise ValueError("You must provide --det_models_dir or --existing_predictions_npz.")

    languages = args.languages
    task_languages = args.task_languages
    joint_configs = parse_joint_configs(args.joint_configs)
    task_str = ", ".join(task_languages)

    shared_xlm_vectorizer = None
    if args.model_type == "xlm_features":
        from scripts.xlm_r_wrapper import XLMEmbeddingVectorizer
        shared_xlm_vectorizer = XLMEmbeddingVectorizer(model_name="xlm-roberta-base", batch_size=8, max_length=160)

    datasets = {lang: prepare_detection_data(data_dir / lang, lang) for lang in languages}

    eval_frames = []
    threshold_logs = []
    saved_predictions = {}

    def get_det_preds(npz_key: str, det_model, X_data) -> np.ndarray:
        if existing_npz is not None and npz_key in existing_npz:
            return existing_npz[npz_key].astype(int)
        return np.asarray(det_model.predict(X_data)).ravel().astype(int)

    # =========================================================================
    # PHASE 1: Monolingual Models
    # =========================================================================
    pooled_task = {"y_valid": [], "y_test": [], "val_pred": [], "tst_pred": []}

    for train_lang in languages:
        model_name = f"mono_{train_lang}"
        print(f"\n[Phase 1] Selective OR for model: {model_name}")

        need_det_model = existing_npz is None
        det_model = (
            load_model_artifact(
                det_models_dir / model_name, args.model_type, multilabel=False,
                device=device, seed=args.seed, shared_xlm_vectorizer=shared_xlm_vectorizer
            )
            if need_det_model
            else None
        )
        cls_model = load_model_artifact(
            cls_models_dir / model_name, args.model_type, multilabel=True,
            device=device, seed=args.seed, shared_xlm_vectorizer=shared_xlm_vectorizer
        )

        X_val_in, y_val_in, X_tst_in, y_tst_in = datasets[train_lang]
        y_val_det_in = get_det_preds(f"{model_name}__eval_{train_lang}__valid__a", det_model, X_val_in)
        y_tst_det_in = get_det_preds(f"{model_name}__eval_{train_lang}__test__a", det_model, X_tst_in)

        val_max_p_in = get_max_cls_prob(cls_model, X_val_in)
        tst_max_p_in = get_max_cls_prob(cls_model, X_tst_in)

        tau_high, base_vf1, best_vf1, added_v = tune_tau_high_on_validation(
            y_val_in, y_val_det_in, val_max_p_in,
            tau_min=args.tau_min, tau_max=args.tau_max, tau_step=args.tau_step,
            select_metric=args.select_metric,
        )
        print(
            f"  -> Chosen tau_high={tau_high:.4f} (Val {args.select_metric}-F1: {base_vf1:.4f} -> {best_vf1:.4f}, +{added_v} ones)")

        threshold_logs.append({
            "Model": model_name,
            "Tuning_Set": f"{train_lang} (valid)",
            "Tau_High": tau_high,
            "Select_Metric": args.select_metric,
            "Val_MacroF1_Det_Only": base_vf1,
            "Val_MacroF1_Selective_OR": best_vf1,
            "Val_Added_Positives": added_v,
        })

        y_val_sel_in = apply_selective_or(y_val_det_in, val_max_p_in, tau_high)
        y_tst_sel_in = apply_selective_or(y_tst_det_in, tst_max_p_in, tau_high)

        eval_frames.append(
            create_evaluation(y_val_in, y_val_sel_in, y_tst_in, y_tst_sel_in, f"{train_lang} -> {train_lang}"))
        saved_predictions[f"{model_name}__eval_{train_lang}__valid__sel_or"] = y_val_sel_in.astype(np.uint8)
        saved_predictions[f"{model_name}__eval_{train_lang}__test__sel_or"] = y_tst_sel_in.astype(np.uint8)
        saved_predictions[f"{model_name}__eval_{train_lang}__valid__max_p"] = val_max_p_in.astype(np.float32)
        saved_predictions[f"{model_name}__eval_{train_lang}__test__max_p"] = tst_max_p_in.astype(np.float32)

        if train_lang in task_languages:
            pooled_task["y_valid"].append(y_val_in)
            pooled_task["y_test"].append(y_tst_in)
            pooled_task["val_pred"].append(y_val_sel_in)
            pooled_task["tst_pred"].append(y_tst_sel_in)

        cross_pooled = {"y_valid": [], "y_test": [], "val_pred": [], "tst_pred": []}
        for eval_lang in languages:
            if train_lang == eval_lang:
                continue

            X_val_ev, y_val_ev, X_tst_ev, y_tst_ev = datasets[eval_lang]
            y_val_det_ev = get_det_preds(f"{model_name}__eval_{eval_lang}__valid__a", det_model, X_val_ev)
            y_tst_det_ev = get_det_preds(f"{model_name}__eval_{eval_lang}__test__a", det_model, X_tst_ev)

            val_max_p_ev = get_max_cls_prob(cls_model, X_val_ev)
            tst_max_p_ev = get_max_cls_prob(cls_model, X_tst_ev)

            y_val_sel_ev = apply_selective_or(y_val_det_ev, val_max_p_ev, tau_high)
            y_tst_sel_ev = apply_selective_or(y_tst_det_ev, tst_max_p_ev, tau_high)

            eval_frames.append(
                create_evaluation(y_val_ev, y_val_sel_ev, y_tst_ev, y_tst_sel_ev, f"Model {train_lang} -> {eval_lang}"))
            saved_predictions[f"{model_name}__eval_{eval_lang}__valid__sel_or"] = y_val_sel_ev.astype(np.uint8)
            saved_predictions[f"{model_name}__eval_{eval_lang}__test__sel_or"] = y_tst_sel_ev.astype(np.uint8)

            if eval_lang in task_languages:
                cross_pooled["y_valid"].append(y_val_ev)
                cross_pooled["y_test"].append(y_tst_ev)
                cross_pooled["val_pred"].append(y_val_sel_ev)
                cross_pooled["tst_pred"].append(y_tst_sel_ev)

        eval_task_langs = [l for l in task_languages if l != train_lang]
        if eval_task_langs:
            eval_frames.append(
                create_evaluation(
                    np.concatenate(cross_pooled["y_valid"]),
                    np.concatenate(cross_pooled["val_pred"]),
                    np.concatenate(cross_pooled["y_test"]),
                    np.concatenate(cross_pooled["tst_pred"]),
                    f"Model {train_lang} -> Task ({', '.join(eval_task_langs)})",
                )
            )

        free_memory(det_model, cls_model)

    # =========================================================================
    # PHASE 2: Pooled Independent Models
    # =========================================================================
    eval_frames.append(
        create_evaluation(
            np.concatenate(pooled_task["y_valid"]),
            np.concatenate(pooled_task["val_pred"]),
            np.concatenate(pooled_task["y_test"]),
            np.concatenate(pooled_task["tst_pred"]),
            f"Independent Models ({'/'.join(task_languages)}) -> Pooled ({task_str})",
        )
    )

    # =========================================================================
    # PHASE 3: Joint Models
    # =========================================================================
    X_valid_t = [x for lang in task_languages for x in datasets[lang][0]]
    y_valid_t = np.concatenate([datasets[lang][1] for lang in task_languages])
    X_test_t = [x for lang in task_languages for x in datasets[lang][2]]
    y_test_t = np.concatenate([datasets[lang][3] for lang in task_languages])

    for cfg in joint_configs:
        cfg_str = ", ".join(cfg)
        cfg_slug = "_".join(cfg)
        model_name = f"joint_{cfg_slug}"
        print(f"\n[Phase 3] Selective OR for model joint: {model_name}")

        need_det_model = existing_npz is None
        det_joint = (
            load_model_artifact(
                det_models_dir / model_name, args.model_type, multilabel=False,
                device=device, seed=args.seed, shared_xlm_vectorizer=shared_xlm_vectorizer
            )
            if need_det_model
            else None
        )
        cls_joint = load_model_artifact(
            cls_models_dir / model_name, args.model_type, multilabel=True,
            device=device, seed=args.seed, shared_xlm_vectorizer=shared_xlm_vectorizer
        )

        y_val_det_t = get_det_preds(f"{model_name}__pooled_task__valid__a", det_joint, X_valid_t)
        y_tst_det_t = get_det_preds(f"{model_name}__pooled_task__test__a", det_joint, X_test_t)

        val_max_p_t = get_max_cls_prob(cls_joint, X_valid_t)
        tst_max_p_t = get_max_cls_prob(cls_joint, X_test_t)

        tau_high, base_vf1, best_vf1, added_v = tune_tau_high_on_validation(
            y_valid_t, y_val_det_t, val_max_p_t,
            tau_min=args.tau_min, tau_max=args.tau_max, tau_step=args.tau_step,
            select_metric=args.select_metric,
        )
        print(
            f"  -> Chosen tau_high={tau_high:.4f} (Val {args.select_metric}-F1: {base_vf1:.4f} -> {best_vf1:.4f}, +{added_v} ones)")

        threshold_logs.append({
            "Model": model_name,
            "Tuning_Set": f"Pooled ({task_str}) (valid)",
            "Tau_High": tau_high,
            "Select_Metric": args.select_metric,
            "Val_MacroF1_Det_Only": base_vf1,
            "Val_MacroF1_Selective_OR": best_vf1,
            "Val_Added_Positives": added_v,
        })

        y_val_sel_t = apply_selective_or(y_val_det_t, val_max_p_t, tau_high)
        y_tst_sel_t = apply_selective_or(y_tst_det_t, tst_max_p_t, tau_high)

        eval_frames.append(create_evaluation(y_valid_t, y_val_sel_t, y_test_t, y_tst_sel_t,
                                             f"Joint Model ({cfg_str}) -> ({task_str})"))
        saved_predictions[f"{model_name}__pooled_task__valid__sel_or"] = y_val_sel_t.astype(np.uint8)
        saved_predictions[f"{model_name}__pooled_task__test__sel_or"] = y_tst_sel_t.astype(np.uint8)
        saved_predictions[f"{model_name}__pooled_task__valid__max_p"] = val_max_p_t.astype(np.float32)
        saved_predictions[f"{model_name}__pooled_task__test__max_p"] = tst_max_p_t.astype(np.float32)

        for lang in languages:
            X_v, y_v, X_t, y_t = datasets[lang]
            y_v_det = get_det_preds(f"{model_name}__eval_{lang}__valid__a", det_joint, X_v)
            y_t_det = get_det_preds(f"{model_name}__eval_{lang}__test__a", det_joint, X_t)

            v_max_p = get_max_cls_prob(cls_joint, X_v)
            t_max_p = get_max_cls_prob(cls_joint, X_t)

            y_v_sel = apply_selective_or(y_v_det, v_max_p, tau_high)
            y_t_sel = apply_selective_or(y_t_det, t_max_p, tau_high)

            eval_frames.append(create_evaluation(y_v, y_v_sel, y_t, y_t_sel, f"Joint Model ({cfg_str}) -> {lang}"))
            saved_predictions[f"{model_name}__eval_{lang}__valid__sel_or"] = y_v_sel.astype(np.uint8)
            saved_predictions[f"{model_name}__eval_{lang}__test__sel_or"] = y_t_sel.astype(np.uint8)

        free_memory(det_joint, cls_joint)

    free_memory(shared_xlm_vectorizer)

    df_eval = pd.concat(eval_frames, ignore_index=True)
    df_thresh = pd.DataFrame(threshold_logs)

    df_eval.to_csv(output_dir / "evaluations_selective_or.csv", index=False)
    df_thresh.to_csv(output_dir / "selected_thresholds_or.csv", index=False)
    np.savez_compressed(output_dir / "predictions_selective_or.npz", **saved_predictions)

    print(f"\nCompleted successfully. Files saved to: {output_dir.resolve()}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluation of Selective OR (Idea 3) for ST1.")
    parser.add_argument("--cls_models_dir", type=str, required=True, help="Path to ST2 classification models")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--model_type", type=str, required=True, choices=["tfidf", "xlm_features", "xlm_finetune"])
    parser.add_argument("--det_models_dir", type=str, default=None,
                        help="Path to ST1 detection models (optional if --existing_predictions_npz is provided)")
    parser.add_argument("--existing_predictions_npz", type=str, default=None,
                        help="Path to predictions_abc.npz (speeds up computation 2x)")
    parser.add_argument("--tau_min", type=float, default=0.30,
                        help="Lower bound for tau_high search (default: 0.30)")
    parser.add_argument("--tau_max", type=float, default=0.98,
                        help="Upper bound for tau_high search (default: 0.98)")
    parser.add_argument("--tau_step", type=float, default=0.02,
                        help="Step size for tau_high search (default: 0.02)")
    parser.add_argument("--languages", nargs="+", default=["AR", "BG", "EN", "PL", "RU"])
    parser.add_argument("--task_languages", nargs="+", default=["BG", "PL", "RU"])
    parser.add_argument("--joint_configs", nargs="+", default=None)
    parser.add_argument("--data_dir", type=str, default="../data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--select_metric", choices=["macro", "positive"], default="macro",
                        help="Metric maximised on valid when tuning tau_high: macro = Macro-F1 (default), "
                             "positive = positive-class F1 (official ST1 metric)")
    return parser.parse_args()


if __name__ == "__main__":
    run_evaluation(parse_args())
