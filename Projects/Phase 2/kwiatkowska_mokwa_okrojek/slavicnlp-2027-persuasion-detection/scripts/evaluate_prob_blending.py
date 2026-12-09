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

from scripts.xlm_classifier import XLMFineTunedClassifier, XLMFineTunedClassifierV2, set_seed  # noqa: E402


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
        raise FileNotFoundError(f"Nie znaleziono katalogu modelu XLM: {model_path}")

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
            raise FileNotFoundError(f"Nie znaleziono pliku modelu joblib: {joblib_file}")
        pipeline = joblib.load(joblib_file)

        if model_type == "xlm_features" and shared_xlm_vectorizer is not None:
            if hasattr(pipeline, "named_steps") and "xlm_features" in pipeline.named_steps:
                old_vec = pipeline.named_steps["xlm_features"]
                pipeline.named_steps["xlm_features"] = shared_xlm_vectorizer
                free_memory(old_vec)
        return pipeline

    raise ValueError(f"Nieobsługiwany --model_type: {model_type}")


def get_raw_probabilities(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba") and callable(model.predict_proba):
        probs = model.predict_proba(X)
    elif hasattr(model, "_predict_probs") and callable(model._predict_probs):
        probs = model._predict_probs(X)
    else:
        raise AttributeError(f"Model {type(model).__name__} nie udostępnia predict_proba ani _predict_probs.")
    return np.asarray(probs, dtype=np.float64)


def get_det_positive_prob(det_model, X) -> np.ndarray:
    probs = get_raw_probabilities(det_model, X)
    if probs.ndim == 2:
        # Dla binarnego sklearn Pipeline predict_proba zwraca (N, 2) -> bierzemy kolumnę klasy 1
        return probs[:, 1] if probs.shape[1] == 2 else probs.ravel()
    return probs.ravel()


def get_det_threshold(det_model, default: float = 0.30) -> float:
    th = getattr(det_model, "thresholds_", None)
    return float(np.ravel(th)[0]) if th is not None else default


def get_cls_aggregated_prob(cls_model, X, agg_method: str = "max") -> np.ndarray:
    probs = get_raw_probabilities(cls_model, X)
    if probs.ndim == 1:
        return probs.ravel()

    if agg_method == "max":
        return np.max(probs, axis=1)
    if agg_method == "noisy_or":
        # 1 - prod_k (1 - p_k)
        clipped = np.clip(probs, 0.0, 1.0)
        return 1.0 - np.prod(1.0 - clipped, axis=1)

    raise ValueError(f"Nieznana metoda agregacji: {agg_method}. Użyj 'max' lub 'noisy_or'.")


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


def tune_alpha_tau_on_validation(
        y_val_true: np.ndarray,
        p_val_det: np.ndarray,
        p_val_cls: np.ndarray,
        alpha_step: float = 0.05,
        tau_min: float = 0.10,
        tau_max: float = 0.90,
        tau_step: float = 0.02,
        default_det_tau: float = 0.30,
        select_metric: str = "macro",
) -> tuple[float, float, float, float]:
    average = "binary" if select_metric == "positive" else "macro"
    det_only_val_f1 = f1_score(
        y_val_true, (p_val_det >= default_det_tau).astype(int), average=average, zero_division=0.0
    )

    alphas = np.round(np.arange(0.0, 1.0 + 1e-9, alpha_step), 4)
    taus = np.round(np.arange(tau_min, tau_max + 1e-9, tau_step), 4)

    best_f1 = -1.0
    best_alpha = 1.0
    best_tau = default_det_tau

    y_true_bool = y_val_true.astype(bool)
    pos_total = int(y_true_bool.sum())
    neg_total = len(y_true_bool) - pos_total

    for alpha in alphas:
        p_blend = alpha * p_val_det + (1.0 - alpha) * p_val_cls
        preds = p_blend[None, :] >= taus[:, None]

        tp = np.logical_and(preds, y_true_bool[None, :]).sum(axis=1)
        fp = np.logical_and(preds, ~y_true_bool[None, :]).sum(axis=1)
        fn = pos_total - tp
        tn = neg_total - fp

        f1_pos = np.where((2 * tp + fp + fn) > 0, (2 * tp) / (2 * tp + fp + fn), 0.0)
        f1_neg = np.where((2 * tn + fp + fn) > 0, (2 * tn) / (2 * tn + fp + fn), 0.0)
        macro_f1s = f1_pos if select_metric == "positive" else 0.5 * (f1_pos + f1_neg)

        idx = int(np.argmax(macro_f1s))
        if macro_f1s[idx] > best_f1 + 1e-7:
            best_f1 = float(macro_f1s[idx])
            best_alpha = float(alpha)
            best_tau = float(taus[idx])

    return best_alpha, best_tau, round(det_only_val_f1, 4), round(best_f1, 4)


def predict_blend(p_det: np.ndarray, p_cls: np.ndarray, alpha: float, tau: float) -> tuple[np.ndarray, np.ndarray]:
    p_final = alpha * p_det + (1.0 - alpha) * p_cls
    y_pred = (p_final >= tau).astype(int)
    return y_pred, p_final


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

    det_models_dir = Path(args.det_models_dir)
    cls_models_dir = Path(args.cls_models_dir)
    output_dir = Path(args.output_dir)
    data_dir = Path(args.data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    agg_method = args.agg_method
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
    param_logs = []
    saved_predictions = {}

    def store_probs_and_preds(prefix: str, split: str, p_det, p_cls, p_final, y_pred):
        saved_predictions[f"{prefix}__{split}__p_det"] = p_det.astype(np.float32)
        saved_predictions[f"{prefix}__{split}__p_cls"] = p_cls.astype(np.float32)
        saved_predictions[f"{prefix}__{split}__p_final"] = p_final.astype(np.float32)
        saved_predictions[f"{prefix}__{split}__pred"] = y_pred.astype(np.uint8)

    # =========================================================================
    # PHASE 1: Monolingual Models
    # =========================================================================
    pooled_task = {"y_valid": [], "y_test": [], "val_pred": [], "tst_pred": []}

    for train_lang in languages:
        model_name = f"mono_{train_lang}"
        print(f"\n[Phase 1] Probability Blending ({agg_method}) for: {model_name}")

        det_model = load_model_artifact(
            det_models_dir / model_name, args.model_type, multilabel=False,
            device=device, seed=args.seed, shared_xlm_vectorizer=shared_xlm_vectorizer
        )
        cls_model = load_model_artifact(
            cls_models_dir / model_name, args.model_type, multilabel=True,
            device=device, seed=args.seed, shared_xlm_vectorizer=shared_xlm_vectorizer
        )

        X_val_in, y_val_in, X_tst_in, y_tst_in = datasets[train_lang]
        p_val_det_in = get_det_positive_prob(det_model, X_val_in)
        p_tst_det_in = get_det_positive_prob(det_model, X_tst_in)

        p_val_cls_in = get_cls_aggregated_prob(cls_model, X_val_in, agg_method=agg_method)
        p_tst_cls_in = get_cls_aggregated_prob(cls_model, X_tst_in, agg_method=agg_method)

        alpha, tau, det_vf1, blend_vf1 = tune_alpha_tau_on_validation(
            y_val_in, p_val_det_in, p_val_cls_in,
            alpha_step=args.alpha_step, tau_min=args.tau_min, tau_max=args.tau_max, tau_step=args.tau_step,
            default_det_tau=get_det_threshold(det_model),
            select_metric=args.select_metric,
        )
        print(
            f"  -> Optimal: alpha={alpha:.2f}, tau={tau:.2f} "
            f"(Val {args.select_metric}-F1: det_only={det_vf1:.4f} -> blend={blend_vf1:.4f})"
        )

        param_logs.append({
            "Model": model_name,
            "Agg_Method": agg_method,
            "Tuning_Set": f"{train_lang} (valid)",
            "Alpha_Det": alpha,
            "Beta_Cls": round(1.0 - alpha, 4),
            "Tau": tau,
            "Select_Metric": args.select_metric,
            "Val_MacroF1_Det_Only": det_vf1,
            "Val_MacroF1_Blend": blend_vf1,
        })

        y_val_pred_in, p_val_fin_in = predict_blend(p_val_det_in, p_val_cls_in, alpha, tau)
        y_tst_pred_in, p_tst_fin_in = predict_blend(p_tst_det_in, p_tst_cls_in, alpha, tau)

        eval_frames.append(
            create_evaluation(y_val_in, y_val_pred_in, y_tst_in, y_tst_pred_in, f"{train_lang} -> {train_lang}"))
        store_probs_and_preds(f"{model_name}__eval_{train_lang}", "valid", p_val_det_in, p_val_cls_in, p_val_fin_in,
                              y_val_pred_in)
        store_probs_and_preds(f"{model_name}__eval_{train_lang}", "test", p_tst_det_in, p_tst_cls_in, p_tst_fin_in,
                              y_tst_pred_in)

        if train_lang in task_languages:
            pooled_task["y_valid"].append(y_val_in)
            pooled_task["y_test"].append(y_tst_in)
            pooled_task["val_pred"].append(y_val_pred_in)
            pooled_task["tst_pred"].append(y_tst_pred_in)

        # 2. Cross-lingual (tym samym alpha i tau)
        cross_pooled = {"y_valid": [], "y_test": [], "val_pred": [], "tst_pred": []}
        for eval_lang in languages:
            if train_lang == eval_lang:
                continue

            X_val_ev, y_val_ev, X_tst_ev, y_tst_ev = datasets[eval_lang]
            p_v_det = get_det_positive_prob(det_model, X_val_ev)
            p_t_det = get_det_positive_prob(det_model, X_tst_ev)
            p_v_cls = get_cls_aggregated_prob(cls_model, X_val_ev, agg_method=agg_method)
            p_t_cls = get_cls_aggregated_prob(cls_model, X_tst_ev, agg_method=agg_method)

            y_v_pred, p_v_fin = predict_blend(p_v_det, p_v_cls, alpha, tau)
            y_t_pred, p_t_fin = predict_blend(p_t_det, p_t_cls, alpha, tau)

            eval_frames.append(
                create_evaluation(y_val_ev, y_v_pred, y_tst_ev, y_t_pred, f"Model {train_lang} -> {eval_lang}"))
            store_probs_and_preds(f"{model_name}__eval_{eval_lang}", "valid", p_v_det, p_v_cls, p_v_fin, y_v_pred)
            store_probs_and_preds(f"{model_name}__eval_{eval_lang}", "test", p_t_det, p_t_cls, p_t_fin, y_t_pred)

            if eval_lang in task_languages:
                cross_pooled["y_valid"].append(y_val_ev)
                cross_pooled["y_test"].append(y_tst_ev)
                cross_pooled["val_pred"].append(y_v_pred)
                cross_pooled["tst_pred"].append(y_t_pred)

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
        print(f"\n[Phase 3] Probability Blending ({agg_method}) for model: {model_name}")

        det_joint = load_model_artifact(
            det_models_dir / model_name, args.model_type, multilabel=False,
            device=device, seed=args.seed, shared_xlm_vectorizer=shared_xlm_vectorizer
        )
        cls_joint = load_model_artifact(
            cls_models_dir / model_name, args.model_type, multilabel=True,
            device=device, seed=args.seed, shared_xlm_vectorizer=shared_xlm_vectorizer
        )

        p_val_det_t = get_det_positive_prob(det_joint, X_valid_t)
        p_tst_det_t = get_det_positive_prob(det_joint, X_test_t)
        p_val_cls_t = get_cls_aggregated_prob(cls_joint, X_valid_t, agg_method=agg_method)
        p_tst_cls_t = get_cls_aggregated_prob(cls_joint, X_test_t, agg_method=agg_method)

        alpha, tau, det_vf1, blend_vf1 = tune_alpha_tau_on_validation(
            y_valid_t, p_val_det_t, p_val_cls_t,
            alpha_step=args.alpha_step, tau_min=args.tau_min, tau_max=args.tau_max, tau_step=args.tau_step,
            default_det_tau=get_det_threshold(det_joint),
            select_metric=args.select_metric,
        )
        print(
            f"  -> Optimal: alpha={alpha:.2f}, tau={tau:.2f} "
            f"(Val {args.select_metric}-F1: det_only={det_vf1:.4f} -> blend={blend_vf1:.4f})"
        )

        param_logs.append({
            "Model": model_name,
            "Agg_Method": agg_method,
            "Tuning_Set": f"Pooled ({task_str}) (valid)",
            "Alpha_Det": alpha,
            "Beta_Cls": round(1.0 - alpha, 4),
            "Tau": tau,
            "Select_Metric": args.select_metric,
            "Val_MacroF1_Det_Only": det_vf1,
            "Val_MacroF1_Blend": blend_vf1,
        })

        y_val_pred_t, p_val_fin_t = predict_blend(p_val_det_t, p_val_cls_t, alpha, tau)
        y_tst_pred_t, p_tst_fin_t = predict_blend(p_tst_det_t, p_tst_cls_t, alpha, tau)

        eval_frames.append(create_evaluation(y_valid_t, y_val_pred_t, y_test_t, y_tst_pred_t,
                                             f"Joint Model ({cfg_str}) -> ({task_str})"))
        store_probs_and_preds(f"{model_name}__pooled_task", "valid", p_val_det_t, p_val_cls_t, p_val_fin_t,
                              y_val_pred_t)
        store_probs_and_preds(f"{model_name}__pooled_task", "test", p_tst_det_t, p_tst_cls_t, p_tst_fin_t, y_tst_pred_t)

        for lang in languages:
            X_v, y_v, X_t, y_t = datasets[lang]
            p_v_det = get_det_positive_prob(det_joint, X_v)
            p_t_det = get_det_positive_prob(det_joint, X_t)
            p_v_cls = get_cls_aggregated_prob(cls_joint, X_v, agg_method=agg_method)
            p_t_cls = get_cls_aggregated_prob(cls_joint, X_t, agg_method=agg_method)

            y_v_pred, p_v_fin = predict_blend(p_v_det, p_v_cls, alpha, tau)
            y_t_pred, p_t_fin = predict_blend(p_t_det, p_t_cls, alpha, tau)

            eval_frames.append(create_evaluation(y_v, y_v_pred, y_t, y_t_pred, f"Joint Model ({cfg_str}) -> {lang}"))
            store_probs_and_preds(f"{model_name}__eval_{lang}", "valid", p_v_det, p_v_cls, p_v_fin, y_v_pred)
            store_probs_and_preds(f"{model_name}__eval_{lang}", "test", p_t_det, p_t_cls, p_t_fin, y_t_pred)

        free_memory(det_joint, cls_joint)

    free_memory(shared_xlm_vectorizer)

    df_eval = pd.concat(eval_frames, ignore_index=True)
    df_params = pd.DataFrame(param_logs)

    eval_file = output_dir / f"evaluations_prob_blending_{agg_method}.csv"
    params_file = output_dir / f"selected_blend_params_{agg_method}.csv"
    npz_file = output_dir / f"predictions_prob_blending_{agg_method}.npz"

    df_eval.to_csv(eval_file, index=False)
    df_params.to_csv(params_file, index=False)
    np.savez_compressed(npz_file, **saved_predictions)

    print(f"\nCompleted successfully. Saved:\n  - {eval_file}\n  - {params_file}\n  - {npz_file}")

    def parse_args():
        parser = argparse.ArgumentParser(description="Evaluation of Weighted Probability Blending (Method 1) for ST1.")
        parser.add_argument("--det_models_dir", type=str, required=True, help="Path to ST1 detection models")
        parser.add_argument("--cls_models_dir", type=str, required=True, help="Path to ST2 classification models")
        parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
        parser.add_argument("--model_type", type=str, required=True, choices=["tfidf", "xlm_features", "xlm_finetune"])
        parser.add_argument(
            "--agg_method",
            type=str,
            default="max",
            choices=["max", "noisy_or"],
            help="Probability aggregation method from ST2: 'max' or 'noisy_or' (default: max)",
        )
        parser.add_argument("--alpha_step", type=float, default=0.05, help="Grid step for weight alpha (default: 0.05)")
        parser.add_argument("--tau_min", type=float, default=0.10, help="Minimum threshold tau (default: 0.10)")
        parser.add_argument("--tau_max", type=float, default=0.90, help="Maximum threshold tau (default: 0.90)")
        parser.add_argument("--tau_step", type=float, default=0.02, help="Grid step for threshold tau (default: 0.02)")
        parser.add_argument("--languages", nargs="+", default=["AR", "BG", "EN", "PL", "RU"])
        parser.add_argument("--task_languages", nargs="+", default=["BG", "PL", "RU"])
        parser.add_argument("--joint_configs", nargs="+", default=None)
        parser.add_argument("--data_dir", type=str, default="../data")
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--select_metric", choices=["macro", "positive"], default="macro",
                            help="Metric maximised on valid when tuning (alpha, tau): macro = Macro-F1 (default), "
                                 "positive = positive-class F1 (official ST1 metric)")
        return parser.parse_args()


if __name__ == "__main__":
    run_evaluation(parse_args())
