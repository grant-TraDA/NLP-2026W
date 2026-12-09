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
        raise FileNotFoundError(f"The directory not found of model XLM: {model_path}")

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
            raise FileNotFoundError(f"The file not found of model joblib: {joblib_file}")
        pipeline = joblib.load(joblib_file)

        if model_type == "xlm_features" and shared_xlm_vectorizer is not None:
            if hasattr(pipeline, "named_steps") and "xlm_features" in pipeline.named_steps:
                old_vec = pipeline.named_steps["xlm_features"]
                pipeline.named_steps["xlm_features"] = shared_xlm_vectorizer
                free_memory(old_vec)

        return pipeline

    raise ValueError(f"Unsupported --model_type: {model_type}")


def get_cls_probabilities(cls_model, X) -> np.ndarray:
    if hasattr(cls_model, "predict_proba") and callable(cls_model.predict_proba):
        probs = cls_model.predict_proba(X)
    elif hasattr(cls_model, "_predict_probs") and callable(cls_model._predict_probs):
        probs = cls_model._predict_probs(X)
    else:
        raise AttributeError(
            f"Model {type(cls_model).__name__} doesn't have methods predict_proba or _predict_probs.")

    probs = np.asarray(probs)
    if probs.ndim == 1:
        probs = probs.reshape(-1, 1)
    return probs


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


def convert_to_lists(df: pd.DataFrame) -> pd.DataFrame:
    df["techniques"] = df["techniques"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
    if "persuasion_strategies" in df.columns:
        df["persuasion_strategies"] = df["persuasion_strategies"].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) else x
        )
    return df


def prepare_detection_data(data_path: Path, language: str):
    df = load_data(data_path, language=language)
    df = convert_to_lists(df)
    df["content"] = df["content"].fillna("")
    df["label_binary"] = df["techniques"].apply(lambda x: 1 if len(x) > 0 else 0)

    valid_df = df[df["split"] == "valid"]
    test_df = df[df["split"] == "test"]

    X_valid = valid_df["content"].tolist()
    y_valid = valid_df["label_binary"].to_numpy(dtype=int)
    X_test = test_df["content"].tolist()
    y_test = test_df["label_binary"].to_numpy(dtype=int)
    return X_valid, y_valid, X_test, y_test


def get_all_classes(languages, data_dir: Path) -> list[str]:
    all_techniques = set()
    for language in languages:
        df = load_data(data_dir / language, language=language)
        df = convert_to_lists(df)
        for tech_list in df["techniques"]:
            all_techniques.update(tech_list)
    return sorted(list(all_techniques))


def get_model_thresholds(thresh_df: pd.DataFrame | None, model_name: str,
                         global_classes: list[str]) -> np.ndarray | None:
    if thresh_df is None:
        return None

    sub_df = thresh_df[thresh_df["Model"] == model_name]
    if sub_df.empty:
        raise ValueError(f"No entries in the threshold file for model: '{model_name}'")

    thresh_map = dict(zip(sub_df["Class"], sub_df["Threshold"]))
    missing_classes = [c for c in global_classes if c not in thresh_map]
    if missing_classes:
        raise ValueError(
            f"No thresholds for '{model_name}' for classes: {missing_classes}"
        )

    return np.array([thresh_map[c] for c in global_classes], dtype=float)


def create_evaluation(y_valid, y_pred_valid, y_test, y_pred_test, language, classes=None) -> pd.DataFrame:
    records = []

    def add_overall_metrics(y_true, y_pred, set_name):
        records.extend([
            {
                "Language": language,
                "Set": set_name,
                "Target": "Overall",
                "Metric": "Macro-F1",
                "Value": f1_score(y_true, y_pred, average="macro", zero_division=0.0),
            },
            {
                "Language": language,
                "Set": set_name,
                "Target": "Overall",
                "Metric": "Micro-F1",
                "Value": f1_score(y_true, y_pred, average="micro", zero_division=0.0),
            },
            {
                "Language": language,
                "Set": set_name,
                "Target": "Overall",
                "Metric": "Exact Match Ratio",
                "Value": accuracy_score(y_true, y_pred),
            },
        ])
        # official ST1 metric (F1 of the positive class) + per-class metrics of the full ST1 table
        for metric, value in {
            "Positive-F1": f1_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0.0),
            "F1 (0)": f1_score(y_true, y_pred, average="binary", pos_label=0, zero_division=0.0),
            "Precision (1)": precision_score(y_true, y_pred, zero_division=0.0),
            "Recall (1)": recall_score(y_true, y_pred, zero_division=0.0),
        }.items():
            records.append({"Language": language, "Set": set_name, "Target": "Overall", "Metric": metric,
                            "Value": value})

    add_overall_metrics(y_valid, y_pred_valid, "Validation")
    add_overall_metrics(y_test, y_pred_test, "Test")

    df_results = pd.DataFrame(records)
    df_results["Value"] = df_results["Value"].round(4)
    return df_results


def predict_abc(det_model, cls_model, X, thresholds: np.ndarray | None):
    y_pred_a = np.asarray(det_model.predict(X)).ravel().astype(int)

    if thresholds is None:
        y_pred_cls = np.asarray(cls_model.predict(X))
    else:
        y_probs = get_cls_probabilities(cls_model, X)
        if y_probs.shape[1] != len(thresholds):
            raise ValueError(
                f"Class count mismatch: the model returned {y_probs.shape[1]} columns, "
                f"while the threshold vector has length {len(thresholds)}."
            )
        y_pred_cls = (y_probs >= thresholds).astype(int)

    y_pred_b = (y_pred_cls.sum(axis=1) > 0).astype(int)
    y_pred_c = np.logical_or(y_pred_a, y_pred_b).astype(int)
    return y_pred_a, y_pred_b, y_pred_c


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

    languages = args.languages
    task_languages = args.task_languages
    joint_configs = parse_joint_configs(args.joint_configs)
    task_str = ", ".join(task_languages)

    thresh_df = None
    global_classes = None
    if args.thresholds_path:
        thresh_path = Path(args.thresholds_path)
        if not thresh_path.exists():
            raise FileNotFoundError(f"The file was not found for threshold: {thresh_path}")
        thresh_df = pd.read_csv(thresh_path)
        required_cols = {"Model", "Val_Pool_Langs", "Class", "Val_Positives", "Method", "Threshold", "Val_Class_F1"}
        missing_cols = required_cols - set(thresh_df.columns)
        if missing_cols:
            raise ValueError(f"Lack of required columns in {thresh_path}: {missing_cols}")
        global_classes = get_all_classes(languages, data_dir=data_dir)
        print(f"Loaded thresholds from {thresh_path} for {len(global_classes)} classes: {global_classes}")

    shared_xlm_vectorizer = None
    if args.model_type == "xlm_features":
        from scripts.xlm_r_wrapper import XLMEmbeddingVectorizer
        shared_xlm_vectorizer = XLMEmbeddingVectorizer(model_name="xlm-roberta-base", batch_size=8, max_length=160)

    datasets = {}
    for lang in languages:
        datasets[lang] = prepare_detection_data(data_dir / lang, lang)

    evals_a, evals_b, evals_c = [], [], []
    saved_predictions = {}

    def store_preds(key_prefix: str, val_abc, test_abc):
        for idx, suffix in enumerate(["a", "b", "c"]):
            saved_predictions[f"{key_prefix}__valid__{suffix}"] = val_abc[idx].astype(np.uint8)
            saved_predictions[f"{key_prefix}__test__{suffix}"] = test_abc[idx].astype(np.uint8)

    def record_all(label: str, y_val, val_abc, y_tst, test_abc):
        evals_a.append(create_evaluation(y_val, val_abc[0], y_tst, test_abc[0], label, classes=None))
        evals_b.append(create_evaluation(y_val, val_abc[1], y_tst, test_abc[1], label, classes=None))
        evals_c.append(create_evaluation(y_val, val_abc[2], y_tst, test_abc[2], label, classes=None))

    # =========================================================================
    # PHASE 1: Monolingual Models
    # =========================================================================
    pooled_task = {
        "y_valid": [],
        "y_test": [],
        "val_a": [], "val_b": [], "val_c": [],
        "tst_a": [], "tst_b": [], "tst_c": [],
    }

    for train_lang in languages:
        model_name = f"mono_{train_lang}"
        print(f"\n[Phase 1] Ewaluacja pary modeli: {model_name}")

        thresholds = get_model_thresholds(thresh_df, model_name, global_classes)
        det_model = load_model_artifact(
            det_models_dir / model_name, args.model_type, multilabel=False,
            device=device, seed=args.seed, shared_xlm_vectorizer=shared_xlm_vectorizer
        )
        cls_model = load_model_artifact(
            cls_models_dir / model_name, args.model_type, multilabel=True,
            device=device, seed=args.seed, shared_xlm_vectorizer=shared_xlm_vectorizer
        )

        X_val_in, y_val_in, X_tst_in, y_tst_in = datasets[train_lang]
        val_abc_in = predict_abc(det_model, cls_model, X_val_in, thresholds)
        tst_abc_in = predict_abc(det_model, cls_model, X_tst_in, thresholds)

        record_all(f"{train_lang} -> {train_lang}", y_val_in, val_abc_in, y_tst_in, tst_abc_in)
        store_preds(f"{model_name}__eval_{train_lang}", val_abc_in, tst_abc_in)

        if train_lang in task_languages:
            pooled_task["y_valid"].append(y_val_in)
            pooled_task["y_test"].append(y_tst_in)
            for idx, k in enumerate(["a", "b", "c"]):
                pooled_task[f"val_{k}"].append(val_abc_in[idx])
                pooled_task[f"tst_{k}"].append(tst_abc_in[idx])

        cross_pooled_task = {
            "y_valid": [],
            "y_test": [],
            "val_a": [], "val_b": [], "val_c": [],
            "tst_a": [], "tst_b": [], "tst_c": [],
        }

        for eval_lang in languages:
            if train_lang == eval_lang:
                continue

            X_val_ev, y_val_ev, X_tst_ev, y_tst_ev = datasets[eval_lang]
            val_abc_ev = predict_abc(det_model, cls_model, X_val_ev, thresholds)
            tst_abc_ev = predict_abc(det_model, cls_model, X_tst_ev, thresholds)

            record_all(f"Model {train_lang} -> {eval_lang}", y_val_ev, val_abc_ev, y_tst_ev, tst_abc_ev)
            store_preds(f"{model_name}__eval_{eval_lang}", val_abc_ev, tst_abc_ev)

            if eval_lang in task_languages:
                cross_pooled_task["y_valid"].append(y_val_ev)
                cross_pooled_task["y_test"].append(y_tst_ev)
                for idx, k in enumerate(["a", "b", "c"]):
                    cross_pooled_task[f"val_{k}"].append(val_abc_ev[idx])
                    cross_pooled_task[f"tst_{k}"].append(tst_abc_ev[idx])

        eval_task_langs = [l for l in task_languages if l != train_lang]
        if eval_task_langs:
            y_v_ct = np.concatenate(cross_pooled_task["y_valid"])
            y_t_ct = np.concatenate(cross_pooled_task["y_test"])
            val_abc_ct = tuple(np.concatenate(cross_pooled_task[f"val_{k}"]) for k in ["a", "b", "c"])
            tst_abc_ct = tuple(np.concatenate(cross_pooled_task[f"tst_{k}"]) for k in ["a", "b", "c"])

            record_all(
                f"Model {train_lang} -> Task ({', '.join(eval_task_langs)})",
                y_v_ct, val_abc_ct, y_t_ct, tst_abc_ct
            )

        free_memory(det_model, cls_model)

    # =========================================================================
    # PHASE 2: Pooled Independent Models Metric Calculation
    # =========================================================================
    print("\n[Phase 2] Obliczanie metryk dla połączonych modeli niezależnych...")
    y_v_pool = np.concatenate(pooled_task["y_valid"])
    y_t_pool = np.concatenate(pooled_task["y_test"])
    val_abc_pool = tuple(np.concatenate(pooled_task[f"val_{k}"]) for k in ["a", "b", "c"])
    tst_abc_pool = tuple(np.concatenate(pooled_task[f"tst_{k}"]) for k in ["a", "b", "c"])

    record_all(
        f"Independent Models ({'/'.join(task_languages)}) -> Pooled ({task_str})",
        y_v_pool, val_abc_pool, y_t_pool, tst_abc_pool
    )
    store_preds(f"independent_{'_'.join(task_languages)}__pooled_task", val_abc_pool, tst_abc_pool)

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
        print(f"\n[Phase 3] Ewaluacja pary modeli joint: {model_name}")

        thresholds = get_model_thresholds(thresh_df, model_name, global_classes)
        det_joint = load_model_artifact(
            det_models_dir / model_name, args.model_type, multilabel=False,
            device=device, seed=args.seed, shared_xlm_vectorizer=shared_xlm_vectorizer
        )
        cls_joint = load_model_artifact(
            cls_models_dir / model_name, args.model_type, multilabel=True,
            device=device, seed=args.seed, shared_xlm_vectorizer=shared_xlm_vectorizer
        )

        val_abc_task = predict_abc(det_joint, cls_joint, X_valid_t, thresholds)
        tst_abc_task = predict_abc(det_joint, cls_joint, X_test_t, thresholds)
        record_all(
            f"Joint Model ({cfg_str}) -> ({task_str})",
            y_valid_t, val_abc_task, y_test_t, tst_abc_task
        )
        store_preds(f"{model_name}__pooled_task", val_abc_task, tst_abc_task)

        for lang in languages:
            X_v, y_v, X_t, y_t = datasets[lang]
            val_abc_l = predict_abc(det_joint, cls_joint, X_v, thresholds)
            tst_abc_l = predict_abc(det_joint, cls_joint, X_t, thresholds)
            record_all(
                f"Joint Model ({cfg_str}) -> {lang}",
                y_v, val_abc_l, y_t, tst_abc_l
            )
            store_preds(f"{model_name}__eval_{lang}", val_abc_l, tst_abc_l)

        free_memory(det_joint, cls_joint)

    free_memory(shared_xlm_vectorizer)

    df_a = pd.concat(evals_a, ignore_index=True)
    df_b = pd.concat(evals_b, ignore_index=True)
    df_c = pd.concat(evals_c, ignore_index=True)

    df_a.to_csv(output_dir / "evaluations_a.csv", index=False)
    df_b.to_csv(output_dir / "evaluations_b.csv", index=False)
    df_c.to_csv(output_dir / "evaluations_c.csv", index=False)

    np.savez_compressed(output_dir / "predictions_abc.npz", **saved_predictions)
    print(f"\n[Success]. Results saved in: {output_dir.resolve()}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluation of task ST1 for decision rules (a), (b), and (c) on trained models."
    )
    parser.add_argument(
        "--det_models_dir",
        type=str,
        required=True,
        help="Path to the directory with saved detection models (e.g., ../results/detection_xlm_finetune/models)",
    )
    parser.add_argument(
        "--cls_models_dir",
        type=str,
        required=True,
        help="Path to the directory with saved classification models (e.g., ../results/classification_xlm_finetune/models)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for evaluations_a/b/c.csv and predictions_abc.npz files",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        required=True,
        choices=["tfidf", "xlm_features", "xlm_finetune"],
        help="Type of saved models: tfidf, xlm_features, or xlm_finetune",
    )
    parser.add_argument(
        "--thresholds_path",
        type=str,
        default=None,
        help="Optional path to the learned_thresholds.csv file",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=["AR", "BG", "EN", "PL", "RU"],
        help="List of all languages (default: AR BG EN PL RU)",
    )
    parser.add_argument(
        "--task_languages",
        nargs="+",
        default=["BG", "PL", "RU"],
        help="List of target task languages (default: BG PL RU)",
    )
    parser.add_argument(
        "--joint_configs",
        nargs="+",
        default=None,
        help="Joint model configurations, e.g., 'BG,PL,RU' 'BG,EN,PL,RU' or 'BG_PL_RU'",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="../data",
        help="Base path to the data directory (default: ../data)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random number generator seed (default: 42)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_evaluation(parse_args())
