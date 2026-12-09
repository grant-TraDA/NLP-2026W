import ast
import gc
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from scripts.time_hardware_metrics import RuntimeLogger
from scripts.xlm_classifier import XLMFineTunedClassifier, XLMFineTunedClassifierV2, set_seed

warnings.filterwarnings("ignore")

DEFAULT_JOINT_CONFIGS = [
    ["BG", "PL", "RU"],
    ["BG", "EN", "PL", "RU"],
    ["AR", "BG", "PL", "RU"],
    ["AR", "BG", "EN", "PL", "RU"],
]


def free_memory(*objs):
    for obj in objs:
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


def save_model_artifact(model, save_path: Path):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "save"):
        model.save(save_path)
    else:
        joblib.dump(model, f"{save_path}.joblib")


def load_data(path, language=None) -> pd.DataFrame:
    frames = []
    for split in ["train", "valid", "test"]:
        part = pd.read_csv(Path(path) / f"{split}.csv")
        part["split"] = split
        if language is not None:
            part["language"] = language
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def convert_to_lists(df: pd.DataFrame) -> pd.DataFrame:
    df["techniques"] = df["techniques"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
    if "persuasion_strategies" in df.columns:
        df["persuasion_strategies"] = df["persuasion_strategies"].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
    return df


def get_all_classes(languages, data_dir="../data") -> list:
    all_techniques = set()
    for language in languages:
        df = convert_to_lists(load_data(f"{data_dir}/{language}", language=language))
        for tech_list in df["techniques"]:
            all_techniques.update(tech_list)
    return sorted(all_techniques)


def _split(df: pd.DataFrame, target_col: str, stack: bool):
    out = []
    for split in ["train", "valid", "test"]:
        part = df[df["split"] == split]
        y = part[target_col].to_numpy()
        y = np.vstack(y) if stack else y.astype(int)
        out.extend([part["content"].tolist(), y])
    return tuple(out)


def prepare_detection_data(data_path, language):
    df = convert_to_lists(load_data(data_path, language=language))
    df["content"] = df["content"].fillna("")
    df["label_binary"] = df["techniques"].apply(lambda x: 1 if len(x) > 0 else 0)
    return _split(df, "label_binary", stack=False)


def prepare_multiclassification_data(data_path, language, global_classes):
    df = convert_to_lists(load_data(data_path, language=language))
    df["content"] = df["content"].fillna("")
    mlb = MultiLabelBinarizer()
    mlb.fit([global_classes])
    df["multilabels"] = list(mlb.transform(df["techniques"]))
    return _split(df, "multilabels", stack=True)


# =============================================================================
# Models
# =============================================================================
_GLOBAL_XLM_VECTORIZER = None


def _get_xlm_vectorizer():
    global _GLOBAL_XLM_VECTORIZER
    if _GLOBAL_XLM_VECTORIZER is None:
        from scripts.xlm_r_wrapper import XLMEmbeddingVectorizer
        _GLOBAL_XLM_VECTORIZER = XLMEmbeddingVectorizer(model_name="xlm-roberta-base", batch_size=8, max_length=160)
    return _GLOBAL_XLM_VECTORIZER


def build_and_fit(feature_type, multilabel, X_train, y_train, X_sel=None, y_sel=None,
                  seed=42, model_kwargs=None, train_mask=None):
    if feature_type == "xlm_finetune_v2":
        model = XLMFineTunedClassifierV2(multilabel=multilabel, seed=seed, **(model_kwargs or {}))
        return model.fit(X_train, y_train, X_sel, y_sel, train_mask=train_mask)

    if feature_type == "xlm_finetune":
        model = XLMFineTunedClassifier(model_name="xlm-roberta-base", multilabel=multilabel, seed=seed)
        return model.fit(X_train, y_train, X_sel, y_sel)

    if feature_type == "tfidf":
        vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), max_features=50000)
    elif feature_type == "xlm_features":
        vec = _get_xlm_vectorizer()
    else:
        raise ValueError(f"Nieznany feature_type: {feature_type}")
    pipeline = Pipeline([
        (feature_type, vec),
        ("clf", OneVsRestClassifier(LogisticRegression(random_state=seed, max_iter=1000, class_weight="balanced"))),
    ])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.multiclass")
        pipeline.fit(X_train, y_train)
    return pipeline


def predict_positive_proba(model, X, multilabel: bool) -> np.ndarray:
    p = np.asarray(model.predict_proba(X), dtype=np.float32)
    if multilabel:
        return p
    if p.ndim == 2 and p.shape[1] == 2:
        return p[:, 1]
    return p.ravel()


# =============================================================================
# Evaluation (schema as in baseline.py)
# =============================================================================
def create_evaluation(y_valid, y_pred_valid, y_test, y_pred_test, language, classes=None) -> pd.DataFrame:
    records = []

    def add_overall_metrics(y_true, y_pred, set_name):
        records.extend([
            {"Language": language, "Set": set_name, "Target": "Overall", "Metric": "Macro-F1",
             "Value": f1_score(y_true, y_pred, average="macro", zero_division=0.0)},
            {"Language": language, "Set": set_name, "Target": "Overall", "Metric": "Micro-F1",
             "Value": f1_score(y_true, y_pred, average="micro", zero_division=0.0)},
            {"Language": language, "Set": set_name, "Target": "Overall", "Metric": "Exact Match Ratio",
             "Value": accuracy_score(y_true, y_pred)},
        ])
        if np.asarray(y_true).ndim == 1:
            # ST1: official shared-task metric = F1 of the positive class only (PersuasionNLPTools scorer),
            # plus the per-class metrics of the full ST1 table (accuracy = Micro-F1 = Exact Match Ratio above)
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

    if classes is not None:
        ignore_keys = {"micro avg", "macro avg", "weighted avg", "samples avg"}

        def add_detailed_metrics(y_true, y_pred, set_name):
            report = classification_report(y_true, y_pred, target_names=classes, zero_division=0, output_dict=True)
            for class_name, metrics in report.items():
                if class_name in ignore_keys:
                    continue
                for metric_name, value in metrics.items():
                    records.append({"Language": language, "Set": set_name, "Target": class_name,
                                    "Metric": metric_name.capitalize(), "Value": value})

        add_detailed_metrics(y_valid, y_pred_valid, "Validation")
        add_detailed_metrics(y_test, y_pred_test, "Test")

    df = pd.DataFrame(records)
    df["Value"] = df.apply(lambda r: int(r["Value"]) if r["Metric"] == "Support" else round(r["Value"], 4), axis=1)
    return df


class _ArtifactWriter:
    def __init__(self, out_path: Path, languages, datasets, classes, save_probs: bool):
        self.out_path, self.languages, self.datasets = out_path, languages, datasets
        self.classes, self.save_probs = classes, save_probs
        self.threshold_rows, self.history_rows, self.probs = [], [], {}

    def log(self, model, model_name, selection_langs):
        sel = ", ".join(selection_langs)
        th = getattr(model, "thresholds_", None)
        if th is not None:
            th = np.ravel(th)
            if self.classes is not None and len(th) == len(self.classes):
                n = len(self.classes)
                val_pos = getattr(model, "threshold_val_positives_", None) or [None] * n
                val_f1 = getattr(model, "threshold_val_f1_", None) or [None] * n
                for c, t, m, vp, vf in zip(self.classes, th, model.threshold_methods_, val_pos, val_f1):
                    self.threshold_rows.append({
                        "Model": model_name, "Val_Pool_Langs": sel, "Class": c, "Val_Positives": vp,
                        "Method": m, "Threshold": float(t),
                        "Val_Class_F1": None if vf is None else round(float(vf), 4)})
            else:
                self.threshold_rows.append({
                    "Model": model_name, "Val_Pool_Langs": sel, "Threshold": float(th[0]),
                    "Best_Epoch": getattr(model, "best_epoch_", None),
                    "Val_MacroF1_Tuned": getattr(model, "best_score_", None),
                    "Selection_Metric": getattr(model, "selection_metric", None) or "macro_f1_tuned"})
            pd.DataFrame(self.threshold_rows).to_csv(self.out_path / "learned_thresholds.csv", index=False)

        if getattr(model, "history_", None):
            for rec in model.history_:
                self.history_rows.append(
                    {"Model": model_name, "Best_Epoch": getattr(model, "best_epoch_", None), **rec})
            pd.DataFrame(self.history_rows).to_csv(self.out_path / "training_history.csv", index=False)

        if self.save_probs and hasattr(model, "predict_proba"):
            for lang in self.languages:
                _, _, X_v, _, X_t, _ = self.datasets[lang]
                ml = self.classes is not None
                self.probs[f"{model_name}__{lang}__valid"] = predict_positive_proba(model, X_v, ml)
                self.probs[f"{model_name}__{lang}__test"] = predict_positive_proba(model, X_t, ml)
            np.savez_compressed(self.out_path / "probs.npz", **self.probs)


def _run_pipeline(task, languages, task_languages, joint_configs, feature_type, data_dir_prefix, output_dir,
                  save_models, seed, model_kwargs, mask_unannotated_languages, select_on_task_valid, save_probs):
    multilabel = task == "classification"
    set_seed(seed)
    joint_configs = joint_configs or DEFAULT_JOINT_CONFIGS
    task_str = ", ".join(task_languages)

    out_path = Path(output_dir)
    models_dir = out_path / "models"
    out_path.mkdir(parents=True, exist_ok=True)
    metrics_file = out_path / "evaluations.csv"
    logger = RuntimeLogger(out_path, run_name=f"{task}_{feature_type}")
    vec_info = {"Vectorizer": feature_type}

    classes = get_all_classes(languages, data_dir=data_dir_prefix) if multilabel else None
    datasets = {}
    for lang in languages:
        path = f"{data_dir_prefix}/{lang}"
        datasets[lang] = (prepare_multiclassification_data(path, lang, classes) if multilabel
                          else prepare_detection_data(path, lang))

    def combine(lang_list):
        X_tr, y_tr, X_v, y_v, X_te, y_te = [], [], [], [], [], []
        for l in lang_list:
            a, b, c, d, e, f = datasets[l]
            X_tr += a;
            y_tr.append(b);
            X_v += c;
            y_v.append(d);
            X_te += e;
            y_te.append(f)
        cat = np.concatenate
        return X_tr, cat(y_tr), X_v, cat(y_v), X_te, cat(y_te)

    is_v2 = feature_type == "xlm_finetune_v2"
    mask_langs = set(mask_unannotated_languages or []) if (multilabel and is_v2) else set()
    lang_mask = {}
    for lang in mask_langs:
        lang_mask[lang] = (datasets[lang][1].sum(axis=0) > 0).astype(np.float32)
        masked = [c for c, m in zip(classes, lang_mask[lang]) if m == 0]
        print(f"[MASK] {lang}: unannotated labels ({len(masked)}): {masked}")

    def train_mask(lang_list):
        if not mask_langs:
            return None
        rows = []
        for l in lang_list:
            m = lang_mask.get(l, np.ones(len(classes), dtype=np.float32))
            rows.append(np.tile(m, (len(datasets[l][0]), 1)))
        return np.vstack(rows)

    evaluations = pd.DataFrame()
    writer = _ArtifactWriter(out_path, languages, datasets, classes, save_probs)

    def record(df_new):
        nonlocal evaluations
        evaluations = pd.concat([evaluations, df_new], ignore_index=True)
        evaluations.to_csv(metrics_file, index=False)

    def evaluate(label, y_v, p_v, y_t, p_t):
        record(create_evaluation(y_v, p_v, y_t, p_t, label, classes))

    def predict(model, X, phase, label):
        with logger.measure(phase, label, len(X), vec_info):
            return model.predict(X)

    def train(label, lang_list, sel_langs):
        X_tr, y_tr, *_ = combine(lang_list)
        _, _, X_sel, y_sel, _, _ = combine(sel_langs)
        set_seed(seed)
        with logger.measure("train", label, len(X_tr), vec_info):
            model = build_and_fit(feature_type, multilabel, X_tr, y_tr, X_sel, y_sel, seed=seed,
                                  model_kwargs=model_kwargs, train_mask=train_mask(lang_list) if is_v2 else None)
        writer.log(model, label, sel_langs)
        return model

    pooled = {"yv": [], "pv": [], "yt": [], "pt": []}
    for train_lang in languages:
        name = f"mono_{train_lang}"
        model = train(name, [train_lang], [train_lang])
        _, _, X_v, y_v, X_t, y_t = datasets[train_lang]
        p_v = predict(model, X_v, "inference_valid", f"{name} -> valid")
        p_t = predict(model, X_t, "inference_test", f"{name} -> test")
        evaluate(f"{train_lang} -> {train_lang}", y_v, p_v, y_t, p_t)
        if train_lang in task_languages:
            for k, v in zip(["yv", "pv", "yt", "pt"], [y_v, p_v, y_t, p_t]):
                pooled[k].append(v)

        cross = {"yv": [], "pv": [], "yt": [], "pt": []}
        for eval_lang in languages:
            if eval_lang == train_lang:
                continue
            _, _, X_ve, y_ve, X_te, y_te = datasets[eval_lang]
            p_ve = predict(model, X_ve, "inference_cross_valid", f"{name} -> {eval_lang}_valid")
            p_te = predict(model, X_te, "inference_cross_test", f"{name} -> {eval_lang}_test")
            evaluate(f"Model {train_lang} -> {eval_lang}", y_ve, p_ve, y_te, p_te)
            if eval_lang in task_languages:
                for k, v in zip(["yv", "pv", "yt", "pt"], [y_ve, p_ve, y_te, p_te]):
                    cross[k].append(v)

        others = [l for l in task_languages if l != train_lang]
        if others:
            cat = np.concatenate
            evaluate(f"Model {train_lang} -> Task ({', '.join(others)})",
                     cat(cross["yv"]), cat(cross["pv"]), cat(cross["yt"]), cat(cross["pt"]))

        if save_models:
            save_model_artifact(model, models_dir / name)
        free_memory(model)

    cat = np.concatenate
    evaluate(f"Independent Models ({'/'.join(task_languages)}) -> Pooled ({task_str})",
             cat(pooled["yv"]), cat(pooled["pv"]), cat(pooled["yt"]), cat(pooled["pt"]))

    _, _, X_v_task, y_v_task, X_t_task, y_t_task = combine(task_languages)
    for cfg in joint_configs:
        cfg_str, slug = ", ".join(cfg), "_".join(cfg)
        name = f"joint_{slug}"
        sel_langs = ([l for l in cfg if l in task_languages] or cfg) if select_on_task_valid else cfg
        model = train(name, cfg, sel_langs)

        p_v = predict(model, X_v_task, "inference_task_valid", f"{name} -> task_valid")
        p_t = predict(model, X_t_task, "inference_task_test", f"{name} -> task_test")
        evaluate(f"Joint Model ({cfg_str}) -> ({task_str})", y_v_task, p_v, y_t_task, p_t)

        for lang in languages:
            _, _, X_v, y_v, X_t, y_t = datasets[lang]
            p_v = predict(model, X_v, "inference_lang_valid", f"{name} -> {lang}_valid")
            p_t = predict(model, X_t, "inference_lang_test", f"{name} -> {lang}_test")
            evaluate(f"Joint Model ({cfg_str}) -> {lang}", y_v, p_v, y_t, p_t)

        if save_models:
            save_model_artifact(model, models_dir / name)
        free_memory(model)

    return evaluations


def run_detection_evaluation(languages, task_languages, joint_configs=None, feature_type="tfidf",
                             data_dir_prefix="../data", output_dir="../results/detection_run", save_models=True,
                             seed: int = 42, model_kwargs: dict = None, select_on_task_valid: bool = False,
                             save_probs: bool = False):
    return _run_pipeline("detection", languages, task_languages, joint_configs, feature_type, data_dir_prefix,
                         output_dir, save_models, seed, model_kwargs, None, select_on_task_valid, save_probs)


def run_classification_evaluation(languages, task_languages, joint_configs=None, feature_type="xlm_features",
                                  data_dir_prefix="../data", output_dir="../results/classification_run",
                                  save_models=True, seed: int = 42, model_kwargs: dict = None,
                                  mask_unannotated_languages=None, select_on_task_valid: bool = False,
                                  save_probs: bool = False):
    return _run_pipeline("classification", languages, task_languages, joint_configs, feature_type, data_dir_prefix,
                         output_dir, save_models, seed, model_kwargs, mask_unannotated_languages,
                         select_on_task_valid, save_probs)
