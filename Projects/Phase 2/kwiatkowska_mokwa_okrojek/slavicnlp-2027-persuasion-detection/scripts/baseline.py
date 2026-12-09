import ast
import gc
import warnings

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from scripts.time_hardware_metrics import RuntimeLogger
from scripts.xlm_classifier import *

warnings.filterwarnings("ignore")
from scripts.xlm_r_wrapper import XLMEmbeddingVectorizer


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
    """Saves sklearn pipelines or custom PyTorch/HF model wrappers."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "save"):
        model.save(save_path)
    else:
        joblib.dump(model, f"{save_path}.joblib")


def load_data(path, language=None):
    frames = []
    for split in ["train", "valid", "test"]:
        file_path = Path(path) / f"{split}.csv"
        part = pd.read_csv(file_path)
        part["split"] = split
        if language is not None:
            part["language"] = language
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def convert_to_lists(df):
    df['techniques'] = df['techniques'].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
    df['persuasion_strategies'] = df['persuasion_strategies'].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
    return df


def split_df_into_sets(df, prediction_column):
    train_df = df[df['split'] == 'train']
    valid_df = df[df['split'] == 'valid']
    test_df = df[df['split'] == 'test']

    X_train, y_train = train_df['content'], train_df[prediction_column]
    X_valid, y_valid = valid_df['content'], valid_df[prediction_column]
    X_test, y_test = test_df['content'], test_df[prediction_column]
    return X_train, y_train, X_valid, y_valid, X_test, y_test


def get_combined_detection_data(language_list):
    X_train_comb, y_train_comb = [], []
    X_valid_comb, y_valid_comb = [], []
    X_test_comb, y_test_comb = [], []

    for lang in language_list:
        X_train, y_train, X_valid, y_valid, X_test, y_test = prepare_detection_data(f"../data/{lang}", lang)
        X_train_comb.extend(X_train)
        y_train_comb.extend(y_train)
        X_valid_comb.extend(X_valid)
        y_valid_comb.extend(y_valid)
        X_test_comb.extend(X_test)
        y_test_comb.extend(y_test)

    return X_train_comb, y_train_comb, X_valid_comb, y_valid_comb, X_test_comb, y_test_comb


def get_combined_multiclassification_data(language_list):
    X_train_comb, y_train_comb = [], []
    X_valid_comb, y_valid_comb = [], []
    X_test_comb, y_test_comb = [], []

    all_techniques = []
    for lang in language_list:
        df = load_data(f"../data/{lang}", language=lang)
        df = convert_to_lists(df)
        all_techniques.extend(df['techniques'].tolist())

    global_mlb = MultiLabelBinarizer()
    global_mlb.fit(all_techniques)

    for lang in language_list:
        df = load_data(f"../data/{lang}", language=lang)
        df = convert_to_lists(df)
        df['content'] = df['content'].fillna('')

        df["multilabels"] = list(global_mlb.transform(df['techniques']))

        X_train, y_train, X_valid, y_valid, X_test, y_test = split_df_into_sets(df, "multilabels")

        X_train_comb.extend(X_train)
        y_train_comb.append(np.vstack(y_train))

        X_valid_comb.extend(X_valid)
        y_valid_comb.append(np.vstack(y_valid))

        X_test_comb.extend(X_test)
        y_test_comb.append(np.vstack(y_test))

    y_train_comb = np.vstack(y_train_comb)
    y_valid_comb = np.vstack(y_valid_comb)
    y_test_comb = np.vstack(y_test_comb)

    return X_train_comb, y_train_comb, X_valid_comb, y_valid_comb, X_test_comb, y_test_comb, global_mlb.classes_


def prepare_detection_data(data_path, language):
    df = load_data(data_path, language=language)
    df = convert_to_lists(df)

    df['content'] = df['content'].fillna('')
    df['label_binary'] = df['techniques'].apply(lambda x: 1 if len(x) > 0 else 0)
    return split_df_into_sets(df, "label_binary")


def get_all_classes(languages, data_dir="../data"):
    all_techniques = set()
    for language in languages:
        df = load_data(f"{data_dir}/{language}", language=language)
        df = convert_to_lists(df)
        for tech_list in df['techniques']:
            all_techniques.update(tech_list)
    return sorted(list(all_techniques))


def prepare_multiclassification_data(data_path, language, global_classes=None):
    df = load_data(data_path, language=language)
    df = convert_to_lists(df)
    df['content'] = df['content'].fillna('')

    mlb = MultiLabelBinarizer()

    if global_classes is not None:
        mlb.fit([global_classes])
    else:
        mlb.fit(df['techniques'])

    df["multilabels"] = list(mlb.transform(df['techniques']))

    X_train, y_train, X_valid, y_valid, X_test, y_test = split_df_into_sets(df, "multilabels")

    y_train = np.vstack(y_train)
    y_valid = np.vstack(y_valid)
    y_test = np.vstack(y_test)

    return X_train, y_train, X_valid, y_valid, X_test, y_test, mlb.classes_


global_xlm_vectorizer = XLMEmbeddingVectorizer(model_name="xlm-roberta-base", batch_size=8, max_length=160)


def detection_baseline(X_train, y_train, X_valid, X_test, vectorizer="tfidf", xlm_instance=None, seed: int = 42,
                       y_valid=None, logger: RuntimeLogger = None, model_label: str = "model",
                       model_kwargs: dict = None):
    if vectorizer == "xlm_finetune_v2":
        model = XLMFineTunedClassifierV2(multilabel=False, seed=seed, **(model_kwargs or {}))
        if logger:
            with logger.measure("train", model_label, len(X_train), {"Vectorizer": vectorizer}):
                model.fit(X_train, y_train, X_valid, y_valid)
            with logger.measure("inference_valid", f"{model_label} -> valid", len(X_valid), {"Vectorizer": vectorizer}):
                y_pred_valid = model.predict(X_valid)
            with logger.measure("inference_test", f"{model_label} -> test", len(X_test), {"Vectorizer": vectorizer}):
                y_pred_test = model.predict(X_test)
        else:
            model.fit(X_train, y_train, X_valid, y_valid)
            y_pred_valid = model.predict(X_valid)
            y_pred_test = model.predict(X_test)
        return model, y_pred_valid, y_pred_test

    if vectorizer == "xlm_finetune":
        model = XLMFineTunedClassifier(model_name="xlm-roberta-base", multilabel=False, seed=seed)
        if logger:
            with logger.measure("train", model_label, len(X_train), {"Vectorizer": vectorizer}):
                model.fit(X_train, y_train, X_valid, y_valid)
            with logger.measure("inference_valid", f"{model_label} -> valid", len(X_valid), {"Vectorizer": vectorizer}):
                y_pred_valid = model.predict(X_valid)
            with logger.measure("inference_test", f"{model_label} -> test", len(X_test), {"Vectorizer": vectorizer}):
                y_pred_test = model.predict(X_test)
        else:
            model.fit(X_train, y_train, X_valid, y_valid)
            y_pred_valid = model.predict(X_valid)
            y_pred_test = model.predict(X_test)
        return model, y_pred_valid, y_pred_test

    if vectorizer == "tfidf":
        vectorizer_function = TfidfVectorizer(analyzer='char', ngram_range=(2, 5), max_features=50000)
    if vectorizer == "xlm_features":
        vectorizer_function = xlm_instance if xlm_instance is not None else global_xlm_vectorizer

    pipeline = Pipeline([
        (vectorizer, vectorizer_function),
        ('clf', OneVsRestClassifier(LogisticRegression(random_state=seed, max_iter=1000, class_weight='balanced')))
    ])

    if logger:
        with logger.measure("train", model_label, len(X_train), {"Vectorizer": vectorizer}):
            pipeline.fit(X_train, y_train)
        with logger.measure("inference_valid", f"{model_label} -> valid", len(X_valid), {"Vectorizer": vectorizer}):
            y_pred_valid = pipeline.predict(X_valid)
        with logger.measure("inference_test", f"{model_label} -> test", len(X_test), {"Vectorizer": vectorizer}):
            y_pred_test = pipeline.predict(X_test)
    else:
        pipeline.fit(X_train, y_train)
        y_pred_valid = pipeline.predict(X_valid)
        y_pred_test = pipeline.predict(X_test)

    return pipeline, y_pred_valid, y_pred_test


def classification_baseline(X_train, y_train, X_valid, X_test, vectorizer="tfidf", xlm_instance=None, seed: int = 42,
                            y_valid=None, logger: RuntimeLogger = None, model_label: str = "model",
                            model_kwargs: dict = None, train_mask=None):
    if vectorizer == "xlm_finetune_v2":
        model = XLMFineTunedClassifierV2(multilabel=True, seed=seed, **(model_kwargs or {}))
        if logger:
            with logger.measure("train", model_label, len(X_train), {"Vectorizer": vectorizer}):
                model.fit(X_train, y_train, X_valid, y_valid, train_mask=train_mask)
            with logger.measure("inference_valid", f"{model_label} -> valid", len(X_valid), {"Vectorizer": vectorizer}):
                y_pred_valid = model.predict(X_valid)
            with logger.measure("inference_test", f"{model_label} -> test", len(X_test), {"Vectorizer": vectorizer}):
                y_pred_test = model.predict(X_test)
        else:
            model.fit(X_train, y_train, X_valid, y_valid, train_mask=train_mask)
            y_pred_valid = model.predict(X_valid)
            y_pred_test = model.predict(X_test)
        return model, y_pred_valid, y_pred_test

    if vectorizer == "xlm_finetune":
        model = XLMFineTunedClassifier(model_name="xlm-roberta-base", multilabel=True, seed=seed)
        if logger:
            with logger.measure("train", model_label, len(X_train), {"Vectorizer": vectorizer}):
                model.fit(X_train, y_train, X_valid, y_valid)
            with logger.measure("inference_valid", f"{model_label} -> valid", len(X_valid), {"Vectorizer": vectorizer}):
                y_pred_valid = model.predict(X_valid)
            with logger.measure("inference_test", f"{model_label} -> test", len(X_test), {"Vectorizer": vectorizer}):
                y_pred_test = model.predict(X_test)
        else:
            model.fit(X_train, y_train, X_valid, y_valid)
            y_pred_valid = model.predict(X_valid)
            y_pred_test = model.predict(X_test)
        return model, y_pred_valid, y_pred_test

    if vectorizer == "tfidf":
        vectorizer_function = TfidfVectorizer(analyzer='char', ngram_range=(2, 5), max_features=50000)
    if vectorizer == "xlm_features":
        vectorizer_function = xlm_instance if xlm_instance is not None else global_xlm_vectorizer

    pipeline = Pipeline([
        (vectorizer, vectorizer_function),
        ('clf', OneVsRestClassifier(LogisticRegression(random_state=seed, max_iter=1000, class_weight='balanced')))
    ])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.multiclass")
        if logger:
            with logger.measure("train", model_label, len(X_train), {"Vectorizer": vectorizer}):
                pipeline.fit(X_train, y_train)
            with logger.measure("inference_valid", f"{model_label} -> valid", len(X_valid), {"Vectorizer": vectorizer}):
                y_pred_valid = pipeline.predict(X_valid)
            with logger.measure("inference_test", f"{model_label} -> test", len(X_test), {"Vectorizer": vectorizer}):
                y_pred_test = pipeline.predict(X_test)
        else:
            pipeline.fit(X_train, y_train)
            y_pred_valid = pipeline.predict(X_valid)
            y_pred_test = pipeline.predict(X_test)

    return pipeline, y_pred_valid, y_pred_test


def binary_extra_metrics(y_true, y_pred) -> dict:
    """ST1 rows added to every binary evaluation (same names in all ST1 scripts)."""
    from sklearn.metrics import precision_score, recall_score
    return {
        "Positive-F1": f1_score(y_true, y_pred, average='binary', pos_label=1, zero_division=0.0),
        "F1 (0)": f1_score(y_true, y_pred, average='binary', pos_label=0, zero_division=0.0),
        "Precision (1)": precision_score(y_true, y_pred, zero_division=0.0),
        "Recall (1)": recall_score(y_true, y_pred, zero_division=0.0),
    }


def create_evaluation(y_valid, y_pred_valid, y_test, y_pred_test, language, classes=None):
    records = []

    def add_overall_metrics(y_true, y_pred, set_name):
        records.extend([
            {"Language": language, "Set": set_name, "Target": "Overall", "Metric": "Macro-F1",
             "Value": f1_score(y_true, y_pred, average='macro', zero_division=0.0)},
            {"Language": language, "Set": set_name, "Target": "Overall", "Metric": "Micro-F1",
             "Value": f1_score(y_true, y_pred, average='micro', zero_division=0.0)},
            {"Language": language, "Set": set_name, "Target": "Overall", "Metric": "Exact Match Ratio",
             "Value": accuracy_score(y_true, y_pred)}
        ])
        if np.asarray(y_true).ndim == 1:
            # ST1: official shared-task metric = F1 of the positive class only (PersuasionNLPTools scorer),
            # plus the per-class metrics of the full ST1 table (accuracy = Micro-F1 = Exact Match Ratio above)
            for metric, value in binary_extra_metrics(y_true, y_pred).items():
                records.append({"Language": language, "Set": set_name, "Target": "Overall", "Metric": metric,
                                "Value": value})

    add_overall_metrics(y_valid, y_pred_valid, "Validation")
    add_overall_metrics(y_test, y_pred_test, "Test")

    if classes is not None:
        def add_detailed_metrics(y_true, y_pred, set_name):
            report = classification_report(y_true, y_pred, target_names=classes, zero_division=0, output_dict=True)

            ignore_keys = ['micro avg', 'macro avg', 'weighted avg', 'samples avg']

            for class_name, metrics in report.items():
                if class_name not in ignore_keys:
                    for metric_name, value in metrics.items():
                        records.append({
                            "Language": language,
                            "Set": set_name,
                            "Target": class_name,
                            "Metric": metric_name.capitalize(),
                            "Value": value
                        })

        add_detailed_metrics(y_valid, y_pred_valid, "Validation")
        add_detailed_metrics(y_test, y_pred_test, "Test")

    df_results = pd.DataFrame(records)

    df_results['Value'] = df_results.apply(
        lambda row: int(row['Value']) if row['Metric'] == 'Support' else round(row['Value'], 4),
        axis=1
    )

    return df_results


def plot_evaluations(evaluations, models_to_plot=None, title="Performance Comparison"):
    if models_to_plot is None:
        models_to_plot = evaluations["Language"].unique().tolist()

    labels = [label.replace(") ->", ")\n->") for label in models_to_plot]

    metrics = ["Micro-F1", "Macro-F1", "Exact Match Ratio"]
    sets = ["Validation", "Test"]

    colors = {
        "Validation": "#1ca39f",
        "Test": "#eb4d4c"
    }

    df = evaluations[
        (evaluations["Target"] == "Overall") &
        (evaluations["Metric"].isin(metrics)) &
        (evaluations["Set"].isin(sets)) &
        (evaluations["Language"].isin(models_to_plot))
        ].copy()

    df = df.pivot(
        index="Language",
        columns=["Metric", "Set"],
        values="Value"
    )

    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(
        nrows=1,
        ncols=3,
        figsize=(18, 6),
        sharey=False
    )

    x = np.arange(len(models_to_plot))
    width = 0.38

    for i, metric in enumerate(metrics):
        ax = axes[i]

        for j, set_name in enumerate(sets):
            try:
                values = df[(metric, set_name)].reindex(models_to_plot)
            except KeyError:
                values = pd.Series(index=models_to_plot, dtype=float)

            offset = (j - 0.5) * width

            bars = ax.bar(
                x + offset,
                values,
                width,
                label=set_name,
                color=colors[set_name]
            )

            bar_labels = [
                f"{v:.3f}" if pd.notna(v) else ""
                for v in values
            ]

            ax.bar_label(
                bars,
                labels=bar_labels,
                padding=3,
                fontsize=8,
                rotation=90
            )

        ax.set_title(metric, fontsize=13, fontweight="bold", pad=10)
        ax.set_ylim(0, 1)
        ax.tick_params(axis='y', which='both', labelleft=True)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
        ax.set_ylabel("Score", fontsize=11)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)

    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.96),
        fontsize=11
    )

    fig.suptitle(title, fontsize=16, fontweight="bold", y=0.99)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.show()


def parse_language_label(label):
    lbl = label.strip()

    if " -> " in lbl and not lbl.startswith(("Model ", "Independent ", "Joint ")):
        src, tgt = lbl.split(" -> ", 1)
        return src.strip(), tgt.strip()

    if lbl.startswith("Model ") and " -> " in lbl:
        src, tgt = lbl[len("Model "):].split(" -> ", 1)
        src, tgt = src.strip(), tgt.strip()
        if tgt.startswith("Task"):
            return src, "(BG, PL, RU)"
        return src, tgt

    if lbl.startswith("Joint Model ") and " -> " in lbl:
        src, tgt = lbl[len("Joint Model "):].split(" -> ", 1)
        return src.strip(), tgt.strip()

    return None, None


def plot_all_evaluation_matrices(
        evaluations,
        row_labels=None,
        col_labels=None,
        title="Model Evaluation Matrices Overview"
):
    if row_labels is None:
        row_labels = [
            "AR", "BG", "EN", "PL", "RU",
            "(BG, PL, RU)",
            "(BG, EN, PL, RU)",
            "(AR, BG, PL, RU)",
            "(AR, BG, EN, PL, RU)",
        ]
    if col_labels is None:
        col_labels = ["AR", "BG", "EN", "PL", "RU", "(BG, PL, RU)"]

    metrics = ["Micro-F1", "Macro-F1", "Exact Match Ratio"]
    sets = ["Validation", "Test"]

    sns.set_theme(style="white")
    fig, axes = plt.subplots(nrows=3, ncols=2, figsize=(16, 18), sharex=False, sharey=False)

    for i, metric in enumerate(metrics):
        for j, set_name in enumerate(sets):
            ax = axes[i, j]
            ax.set_facecolor("#e0e0e0")

            matrix = pd.DataFrame(index=row_labels, columns=col_labels, dtype=float)

            df_filtered = evaluations[
                (evaluations["Target"] == "Overall") &
                (evaluations["Set"] == set_name) &
                (evaluations["Metric"] == metric)
                ].copy()

            for _, row in df_filtered.iterrows():
                train_lang, eval_lang = parse_language_label(row["Language"])
                if train_lang in row_labels and eval_lang in col_labels:
                    matrix.loc[train_lang, eval_lang] = row["Value"]

            matrix_values = matrix.astype(float)

            sns.heatmap(
                matrix_values,
                annot=True,
                fmt=".3f",
                cmap="YlGnBu",
                cbar=False,
                linewidths=1.5,
                linecolor="white",
                vmin=0.0,
                vmax=1.0,
                square=False,
                mask=matrix_values.isna(),
                ax=ax,
                annot_kws={"size": 11}
            )
            ax.set_aspect(0.6)

            if i == 0:
                ax.set_title(f"{set_name} Set", fontsize=16, fontweight="bold", pad=12)

            if j == 0:
                ax.set_ylabel(f"{metric}\n\nTrained Model (Source)", fontsize=12, fontweight="bold")
            else:
                ax.set_ylabel("")

            ax.set_xlabel("Evaluation Set (Target)", fontsize=11, fontweight="bold", labelpad=8)
            ax.tick_params(axis='x', rotation=35, labelbottom=True)
            ax.tick_params(axis='y', rotation=0, labelleft=True)

    cbar_ax = fig.add_axes([0.93, 0.15, 0.02, 0.7])
    sm = plt.cm.ScalarMappable(cmap="YlGnBu", norm=plt.Normalize(vmin=0.0, vmax=1.0))
    sm._A = []
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Score", fontsize=14, fontweight="bold")

    fig.suptitle(title, fontsize=20, fontweight="bold", y=0.98)
    plt.subplots_adjust(left=0.14, right=0.90, hspace=0.45, wspace=0.25)
    plt.show()


def run_detection_evaluation(
        languages,
        task_languages,
        joint_configs=None,
        feature_type=None,
        data_dir_prefix="../data",
        output_dir="../results/detection_run",
        save_models=True,
        seed: int = 42,
        model_kwargs: dict = None,
        select_on_task_valid: bool = False,
        save_probs: bool = False,
):
    set_seed(seed)
    if joint_configs is None:
        joint_configs = [
            ["BG", "PL", "RU"],
            ["BG", "EN", "PL", "RU"],
            ["AR", "BG", "PL", "RU"],
            ["AR", "BG", "EN", "PL", "RU"],
        ]

    out_path = Path(output_dir)
    models_dir = out_path / "models"
    out_path.mkdir(parents=True, exist_ok=True)
    metrics_file = out_path / "evaluations.csv"

    active_vec = feature_type if feature_type is not None else "tfidf"
    runtime_logger = RuntimeLogger(out_path, run_name=f"detection_{active_vec}")

    task_str = ", ".join(task_languages)

    def train_baseline(X_tr, y_tr, X_val, X_tst, y_val=None, label="model"):
        set_seed(seed)
        return detection_baseline(
            X_tr, y_tr, X_val, X_tst, active_vec,
            seed=seed, y_valid=y_val, logger=runtime_logger, model_label=label,
            model_kwargs=model_kwargs
        )

    threshold_rows, history_rows = [], []
    probs_store = {}

    def log_model_artifacts(model, model_name, selection_langs):
        if hasattr(model, "thresholds_"):
            threshold_rows.append({"Model": model_name, "Val_Pool_Langs": ", ".join(selection_langs),
                                   "Threshold": float(np.ravel(model.thresholds_)[0]),
                                   "Best_Epoch": getattr(model, "best_epoch_", None),
                                   "Val_MacroF1_Tuned": getattr(model, "best_score_", None)})
            pd.DataFrame(threshold_rows).to_csv(out_path / "learned_thresholds.csv", index=False)
        if hasattr(model, "history_"):
            for rec in model.history_:
                history_rows.append({"Model": model_name, "Best_Epoch": getattr(model, "best_epoch_", None), **rec})
            pd.DataFrame(history_rows).to_csv(out_path / "training_history.csv", index=False)
        if save_probs and hasattr(model, "predict_proba"):
            for lang in languages:
                _, _, X_v_l, _, X_t_l, _ = datasets[lang]
                for split, X_s in [("valid", X_v_l), ("test", X_t_l)]:
                    p = np.asarray(model.predict_proba(X_s), dtype=np.float32)
                    probs_store[f"{model_name}__{lang}__{split}"] = p[:, 1] if p.ndim == 2 and p.shape[
                        1] == 2 else p.ravel()
            np.savez_compressed(out_path / "probs.npz", **probs_store)

    datasets = {}
    for language in languages:
        data_path = f"{data_dir_prefix}/{language}"
        datasets[language] = prepare_detection_data(data_path, language)

    def combine_detection_sets(lang_list):
        X_tr, y_tr, X_v, y_v, X_te, y_te = [], [], [], [], [], []
        for lang in lang_list:
            x_tr_l, y_tr_l, x_v_l, y_v_l, x_te_l, y_te_l = datasets[lang]
            X_tr.extend(x_tr_l)
            y_tr.extend(y_tr_l)
            X_v.extend(x_v_l)
            y_v.extend(y_v_l)
            X_te.extend(x_te_l)
            y_te.extend(y_te_l)
        return X_tr, y_tr, X_v, y_v, X_te, y_te

    evaluations = pd.DataFrame()
    pooled_task = {"y_valid": [], "y_pred_valid": [], "y_test": [], "y_pred_test": []}

    def record_eval(df_new):
        nonlocal evaluations
        evaluations = pd.concat([evaluations, df_new], ignore_index=True)
        evaluations.to_csv(metrics_file, index=False)

    # =========================================================================
    # PHASE 1: Monolingual Models (Train -> In-Domain & Cross-Lingual -> Free)
    # =========================================================================
    for train_lang in languages:
        X_train, y_train, X_valid, y_valid, X_test, y_test = datasets[train_lang]

        pipeline, y_pred_valid, y_pred_test = train_baseline(
            X_train, y_train, X_valid, X_test, y_valid, label=f"mono_{train_lang}"
        )
        log_model_artifacts(pipeline, f"mono_{train_lang}", [train_lang])

        df_in = create_evaluation(
            y_valid, y_pred_valid, y_test, y_pred_test,
            f"{train_lang} -> {train_lang}"
        )
        record_eval(df_in)

        if train_lang in task_languages:
            pooled_task["y_valid"].extend(y_valid)
            pooled_task["y_pred_valid"].extend(y_pred_valid)
            pooled_task["y_test"].extend(y_test)
            pooled_task["y_pred_test"].extend(y_pred_test)

        cross_pooled_task = {"y_valid": [], "y_pred_valid": [], "y_test": [], "y_pred_test": []}

        for eval_lang in languages:
            if train_lang == eval_lang:
                continue

            _, _, X_valid_eval, y_valid_eval, X_test_eval, y_test_eval = datasets[eval_lang]

            with runtime_logger.measure("inference_cross_valid", f"mono_{train_lang} -> {eval_lang}_valid",
                                        len(X_valid_eval), {"Vectorizer": active_vec}):
                y_pred_valid_cross = pipeline.predict(X_valid_eval)
            with runtime_logger.measure("inference_cross_test", f"mono_{train_lang} -> {eval_lang}_test",
                                        len(X_test_eval), {"Vectorizer": active_vec}):
                y_pred_test_cross = pipeline.predict(X_test_eval)

            df_cross = create_evaluation(
                y_valid_eval, y_pred_valid_cross,
                y_test_eval, y_pred_test_cross,
                f"Model {train_lang} -> {eval_lang}"
            )
            record_eval(df_cross)

            if eval_lang in task_languages:
                cross_pooled_task["y_valid"].extend(y_valid_eval)
                cross_pooled_task["y_pred_valid"].extend(y_pred_valid_cross)
                cross_pooled_task["y_test"].extend(y_test_eval)
                cross_pooled_task["y_pred_test"].extend(y_pred_test_cross)

        eval_task_langs = [l for l in task_languages if l != train_lang]
        if eval_task_langs:
            df_cross_task = create_evaluation(
                cross_pooled_task["y_valid"], cross_pooled_task["y_pred_valid"],
                cross_pooled_task["y_test"], cross_pooled_task["y_pred_test"],
                f"Model {train_lang} -> Task ({', '.join(eval_task_langs)})"
            )
            record_eval(df_cross_task)

        if save_models:
            save_model_artifact(pipeline, models_dir / f"mono_{train_lang}")

        free_memory(pipeline, y_pred_valid, y_pred_test)

    # =========================================================================
    # PHASE 2: Pooled Independent Models Metric Calculation (No model needed)
    # =========================================================================
    df_task = create_evaluation(
        pooled_task["y_valid"], pooled_task["y_pred_valid"],
        pooled_task["y_test"], pooled_task["y_pred_test"],
        f"Independent Models ({'/'.join(task_languages)}) -> Pooled ({task_str})"
    )
    record_eval(df_task)

    # =========================================================================
    # PHASE 3: Joint Models (Train -> Evaluate All -> Save -> Free)
    # =========================================================================
    _, _, X_valid_t, y_valid_t, X_test_t, y_test_t = combine_detection_sets(task_languages)

    for cfg in joint_configs:
        cfg_str = ", ".join(cfg)
        cfg_slug = "_".join(cfg)
        X_train_j, y_train_j, X_valid_j, y_valid_j, X_test_j, y_test_j = combine_detection_sets(cfg)

        sel_langs = cfg
        if select_on_task_valid:
            sel_langs = [l for l in cfg if l in task_languages] or cfg
            _, _, X_valid_j, y_valid_j, _, _ = combine_detection_sets(sel_langs)

        pipeline_joint, _, _ = train_baseline(
            X_train_j, y_train_j, X_valid_j, X_test_j, y_valid_j, label=f"joint_{cfg_slug}"
        )
        log_model_artifacts(pipeline_joint, f"joint_{cfg_slug}", sel_langs)

        with runtime_logger.measure("inference_task_valid", f"joint_{cfg_slug} -> task_valid", len(X_valid_t),
                                    {"Vectorizer": active_vec}):
            y_pv_task = pipeline_joint.predict(X_valid_t)
        with runtime_logger.measure("inference_task_test", f"joint_{cfg_slug} -> task_test", len(X_test_t),
                                    {"Vectorizer": active_vec}):
            y_pt_task = pipeline_joint.predict(X_test_t)

        df_joint_task = create_evaluation(
            y_valid_t, y_pv_task, y_test_t, y_pt_task,
            f"Joint Model ({cfg_str}) -> ({task_str})"
        )
        record_eval(df_joint_task)

        for lang in languages:
            _, _, X_v, y_v, X_t, y_t = datasets[lang]
            with runtime_logger.measure("inference_lang_valid", f"joint_{cfg_slug} -> {lang}_valid", len(X_v),
                                        {"Vectorizer": active_vec}):
                y_pv = pipeline_joint.predict(X_v)
            with runtime_logger.measure("inference_lang_test", f"joint_{cfg_slug} -> {lang}_test", len(X_t),
                                        {"Vectorizer": active_vec}):
                y_pt = pipeline_joint.predict(X_t)

            df_j_lang = create_evaluation(
                y_v, y_pv, y_t, y_pt,
                f"Joint Model ({cfg_str}) -> {lang}"
            )
            record_eval(df_j_lang)

        if save_models:
            save_model_artifact(pipeline_joint, models_dir / f"joint_{cfg_slug}")

        free_memory(pipeline_joint, X_train_j, y_train_j, X_valid_j, y_valid_j, X_test_j, y_test_j)

    return evaluations


def run_classification_evaluation(
        languages,
        task_languages,
        joint_configs=None,
        feature_type=None,
        vectorizer="xlm_features",
        data_dir_prefix="../data",
        data_path_template=None,
        output_dir="../results/classification_run",
        save_models=True,
        seed: int = 42,
        model_kwargs: dict = None,
        mask_unannotated_languages=None,
        select_on_task_valid: bool = False,
        save_probs: bool = False,
):
    set_seed(seed)
    if joint_configs is None:
        joint_configs = [
            ["BG", "PL", "RU"],
            ["BG", "EN", "PL", "RU"],
            ["AR", "BG", "PL", "RU"],
            ["AR", "BG", "EN", "PL", "RU"],
        ]

    active_vectorizer = feature_type if feature_type is not None else vectorizer
    if data_path_template is None:
        data_path_template = f"{data_dir_prefix}/{{language}}"

    out_path = Path(output_dir)
    models_dir = out_path / "models"
    out_path.mkdir(parents=True, exist_ok=True)
    metrics_file = out_path / "evaluations.csv"

    runtime_logger = RuntimeLogger(out_path, run_name=f"classification_{active_vectorizer}")

    base_dir = data_path_template.replace("/{language}", "")
    global_classes = get_all_classes(languages, data_dir=base_dir)
    task_str = ", ".join(task_languages)

    datasets = {}
    for language in languages:
        X_train, y_train, X_valid, y_valid, X_test, y_test, _ = prepare_multiclassification_data(
            data_path_template.format(language=language), language, global_classes=global_classes
        )
        datasets[language] = (X_train, y_train, X_valid, y_valid, X_test, y_test)

    def combine_sets(lang_list):
        X_tr = pd.concat([datasets[l][0] for l in lang_list], axis=0)
        y_tr = np.vstack([datasets[l][1] for l in lang_list])
        X_v = pd.concat([datasets[l][2] for l in lang_list], axis=0)
        y_v = np.vstack([datasets[l][3] for l in lang_list])
        X_te = pd.concat([datasets[l][4] for l in lang_list], axis=0)
        y_te = np.vstack([datasets[l][5] for l in lang_list])
        return X_tr, y_tr, X_v, y_v, X_te, y_te

    mask_langs = set(mask_unannotated_languages or [])
    lang_label_mask = {}
    for language in languages:
        y_tr_l = datasets[language][1]
        if language in mask_langs:
            lang_label_mask[language] = (y_tr_l.sum(axis=0) > 0).astype(np.float32)
        else:
            lang_label_mask[language] = np.ones(y_tr_l.shape[1], dtype=np.float32)
    if mask_langs:
        for language in sorted(mask_langs):
            masked = [c for c, m in zip(global_classes, lang_label_mask[language]) if m == 0]
            print(f"[MASK] {language}: unannotated labels ({len(masked)}): {masked}")

    def combine_train_masks(lang_list):
        if not mask_langs:
            return None
        return np.vstack([np.tile(lang_label_mask[l], (len(datasets[l][0]), 1)) for l in lang_list])

    is_v2 = active_vectorizer == "xlm_finetune_v2"

    evaluations = pd.DataFrame()
    pooled_task = {"y_valid": [], "y_pred_valid": [], "y_test": [], "y_pred_test": []}
    threshold_rows, history_rows = [], []
    probs_store = {}

    def record_eval(df_new):
        nonlocal evaluations
        evaluations = pd.concat([evaluations, df_new], ignore_index=True)
        evaluations.to_csv(metrics_file, index=False)

    def log_model_artifacts(model, model_name, selection_langs):
        if hasattr(model, "thresholds_") and len(model.thresholds_) == len(global_classes):
            n = len(global_classes)
            val_pos = getattr(model, "threshold_val_positives_", None) or [None] * n
            val_f1 = getattr(model, "threshold_val_f1_", None) or [None] * n
            for cls_name, th, method, vp, vf in zip(global_classes, model.thresholds_, model.threshold_methods_,
                                                    val_pos, val_f1):
                threshold_rows.append({"Model": model_name, "Val_Pool_Langs": ", ".join(selection_langs),
                                       "Class": cls_name, "Val_Positives": vp, "Method": method,
                                       "Threshold": float(th),
                                       "Val_Class_F1": None if vf is None else round(float(vf), 4)})
            pd.DataFrame(threshold_rows).to_csv(out_path / "learned_thresholds.csv", index=False)
        if hasattr(model, "history_"):
            for rec in model.history_:
                history_rows.append({"Model": model_name, "Best_Epoch": getattr(model, "best_epoch_", None), **rec})
            pd.DataFrame(history_rows).to_csv(out_path / "training_history.csv", index=False)
        if save_probs and hasattr(model, "predict_proba"):
            for lang in languages:
                _, _, X_v_l, _, X_t_l, _ = datasets[lang]
                probs_store[f"{model_name}__{lang}__valid"] = np.asarray(model.predict_proba(X_v_l), dtype=np.float32)
                probs_store[f"{model_name}__{lang}__test"] = np.asarray(model.predict_proba(X_t_l), dtype=np.float32)
            np.savez_compressed(out_path / "probs.npz", **probs_store)

    # =========================================================================
    # PHASE 1: Monolingual Models (Train -> In-Domain & Cross-Lingual -> Free)
    # =========================================================================
    for train_lang in languages:
        set_seed(seed)
        X_train, y_train, X_valid, y_valid, X_test, y_test = datasets[train_lang]

        pipeline, y_pred_valid, y_pred_test = classification_baseline(
            X_train, y_train, X_valid, X_test, active_vectorizer,
            seed=seed, y_valid=y_valid, logger=runtime_logger, model_label=f"mono_{train_lang}",
            model_kwargs=model_kwargs, train_mask=combine_train_masks([train_lang]) if is_v2 else None
        )
        log_model_artifacts(pipeline, f"mono_{train_lang}", [train_lang])

        df_in = create_evaluation(
            y_valid, y_pred_valid, y_test, y_pred_test,
            f"{train_lang} -> {train_lang}", global_classes
        )
        record_eval(df_in)

        if train_lang in task_languages:
            pooled_task["y_valid"].append(y_valid)
            pooled_task["y_pred_valid"].append(y_pred_valid)
            pooled_task["y_test"].append(y_test)
            pooled_task["y_pred_test"].append(y_pred_test)

        cross_pooled_task = {"y_valid": [], "y_pred_valid": [], "y_test": [], "y_pred_test": []}

        for eval_lang in languages:
            if train_lang == eval_lang:
                continue

            _, _, X_valid_eval, y_valid_eval, X_test_eval, y_test_eval = datasets[eval_lang]

            with runtime_logger.measure("inference_cross_valid", f"mono_{train_lang} -> {eval_lang}_valid",
                                        len(X_valid_eval), {"Vectorizer": active_vectorizer}):
                y_pred_valid_cross = pipeline.predict(X_valid_eval)
            with runtime_logger.measure("inference_cross_test", f"mono_{train_lang} -> {eval_lang}_test",
                                        len(X_test_eval), {"Vectorizer": active_vectorizer}):
                y_pred_test_cross = pipeline.predict(X_test_eval)

            df_cross = create_evaluation(
                y_valid_eval, y_pred_valid_cross,
                y_test_eval, y_pred_test_cross,
                f"Model {train_lang} -> {eval_lang}", global_classes
            )
            record_eval(df_cross)

            if eval_lang in task_languages:
                cross_pooled_task["y_valid"].append(y_valid_eval)
                cross_pooled_task["y_pred_valid"].append(y_pred_valid_cross)
                cross_pooled_task["y_test"].append(y_test_eval)
                cross_pooled_task["y_pred_test"].append(y_pred_test_cross)

        eval_task_langs = [l for l in task_languages if l != train_lang]
        if eval_task_langs:
            df_cross_task = create_evaluation(
                np.vstack(cross_pooled_task["y_valid"]), np.vstack(cross_pooled_task["y_pred_valid"]),
                np.vstack(cross_pooled_task["y_test"]), np.vstack(cross_pooled_task["y_pred_test"]),
                f"Model {train_lang} -> Task ({', '.join(eval_task_langs)})", global_classes
            )
            record_eval(df_cross_task)

        if save_models:
            save_model_artifact(pipeline, models_dir / f"mono_{train_lang}")

        free_memory(pipeline, y_pred_valid, y_pred_test)

    # =========================================================================
    # PHASE 2: Pooled Independent Models Metric Calculation (No model needed)
    # =========================================================================
    df_task = create_evaluation(
        np.vstack(pooled_task["y_valid"]), np.vstack(pooled_task["y_pred_valid"]),
        np.vstack(pooled_task["y_test"]), np.vstack(pooled_task["y_pred_test"]),
        f"Independent Models ({'/'.join(task_languages)}) -> Pooled ({task_str})", global_classes
    )
    record_eval(df_task)

    # =========================================================================
    # PHASE 3: Joint Models (Train -> Evaluate All -> Save -> Free)
    # =========================================================================
    _, _, X_v_t, y_v_t, X_te_t, y_te_t = combine_sets(task_languages)

    for cfg in joint_configs:
        set_seed(seed)
        cfg_str = ", ".join(cfg)
        cfg_slug = "_".join(cfg)
        X_tr_j, y_tr_j, X_v_j, y_v_j, X_te_j, y_te_j = combine_sets(cfg)

        sel_langs = cfg
        if select_on_task_valid:
            sel_langs = [l for l in cfg if l in task_languages] or cfg
            _, _, X_v_j, y_v_j, _, _ = combine_sets(sel_langs)

        pipeline_joint, _, _ = classification_baseline(
            X_tr_j, y_tr_j, X_v_j, X_te_j, active_vectorizer,
            seed=seed, y_valid=y_v_j, logger=runtime_logger, model_label=f"joint_{cfg_slug}",
            model_kwargs=model_kwargs, train_mask=combine_train_masks(cfg) if is_v2 else None
        )
        log_model_artifacts(pipeline_joint, f"joint_{cfg_slug}", sel_langs)

        with runtime_logger.measure("inference_task_valid", f"joint_{cfg_slug} -> task_valid", len(X_v_t),
                                    {"Vectorizer": active_vectorizer}):
            y_pv_task = pipeline_joint.predict(X_v_t)
        with runtime_logger.measure("inference_task_test", f"joint_{cfg_slug} -> task_test", len(X_te_t),
                                    {"Vectorizer": active_vectorizer}):
            y_pt_task = pipeline_joint.predict(X_te_t)

        df_joint_task = create_evaluation(
            y_v_t, y_pv_task, y_te_t, y_pt_task,
            f"Joint Model ({cfg_str}) -> ({task_str})", global_classes
        )
        record_eval(df_joint_task)

        for lang in languages:
            _, _, X_v, y_v, X_t, y_t = datasets[lang]
            with runtime_logger.measure("inference_lang_valid", f"joint_{cfg_slug} -> {lang}_valid", len(X_v),
                                        {"Vectorizer": active_vectorizer}):
                y_pv = pipeline_joint.predict(X_v)
            with runtime_logger.measure("inference_lang_test", f"joint_{cfg_slug} -> {lang}_test", len(X_t),
                                        {"Vectorizer": active_vectorizer}):
                y_pt = pipeline_joint.predict(X_t)

            df_j_lang = create_evaluation(
                y_v, y_pv, y_t, y_pt,
                f"Joint Model ({cfg_str}) -> {lang}", global_classes
            )
            record_eval(df_j_lang)

        if save_models:
            save_model_artifact(pipeline_joint, models_dir / f"joint_{cfg_slug}")

        free_memory(pipeline_joint, X_tr_j, y_tr_j, X_v_j, y_v_j, X_te_j, y_te_j)

    return evaluations
