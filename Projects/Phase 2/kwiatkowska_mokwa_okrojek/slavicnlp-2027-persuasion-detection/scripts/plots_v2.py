"""
plots_v2 -- plots and tables for experiment results (V1 and V2), run locally.

Every loading function accepts:
  * an evaluations.csv file,
  * a seed directory (".../seed_42"), or
  * an experiment directory with seed_* subdirectories (".../classification_xlm_finetune_v2_bce")
    -> results are then averaged over seeds and plots show the mean ± standard deviation.

Every plotting function has save_path (save as PNG) and show (display in a notebook) parameters.

Notebook:
    from scripts.plots_v2 import *
    df = load_experiments({"TF-IDF": "../results/classification_tfidf",
                           "XLM-R FT V1": "../results/classification_xlm_finetune",
                           "V2 BCE": "../results/classification_xlm_finetune_v2_bce",
                           "V2 ASL": "../results/classification_xlm_finetune_v2_asl"})
    show_main_comparison_table(df)
    plot_approaches_comparison(df)

From the command line (saves all standard plots to <directory>/plots/):
    python plots_v2.py ../results/classification_xlm_finetune_v2_bce ../results/detection_xlm_finetune_v2
    python plots_v2.py --compare V1=../results/classification_xlm_finetune BCE=../results/classification_xlm_finetune_v2_bce \
                                 ASL=../results/classification_xlm_finetune_v2_asl --out ../results/plots_cls_compare
"""
import argparse
import sys
from pathlib import Path

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")  # no GUI windows when run from the command line

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import seaborn as sns

LANGS = ["AR", "BG", "EN", "PL", "RU"]
TASK_CONFIGS = [
    "Independent Models (BG/PL/RU) -> Pooled (BG, PL, RU)",
    "Joint Model (BG, PL, RU) -> (BG, PL, RU)",
    "Joint Model (BG, EN, PL, RU) -> (BG, PL, RU)",
    "Joint Model (AR, BG, PL, RU) -> (BG, PL, RU)",
    "Joint Model (AR, BG, EN, PL, RU) -> (BG, PL, RU)",
]
SHORT_NAMES = {
    TASK_CONFIGS[0]: "Independent (BG/PL/RU)",
    TASK_CONFIGS[1]: "Joint (BG, PL, RU)",
    TASK_CONFIGS[2]: "Joint (BG, EN, PL, RU)",
    TASK_CONFIGS[3]: "Joint (AR, BG, PL, RU)",
    TASK_CONFIGS[4]: "Joint (AR, BG, EN, PL, RU)",
}
MODEL_ORDER = ["mono_AR", "mono_BG", "mono_EN", "mono_PL", "mono_RU",
               "joint_BG_PL_RU", "joint_BG_EN_PL_RU", "joint_AR_BG_PL_RU", "joint_AR_BG_EN_PL_RU"]
MAIN_METRICS = ["Macro-F1", "Micro-F1", "Exact Match Ratio"]
SET_COLORS = {"Validation": "#1ca39f", "Test": "#eb4d4c"}
V1_THRESHOLD = 0.30


# =============================================================================
# Loading
# =============================================================================
def _seed_dirs(path: Path):
    """Returns a list of (seed, directory). A directory without seed_* is treated as a single run (seed = None)."""
    path = Path(path)
    seeds = sorted(p for p in path.glob("seed_*") if p.is_dir())
    if seeds:
        return [(int(p.name.split("_", 1)[1]) if p.name.split("_", 1)[1].isdigit() else p.name, p) for p in seeds]
    return [(None, path)]


def _seeded_file(path: Path):
    """
    A file path such as results/classification_xlm_finetune/evaluations.csv that no longer exists because the
    run now has seed_* folders -> (results/classification_xlm_finetune, "evaluations.csv"); otherwise None.
    """
    path = Path(path)
    if not path.exists() and path.suffix and any(p.is_dir() for p in path.parent.glob("seed_*")):
        return path.parent, path.name
    return None


def result_exists(path) -> bool:
    """True for an existing file / directory, or a file that exists inside seed_* folders of its parent."""
    return Path(path).exists() or _seeded_file(path) is not None


def _load_csv_over_seeds(path, filename: str) -> pd.DataFrame:
    """Loads `filename` from a run, seed or experiment directory (adds a Seed column)."""
    path = Path(path)
    seeded = _seeded_file(path)
    if seeded is not None:  # e.g. ".../classification_xlm_finetune/evaluation_adjusted_th.csv" over seed_*
        path, filename = seeded
    if path.is_file():
        df = pd.read_csv(path)
        df["Seed"] = None
        return df
    frames = []
    for seed, d in _seed_dirs(path):
        f = d / filename
        if f.exists():
            df = pd.read_csv(f)
            df["Seed"] = seed
            frames.append(df)
    if not frames:
        raise FileNotFoundError(f"{filename} not found in {path}")
    return pd.concat(frames, ignore_index=True)


def load_evaluations(path, approach: str = None) -> pd.DataFrame:
    """evaluations.csv (V1 or V2) -> DataFrame with columns Language, Set, Target, Metric, Value, Seed, Approach."""
    df = _load_csv_over_seeds(path, "evaluations.csv")
    p = Path(path)
    df["Approach"] = approach or (p.parent.name if p.suffix else p.name)
    return df


def load_experiments(experiments: dict) -> pd.DataFrame:
    """{name: path} -> one DataFrame; missing paths are skipped with a warning."""
    frames = []
    for name, path in experiments.items():
        if not result_exists(path):
            print(f"[WARNING] Skipped (path not found): {path}")
            continue
        frames.append(load_evaluations(path, approach=name))
    df = pd.concat(frames, ignore_index=True)
    df["Approach"] = pd.Categorical(df["Approach"], categories=[k for k in experiments if k in set(df["Approach"])],
                                    ordered=True)
    return df


def load_training_history(path) -> pd.DataFrame:
    return _load_csv_over_seeds(path, "training_history.csv")


def load_thresholds(path) -> pd.DataFrame:
    return _load_csv_over_seeds(path, "learned_thresholds.csv")


ST1_V2_FILES = {
    "(a) Detector": ("rules", "evaluations_a.csv"),
    "(b) Derived from ST2": ("rules", "evaluations_b.csv"),
    "(c) Hard OR (a OR b)": ("rules", "evaluations_c.csv"),
    "Selective OR": ("selective_or", "evaluations_selective_or.csv"),
    "Blend (Max)": ("prob_blending", "evaluations_prob_blending_max.csv"),
    "Blend (Noisy-OR)": ("prob_blending", "evaluations_prob_blending_noisy_or.csv"),
}


def load_st1_v2(path, prefix: str = "") -> pd.DataFrame:
    """Results of run_st1_v2.sh (results/st1_v2_<variant>/seed_X/{rules,selective_or,prob_blending}) in one DataFrame."""
    frames = []
    for seed, d in _seed_dirs(Path(path)):
        for method, (sub, fname) in ST1_V2_FILES.items():
            f = d / sub / fname
            if f.exists():
                df = pd.read_csv(f)
                df["Seed"], df["Approach"] = seed, f"{prefix}{method}"
                frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No ST1 V2 results in {path}")
    df = pd.concat(frames, ignore_index=True)
    order = [f"{prefix}{m}" for m in ST1_V2_FILES if f"{prefix}{m}" in set(df["Approach"])]
    df["Approach"] = pd.Categorical(df["Approach"], categories=order, ordered=True)
    return df


# =============================================================================
# Helpers
# =============================================================================
def _finish(fig, save_path=None, show=True):
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Saved -> {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def _seed_mean_std(df: pd.DataFrame, keys: list) -> pd.DataFrame:
    """Mean and SD (over seeds) of the Value column per key; n = number of seeds."""
    g = df.groupby(keys, observed=True)["Value"]
    out = g.agg(mean="mean", std="std", n="count").reset_index()
    out["std"] = out["std"].fillna(0.0)
    return out


def _approaches(df):
    a = df["Approach"]
    return list(a.cat.categories) if hasattr(a, "cat") else list(dict.fromkeys(a))


def is_detection(df: pd.DataFrame) -> bool:
    return set(df["Target"].unique()) == {"Overall"}


def parse_language_label(label: str):
    """'Model BG -> PL' -> ('BG','PL'); 'Joint Model (BG, PL, RU) -> RU' -> ('(BG, PL, RU)', 'RU')."""
    lbl = label.strip()
    if " -> " in lbl and not lbl.startswith(("Model ", "Independent ", "Joint ")):
        src, tgt = lbl.split(" -> ", 1)
        return src.strip(), tgt.strip()
    if lbl.startswith("Model ") and " -> " in lbl:
        src, tgt = lbl[len("Model "):].split(" -> ", 1)
        src, tgt = src.strip(), tgt.strip()
        return (src, "(BG, PL, RU)") if tgt.startswith("Task") else (src, tgt)
    if lbl.startswith("Joint Model ") and " -> " in lbl:
        src, tgt = lbl[len("Joint Model "):].split(" -> ", 1)
        return src.strip(), tgt.strip()
    return None, None


# =============================================================================
# 1. Plots for a single experiment (mean over seeds)
# =============================================================================
def plot_evaluations(evaluations: pd.DataFrame, models_to_plot=None, title="Performance Comparison",
                     save_path=None, show=True):
    """Validation/Test bars for Macro-F1, Micro-F1 and Exact Match; with several seeds, error bars = SD."""
    models_to_plot = models_to_plot or TASK_CONFIGS
    sub = evaluations[(evaluations["Target"] == "Overall") & (evaluations["Metric"].isin(MAIN_METRICS))
                      & (evaluations["Language"].isin(models_to_plot))]
    stats = _seed_mean_std(sub, ["Language", "Metric", "Set"])
    labels = [SHORT_NAMES.get(m, m).replace(") ->", ")\n->") for m in models_to_plot]
    n_seeds = int(stats["n"].max()) if len(stats) else 0

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    x, width = np.arange(len(models_to_plot)), 0.38
    for ax, metric in zip(axes, MAIN_METRICS):
        for j, set_name in enumerate(["Validation", "Test"]):
            s = stats[(stats["Metric"] == metric) & (stats["Set"] == set_name)].set_index("Language")
            mean = s["mean"].reindex(models_to_plot)
            std = s["std"].reindex(models_to_plot) if n_seeds > 1 else None
            bars = ax.bar(x + (j - 0.5) * width, mean, width, yerr=std, capsize=3,
                          label=set_name, color=SET_COLORS[set_name])
            ax.bar_label(bars, labels=[f"{v:.3f}" if pd.notna(v) else "" for v in mean],
                         padding=3, fontsize=8, rotation=90)
        ax.set_title(metric, fontsize=13, fontweight="bold")
        ax.set_ylim(0, 1)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
        ax.set_ylabel("Score")
    handles, leg = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.96))
    seed_note = f" (mean ± SD, {n_seeds} seeds)" if n_seeds > 1 else ""
    fig.suptitle(title + seed_note, fontsize=16, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _finish(fig, save_path, show)


def plot_all_evaluation_matrices(evaluations: pd.DataFrame, title="Model Evaluation Matrices Overview",
                                 metrics=None, save_path=None, show=True):
    """Heatmaps of model (source) x evaluation language; with several seeds, values are means."""
    metrics = metrics or MAIN_METRICS
    row_labels = LANGS + ["(BG, PL, RU)", "(BG, EN, PL, RU)", "(AR, BG, PL, RU)", "(AR, BG, EN, PL, RU)"]
    col_labels = LANGS + ["(BG, PL, RU)"]
    sub = evaluations[(evaluations["Target"] == "Overall") & (evaluations["Metric"].isin(metrics))]
    stats = _seed_mean_std(sub, ["Language", "Metric", "Set"])
    parsed = stats["Language"].map(parse_language_label)
    stats["Src"], stats["Tgt"] = parsed.str[0], parsed.str[1]

    sns.set_theme(style="white")
    fig, axes = plt.subplots(len(metrics), 2, figsize=(16, 6 * len(metrics)), squeeze=False)
    for i, metric in enumerate(metrics):
        for j, set_name in enumerate(["Validation", "Test"]):
            ax = axes[i, j]
            ax.set_facecolor("#e0e0e0")
            s = stats[(stats["Metric"] == metric) & (stats["Set"] == set_name)]
            mat = s.pivot_table(index="Src", columns="Tgt", values="mean").reindex(index=row_labels,
                                                                                   columns=col_labels)
            sns.heatmap(mat, annot=True, fmt=".3f", cmap="YlGnBu", cbar=False, vmin=0, vmax=1,
                        linewidths=1.5, linecolor="white", mask=mat.isna(), ax=ax, annot_kws={"size": 10})
            if i == 0:
                ax.set_title(f"{set_name} Set", fontsize=16, fontweight="bold")
            ax.set_ylabel(f"{metric}\n\nTrained Model (Source)" if j == 0 else "", fontweight="bold")
            ax.set_xlabel("Evaluation Set (Target)", fontweight="bold")
            ax.tick_params(axis="x", rotation=35)
            ax.tick_params(axis="y", rotation=0)
    fig.suptitle(title, fontsize=20, fontweight="bold", y=1.0)
    fig.tight_layout()
    _finish(fig, save_path, show)


def plot_training_history(history: pd.DataFrame, metric: str = None, seed=None, label: str = "", save_path=None,
                          show=True):
    """
    Training curves from training_history.csv (V2 models only): epoch-selection metric (macro_ap / macro_f1_tuned),
    train_loss and mean probability on valid; star = selected epoch.
    """
    h = history.copy()
    if seed is not None:
        h = h[h["Seed"] == seed]
    elif h["Seed"].notna().any():
        seed = h["Seed"].dropna().iloc[0]
        h = h[h["Seed"] == seed]
    if metric is None:
        if "macro_ap" in h and "micro_f1_tuned" in h and h["micro_f1_tuned"].notna().any():
            metric = "macro_ap"  # ST2
        elif "pos_f1_tuned" in h and h["pos_f1_tuned"].notna().any():
            metric = "pos_f1_tuned"  # ST1 runs that log it are selected by positive-class F1 (run_det_v2 default)
        else:
            metric = "macro_f1_tuned"  # first V2 ST1 runs
    panels = [(metric, f"Valid {metric} (selection criterion)"), ("train_loss", "Train loss"),
              ("mean_prob", "Mean p on valid")]
    models = [m for m in MODEL_ORDER if m in set(h["Model"])]

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))
    palette = dict(zip(models, sns.color_palette("tab10", len(models))))
    for ax, (col, ttl) in zip(axes, panels):
        if col not in h:
            ax.set_visible(False)
            continue
        for m in models:
            hm = h[h["Model"] == m].sort_values("epoch")
            ax.plot(hm["epoch"], hm[col], marker="o", ms=3, label=m, color=palette[m],
                    ls="--" if m.startswith("mono_") else "-")
            best = hm["Best_Epoch"].dropna()
            if len(best):
                b = hm[hm["epoch"] == best.iloc[0]]
                ax.scatter(b["epoch"], b[col], marker="*", s=160, color=palette[m], edgecolor="black", zorder=5)
        ax.set_title(ttl, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    axes[0].legend(fontsize=8, ncol=2)
    fig.suptitle(f"{label + ': ' if label else ''}training history{f' (seed {seed})' if seed is not None else ''}"
                 " — star = selected epoch",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    _finish(fig, save_path, show)


def plot_threshold_analysis(thresholds: pd.DataFrame, save_dir=None, show=True, heatmap=True, label=""):
    """
    Threshold analysis from learned_thresholds.csv (V1 or V2, ST1 or ST2).
    ST2: threshold heatmap (model x technique, mean over seeds) + threshold vs number of positives on valid.
    ST1: threshold per model (bars, SD over seeds).
    """
    th = thresholds.copy()
    save_dir = Path(save_dir) if save_dir is not None else None
    models = [m for m in MODEL_ORDER if m in set(th["Model"])]
    sns.set_theme(style="whitegrid")

    if "Class" not in th:  # ST1
        stats = th.groupby("Model")["Threshold"].agg(["mean", "std"]).reindex(models)
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.bar(stats.index, stats["mean"], yerr=stats["std"].fillna(0), capsize=4, color="#1ca39f")
        ax.axhline(V1_THRESHOLD, ls="--", color="#24626d", label=f"V1 (fixed threshold {V1_THRESHOLD})")
        ax.set_ylabel("Threshold (tuned on valid)")
        ax.set_title("ST1: selected detector threshold per model", fontweight="bold")
        ax.tick_params(axis="x", rotation=35)
        ax.legend()
        _finish(fig, save_dir / "thresholds_det.png" if save_dir else None, show)
        return

    if "Val_Positives" not in th or th["Val_Positives"].isna().all():
        print(f"[skipped] {label or 'thresholds'}: no Val_Positives column (older learned_thresholds.csv format)")
        return
    agg = th.groupby(["Model", "Class"]).agg(Threshold=("Threshold", "mean"),
                                             Val_Positives=("Val_Positives", "mean"),
                                             Method=("Method", "first")).reset_index()
    class_order = agg.groupby("Class")["Val_Positives"].mean().sort_values(ascending=False).index
    mat = agg.pivot(index="Class", columns="Model", values="Threshold").reindex(index=class_order, columns=models)

    prefix = f"{label}: " if label else ""
    if heatmap:
        fig, ax = plt.subplots(figsize=(13, 10))
        sns.heatmap(mat, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=max(0.5, float(np.nanmax(mat.values))),
                    linewidths=0.8, linecolor="white", cbar_kws={"label": "Threshold"}, ax=ax, annot_kws={"size": 8})
        ax.set_title(f"{prefix}per-label thresholds (V1 = fixed {V1_THRESHOLD})", fontsize=14, fontweight="bold")
        ax.set_ylabel("Technique (by number of positives on valid)")
        ax.tick_params(axis="x", rotation=35)
        _finish(fig, save_dir / "thresholds_heatmap.png" if save_dir else None, show)

    agg["Model_Type"] = np.where(agg["Model"].str.startswith("joint_"), "Joint", "Mono")
    agg["Method_Group"] = np.where(agg["Method"].astype(str).str.startswith("per_label"), "per label",
                                   "shared threshold / fallback")
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.scatterplot(data=agg[agg["Val_Positives"] > 0], x="Val_Positives", y="Threshold", hue="Model_Type",
                    style="Method_Group", palette={"Mono": "#eb4d4c", "Joint": "#1ca39f"}, alpha=0.8, s=60, ax=ax)
    ax.axhline(V1_THRESHOLD, color="#24626d", ls="--", lw=1.2, label=f"V1 ({V1_THRESHOLD})")
    ax.set_xscale("log")
    ax.set_xlabel("Positives on valid (log scale)")
    ax.set_ylabel("Threshold")
    ax.set_title(f"{prefix}threshold vs class frequency", fontweight="bold")
    ax.legend()
    _finish(fig, save_dir / "threshold_vs_frequency.png" if save_dir else None, show)


def generate_plots(path, output_dir=None, show=False):
    """
    Full set of plots for one experiment (CSV file, seed directory or directory with seed_*):
    bar_plot.png, heatmaps.png, training_history_seed*.png (V2), thresholds_*.png.
    Default output directory: <path>/plots/.
    """
    path = Path(path)
    out = Path(output_dir) if output_dir else (path.parent if path.is_file() else path) / "plots"
    out.mkdir(parents=True, exist_ok=True)
    ev = load_evaluations(path)
    task = "Detection" if is_detection(ev) else "Classification"
    name = path.parent.name if path.is_file() else path.name
    plot_evaluations(ev, title=f"{task} on (BG, PL, RU) — {name}", save_path=out / "bar_plot.png", show=show)
    plot_all_evaluation_matrices(ev, title=f"{task} Evaluation Matrices — {name}", save_path=out / "heatmaps.png",
                                 show=show)
    if path.is_dir():
        try:
            hist = load_training_history(path)
            for seed in (hist["Seed"].dropna().unique().tolist() or [None]):
                plot_training_history(hist, seed=seed, show=show,
                                      save_path=out / f"training_history{'' if seed is None else f'_seed{seed}'}.png")
        except FileNotFoundError:
            pass
        try:
            plot_threshold_analysis(load_thresholds(path), save_dir=out, show=show)
        except FileNotFoundError:
            pass
    return out


# =============================================================================
# 2. Comparisons of several approaches (e.g. TF-IDF vs V1 vs V2 BCE vs V2 ASL)
# =============================================================================
def summarize_seeds(df: pd.DataFrame, configs=None, metrics=None, set_name="Test") -> pd.DataFrame:
    """Table: Approach x Config x Metric -> 'mean ± sd' (and number of seeds)."""
    configs = configs or TASK_CONFIGS
    metrics = metrics or MAIN_METRICS
    sub = df[(df["Target"] == "Overall") & (df["Set"] == set_name) & (df["Language"].isin(configs))
             & (df["Metric"].isin(metrics))]
    s = _seed_mean_std(sub, ["Approach", "Language", "Metric"])
    s["Config"] = s["Language"].map(SHORT_NAMES).fillna(s["Language"])
    s["Value"] = s.apply(lambda r: f"{r['mean']:.4f} ± {r['std']:.4f}" if r["n"] > 1 else f"{r['mean']:.4f}", axis=1)
    tab = s.pivot_table(index=["Approach", "Config"], columns="Metric", values="Value", aggfunc="first",
                        observed=True)
    n = s.groupby(["Approach", "Config"], observed=True)["n"].max()
    tab["Seeds"] = n
    order = pd.MultiIndex.from_product([_approaches(df), [SHORT_NAMES.get(c, c) for c in configs]],
                                       names=["Approach", "Config"])
    tab = tab.reindex(order).dropna(how="all")
    return tab[[m for m in metrics if m in tab.columns] + ["Seeds"]]


def show_main_comparison_table(df: pd.DataFrame, configs=None, set_name="Test"):
    """Means (over seeds) on the target set + Δ Macro-F1 vs Independent + Val − Test (validation optimism)."""
    configs = configs or TASK_CONFIGS
    sub = df[(df["Target"] == "Overall") & (df["Language"].isin(configs)) & (df["Metric"].isin(MAIN_METRICS))]
    s = _seed_mean_std(sub, ["Approach", "Language", "Metric", "Set"])
    s["Config"] = s["Language"].map(SHORT_NAMES).fillna(s["Language"])
    test = s[s["Set"] == set_name].pivot_table(index=["Approach", "Config"], columns="Metric", values="mean",
                                               observed=True)[MAIN_METRICS]
    sd = s[(s["Set"] == set_name) & (s["Metric"] == "Macro-F1")].set_index(["Approach", "Config"])["std"]
    test["Macro-F1 SD"] = sd
    base = test.xs(SHORT_NAMES[TASK_CONFIGS[0]], level="Config")["Macro-F1"] if SHORT_NAMES[TASK_CONFIGS[0]] in \
                                                                                test.index.get_level_values(
                                                                                    "Config") else None
    if base is not None:
        test["Δ Macro-F1 vs Indep."] = test["Macro-F1"] - test.index.get_level_values("Approach").map(base).astype(
            float)
    val = s[(s["Set"] == "Validation") & (s["Metric"] == "Macro-F1")].set_index(["Approach", "Config"])["mean"]
    test["Val − Test (Macro-F1)"] = val - test["Macro-F1"]
    order = pd.MultiIndex.from_product([_approaches(df), [SHORT_NAMES.get(c, c) for c in configs]],
                                       names=["Approach", "Config"])
    test = test.reindex(order).dropna(how="all")
    signed = [c for c in ["Δ Macro-F1 vs Indep.", "Val − Test (Macro-F1)"] if c in test]
    return (test.style.format("{:.4f}").format("{:+.4f}", subset=signed)
            .background_gradient(cmap="YlGnBu", subset=MAIN_METRICS)
            .highlight_max(axis=0, subset=MAIN_METRICS, props="font-weight: bold; border: 2px solid #1b4f72;"))


def plot_approaches_comparison(df: pd.DataFrame, configs=None, metrics=("Macro-F1", "Micro-F1"), set_name="Test",
                               title=None, reference: dict = None, save_path=None, show=True):
    """
    Bars: approach x configuration; error bars = SD over seeds.
    reference -- {label: value} or {label: {metric: value}}: horizontal reference lines
                 (e.g. a trivial model).
    """
    configs = configs or TASK_CONFIGS
    sub = df[(df["Target"] == "Overall") & (df["Set"] == set_name) & (df["Language"].isin(configs))
             & (df["Metric"].isin(metrics))].copy()
    sub["Config"] = pd.Categorical(sub["Language"].map(SHORT_NAMES).fillna(sub["Language"]),
                                   categories=[SHORT_NAMES.get(c, c) for c in configs], ordered=True)
    approaches = _approaches(sub)
    ymax = min(1.0, float(sub["Value"].max()) * 1.3 + 0.02) if len(sub) else 1.0
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, len(metrics), figsize=(10 * len(metrics), 6), sharey=True, squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        sns.barplot(data=sub[sub["Metric"] == metric], x="Config", y="Value", hue="Approach", hue_order=approaches,
                    palette="viridis", errorbar="sd", capsize=0.05, err_kws={"linewidth": 1}, ax=ax)
        for c in ax.containers:
            if hasattr(c, "datavalues"):
                ax.bar_label(c, fmt="%.3f", padding=3, fontsize=7, rotation=90)
        ax.set_title(f"{metric} ({set_name})", fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylim(0, ymax)
        ax.tick_params(axis="x", rotation=30)
        ax.get_legend().remove()
        for i, (lbl, val) in enumerate((reference or {}).items()):
            v = val.get(metric) if isinstance(val, dict) else val
            if v is not None:
                ax.axhline(v, ls="--", lw=1.3, color=["#c0392b", "#7f8c8d", "#8e44ad"][i % 3], label=lbl)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(handles), 7), bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(title or f"Comparison of approaches on (BG, PL, RU) — {set_name} (error bars = SD over seeds)",
                 fontsize=14, fontweight="bold", y=1.08)
    fig.tight_layout()
    _finish(fig, save_path, show)


def show_per_language_breakdown(df: pd.DataFrame, model_pattern="Joint Model (AR, BG, EN, PL, RU)",
                                metric="Macro-F1", set_name="Test"):
    """Model score on each language separately (mean over seeds), for each approach."""
    rows = [f"{model_pattern} -> {l}" for l in LANGS]
    sub = df[(df["Target"] == "Overall") & (df["Set"] == set_name) & (df["Metric"] == metric)
             & (df["Language"].isin(rows))].copy()
    sub["Eval Lang"] = sub["Language"].str.split(" -> ").str[1]
    piv = sub.pivot_table(index="Approach", columns="Eval Lang", values="Value", aggfunc="mean", observed=True)
    piv = piv.reindex(index=_approaches(df), columns=LANGS)
    piv["Mean (BG, PL, RU)"] = piv[["BG", "PL", "RU"]].mean(axis=1)
    return (piv.style.format("{:.4f}").background_gradient(cmap="YlGnBu", axis=0)
            .set_caption(f"{metric} per language ({set_name}) — {model_pattern}"))


# =============================================================================
# 3. Per-class analysis (ST2)
# =============================================================================
def _per_class(df, model_eval_name, set_name):
    sub = df[(df["Target"] != "Overall") & (df["Language"] == model_eval_name) & (df["Set"] == set_name)]
    return sub.groupby(["Approach", "Target", "Metric"], observed=True)["Value"].mean().reset_index()


def plot_per_class_f1_heatmap(df: pd.DataFrame, model_eval_name=TASK_CONFIGS[4], set_name="Test",
                              save_path=None, show=True):
    """F1 per technique (rows, by support) x approach; red = F1 equal to 0."""
    pc = _per_class(df, model_eval_name, set_name)
    support = pc[pc["Metric"] == "Support"].groupby("Target")["Value"].first().sort_values(ascending=False)
    mat = pc[pc["Metric"] == "F1-score"].pivot(index="Target", columns="Approach", values="Value")
    mat = mat.reindex(index=support.index, columns=[a for a in _approaches(df) if a in mat.columns])

    sns.set_theme(style="white")
    fig, ax = plt.subplots(figsize=(2.2 * mat.shape[1] + 5, 12))
    sns.heatmap(mat, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0, vmax=max(0.5, float(np.nanmax(mat.values))),
                linewidths=1, linecolor="white", cbar_kws={"label": "F1-score"},
                yticklabels=[f"{t} (n={int(support[t])})" for t in mat.index], ax=ax)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if mat.iloc[i, j] == 0:
                ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="#ffcccc", edgecolor="white"))
                ax.text(j + 0.5, i + 0.5, "0.000", ha="center", va="center", color="#900c3f", fontweight="bold")
    ax.set_title(f"F1 per technique ({set_name})\n{model_eval_name}", fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Technique (by support)")
    _finish(fig, save_path, show)


def analyze_undetected_classes(df: pd.DataFrame, model_eval_name=TASK_CONFIGS[4], set_name="Test",
                               f1_threshold=0.20):
    """How many classes have F1 = 0 and F1 ≥ threshold; mean/median class F1 per approach (mean over seeds)."""
    pc = _per_class(df, model_eval_name, set_name)
    piv = pc.pivot_table(index=["Approach", "Target"], columns="Metric", values="Value", observed=True).reset_index()
    rows = []
    for a in _approaches(df):
        d = piv[piv["Approach"] == a]
        if d.empty:
            continue
        dead = d[d["F1-score"] == 0]["Target"].tolist()
        rows.append({"Approach": a, "Classes": len(d), "Dead (F1 = 0)": len(dead),
                     f"Strong (F1 ≥ {f1_threshold})": int((d["F1-score"] >= f1_threshold).sum()),
                     "Mean Class F1": d["F1-score"].mean(), "Median Class F1": d["F1-score"].median(),
                     "Dead classes": ", ".join(dead) or "—"})
    f1 = piv.pivot(index="Target", columns="Approach", values="F1-score")
    print(f"Classes with F1 = 0 in ALL approaches: {f1[(f1 == 0).all(axis=1)].index.tolist()}")
    return (pd.DataFrame(rows).set_index("Approach").style
            .format({"Mean Class F1": "{:.4f}", "Median Class F1": "{:.4f}"})
            .background_gradient(cmap="YlGnBu", subset=["Mean Class F1", "Median Class F1"]))


def plot_class_delta_and_support(df: pd.DataFrame, approach_a, approach_b, model_eval_name=TASK_CONFIGS[4],
                                 set_name="Test", save_path=None, show=True):
    """Δ F1 per technique (A − B) and F1 vs support for both approaches."""
    pc = _per_class(df[df["Approach"].isin([approach_a, approach_b])], model_eval_name, set_name)
    piv = pc.pivot_table(index="Target", columns=["Approach", "Metric"], values="Value", observed=True)
    support = piv[(approach_a, "Support")]
    delta = (piv[(approach_a, "F1-score")] - piv[(approach_b, "F1-score")]).sort_values()

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(18, 9), gridspec_kw={"width_ratios": [1.3, 1]})
    axes[0].barh([f"{t} (n={int(support[t])})" for t in delta.index], delta.values,
                 color=["#eb4d4c" if v < 0 else "#1ca39f" for v in delta.values])
    axes[0].axvline(0, color="black", lw=1)
    axes[0].set_title(f"Δ F1: {approach_a} − {approach_b}", fontweight="bold")
    for a, color in zip([approach_a, approach_b], ["#1ca39f", "#34495e"]):
        sns.regplot(x=support.values, y=piv[(a, "F1-score")].values, ax=axes[1], label=str(a), color=color,
                    scatter_kws={"s": 50, "alpha": 0.8}, ci=None)
    axes[1].set_title("F1 vs support", fontweight="bold")
    axes[1].set_xlabel("Support (test)")
    axes[1].set_ylabel("F1-score")
    axes[1].legend()
    fig.suptitle(f"{model_eval_name} ({set_name})", fontweight="bold")
    fig.tight_layout()
    _finish(fig, save_path, show)


def plot_precision_recall_tradeoff(df: pd.DataFrame, approach_name, model_eval_name=TASK_CONFIGS[4],
                                   set_name="Test", save_path=None, show=True):
    """Precision and Recall per technique (sorted by F1)."""
    pc = _per_class(df[df["Approach"] == approach_name], model_eval_name, set_name)
    sub = pc.pivot(index="Target", columns="Metric", values="Value").sort_values("F1-score")
    y = np.arange(len(sub))
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.hlines(y, sub["Precision"], sub["Recall"], color="gray", alpha=0.5, lw=2)
    ax.scatter(sub["Precision"], y, color="#e67e22", label="Precision", s=60, zorder=3)
    ax.scatter(sub["Recall"], y, color="#2980b9", label="Recall", s=60, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{t} (F1={sub.loc[t, 'F1-score']:.2f}, n={int(sub.loc[t, 'Support'])})" for t in sub.index],
                       fontsize=8)
    ax.set_title(f"Precision vs Recall — {approach_name}\n{model_eval_name} ({set_name})", fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    _finish(fig, save_path, show)


# =============================================================================
# 4. Reference points, summary tables, ladder of fixes, EN/AR effect
# =============================================================================
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CONFIG_SHORT = {  # Joint configuration -> label of the added languages
    "BG, PL, RU": "Joint (BG, PL, RU)", "BG, EN, PL, RU": "+EN", "AR, BG, PL, RU": "+AR",
    "AR, BG, EN, PL, RU": "+EN+AR",
}


def _task_labels(data_dir=None, split="test"):
    """(y_st1, Y_st2, classes) for the BG+PL+RU target set, in the order used by the pipelines."""
    import ast
    data_dir = Path(data_dir or DATA_DIR)
    classes = sorted({t for l in LANGS for s in ["train", "valid", "test"]
                      for ts in pd.read_csv(data_dir / l / f"{s}.csv")["techniques"].apply(ast.literal_eval)
                      for t in ts})
    tech = pd.concat([pd.read_csv(data_dir / l / f"{split}.csv") for l in ["BG", "PL", "RU"]])["techniques"]
    tech = tech.apply(ast.literal_eval)
    Y = np.array([[int(c in ts) for c in classes] for ts in tech])
    return (Y.sum(axis=1) > 0).astype(int), Y, classes


def trivial_baselines(data_dir=None, split="test") -> dict:
    """Scores of trivial models on BG+PL+RU (reference points for plots and tables)."""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    y1, Y2, _ = _task_labels(data_dir, split)
    ones = np.ones_like(y1)
    return {
        # always-positive reference, all metrics of the ST1 table (pooled BG+PL+RU; per row label:
        # results/st1_always_positive/evaluations.csv from calculate_f1.py, EXPERIMENTS["st1"]["Always positive"])
        "ST1: always 1": {"Positive-F1": f1_score(y1, ones), "F1 (0)": f1_score(y1, ones, pos_label=0, zero_division=0),
                          "Macro-F1": f1_score(y1, ones, average="macro"),
                          "Precision (1)": precision_score(y1, ones), "Recall (1)": recall_score(y1, ones),
                          "Micro-F1": f1_score(y1, ones, average="micro"),
                          "Exact Match Ratio": accuracy_score(y1, ones),
                          "Accuracy": accuracy_score(y1, ones)},
        "ST2: all labels = 1": {"Macro-F1": f1_score(Y2, np.ones_like(Y2), average="macro", zero_division=0),
                                "Micro-F1": f1_score(Y2, np.ones_like(Y2), average="micro", zero_division=0)},
        "ST2: empty predictions": {"Macro-F1": 0.0, "Micro-F1": 0.0,
                                   "Exact Match Ratio": accuracy_score(Y2, np.zeros_like(Y2))},
    }


def pivot_by_config(df: pd.DataFrame, metric="Macro-F1", set_name="Test", configs=None) -> pd.DataFrame:
    """Approach (rows) x configuration (columns): 'mean ± SD' over seeds."""
    configs = configs or TASK_CONFIGS
    sub = df[(df["Target"] == "Overall") & (df["Set"] == set_name) & (df["Metric"] == metric)
             & (df["Language"].isin(configs))]
    s = _seed_mean_std(sub, ["Approach", "Language"])
    s["Config"] = s["Language"].map(SHORT_NAMES).fillna(s["Language"])
    s["cell"] = s.apply(lambda r: f"{r['mean']:.4f} ± {r['std']:.4f}" if r["n"] > 1 else f"{r['mean']:.4f}", axis=1)
    tab = s.pivot_table(index="Approach", columns="Config", values="cell", aggfunc="first", observed=True)
    return tab.reindex(index=[a for a in _approaches(df) if a in tab.index],
                       columns=[SHORT_NAMES.get(c, c) for c in configs if SHORT_NAMES.get(c, c) in tab.columns])


def plot_matrices_side_by_side(df: pd.DataFrame, approaches, metric="Macro-F1", set_name="Test",
                               save_path=None, show=True):
    """Transfer matrices (source model x evaluation language) for several approaches side by side (mean over seeds)."""
    approaches = [a for a in approaches if a in set(df["Approach"])]
    if not approaches:
        print("[no data] none of the approaches is available")
        return
    rows = LANGS + ["(BG, PL, RU)", "(BG, EN, PL, RU)", "(AR, BG, PL, RU)", "(AR, BG, EN, PL, RU)"]
    cols = LANGS + ["(BG, PL, RU)"]
    sns.set_theme(style="white")
    fig, axes = plt.subplots(1, len(approaches), figsize=(8 * len(approaches), 7), squeeze=False)
    for ax, a in zip(axes[0], approaches):
        sub = df[(df["Approach"] == a) & (df["Target"] == "Overall") & (df["Set"] == set_name)
                 & (df["Metric"] == metric)]
        s = _seed_mean_std(sub, ["Language"])
        parsed = s["Language"].map(parse_language_label)
        s["Src"], s["Tgt"] = parsed.str[0], parsed.str[1]
        mat = s.pivot_table(index="Src", columns="Tgt", values="mean").reindex(index=rows, columns=cols)
        sns.heatmap(mat, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0, vmax=1, cbar=False, linewidths=1.2,
                    linecolor="white", mask=mat.isna(), ax=ax, annot_kws={"size": 10})
        ax.set_facecolor("#e0e0e0")
        ax.set_title(str(a), fontsize=14, fontweight="bold")
        ax.set_xlabel("Evaluation language")
        ax.set_ylabel("Model (training)")
        ax.tick_params(axis="x", rotation=35)
        ax.tick_params(axis="y", rotation=0)
    fig.suptitle(f"Cross-lingual transfer — {metric} ({set_name})", fontsize=16, fontweight="bold")
    fig.tight_layout()
    _finish(fig, save_path, show)


def plot_fix_ladder(df: pd.DataFrame, steps, references=None, config=TASK_CONFIGS[4], metric="Macro-F1",
                    set_name="Test", baselines: dict = None, title=None, ax=None, save_path=None, show=True):
    """
    "Ladder of fixes": consecutive variants (steps) as bars (mean ± SD), Δ vs the previous step above each bar;
    references (e.g. TF-IDF) and baselines (e.g. a trivial model) as horizontal lines.
    """
    sub = df[(df["Target"] == "Overall") & (df["Set"] == set_name) & (df["Metric"] == metric)
             & (df["Language"] == config)]
    s = _seed_mean_std(sub, ["Approach"]).set_index("Approach")
    steps = [a for a in steps if a in s.index]
    own_fig = ax is None
    if own_fig:
        sns.set_theme(style="whitegrid")
        fig, ax = plt.subplots(figsize=(2.2 * max(len(steps), 2) + 4, 5.5))
    x = np.arange(len(steps))
    means, sds = s.loc[steps, "mean"].to_numpy(), s.loc[steps, "std"].to_numpy()
    ax.bar(x, means, yerr=sds, capsize=4, color=sns.color_palette("crest", len(steps)))
    for i, m in enumerate(means):
        txt = f"{m:.3f}" + ("" if i == 0 else f"\n({m - means[i - 1]:+.3f})")
        ax.text(i, m + (sds[i] if len(sds) else 0) + 0.005, txt, ha="center", va="bottom", fontsize=9)
    lines = [(r, s.loc[r, "mean"]) for r in (references or []) if r in s.index] + list((baselines or {}).items())
    for i, (lbl, v) in enumerate(lines):
        ax.axhline(v, ls="--", lw=1.3, color=sns.color_palette("Set1", 9)[i % 9], label=f"{lbl} ({v:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels(steps, rotation=20, ha="right")
    ax.set_ylabel(f"{metric} ({set_name})")
    top = max([*means, *[v for _, v in lines]] or [1])
    ax.set_ylim(0, min(1.0, top * 1.35 + 0.02))
    ax.set_title(title or f"Ladder of fixes — {SHORT_NAMES.get(config, config)}", fontweight="bold")
    if lines:
        ax.legend(loc="upper left", fontsize=9)
    if own_fig:
        fig.tight_layout()
        _finish(fig, save_path, show)


def aux_language_effect(df: pd.DataFrame, approaches=None, metric="Macro-F1", set_name="Test") -> pd.DataFrame:
    """
    Δ of the metric for Joint +EN / +AR / +EN+AR vs Joint (BG, PL, RU), separately for BG, PL, RU and BG+PL+RU.
    Δ is computed within the same seed, then mean ± SD over seeds.
    """
    approaches = approaches or _approaches(df)
    base_cfg = "BG, PL, RU"
    targets = {"BG": "BG", "PL": "PL", "RU": "RU", "BG+PL+RU": "(BG, PL, RU)"}
    sub = df[(df["Target"] == "Overall") & (df["Set"] == set_name) & (df["Metric"] == metric)].copy()
    sub["SeedKey"] = sub["Seed"].astype(str)
    rows = []
    for a in approaches:
        sa = sub[sub["Approach"] == a]
        for cfg, added in CONFIG_SHORT.items():
            if cfg == base_cfg:
                continue
            for tname, tlabel in targets.items():
                v = sa[sa["Language"] == f"Joint Model ({cfg}) -> {tlabel}"].set_index("SeedKey")["Value"]
                b = sa[sa["Language"] == f"Joint Model ({base_cfg}) -> {tlabel}"].set_index("SeedKey")["Value"]
                d = (v - b).dropna()
                if len(d):
                    rows.append({"Approach": a, "Added": added, "Target": tname, "Delta": d.mean(),
                                 "SD": d.std() if len(d) > 1 else 0.0, "Seeds": len(d)})
    return pd.DataFrame(rows)


def plot_aux_language_effect(df: pd.DataFrame, approaches=None, metric="Macro-F1", set_name="Test",
                             save_path=None, show=True):
    """Δ bars (added EN/AR vs Joint BG,PL,RU) per target language; one panel per approach."""
    eff = aux_language_effect(df, approaches, metric, set_name)
    if eff.empty:
        print("[no data] no Joint configurations to compare")
        return eff
    approaches = [a for a in (approaches or _approaches(df)) if a in set(eff["Approach"])]
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, len(approaches), figsize=(5.5 * len(approaches), 4.8), sharey=True, squeeze=False)
    added_order, tgt_order = ["+EN", "+AR", "+EN+AR"], ["BG", "PL", "RU", "BG+PL+RU"]
    colors = dict(zip(added_order, ["#3498db", "#e67e22", "#8e44ad"]))
    w = 0.26
    for ax, a in zip(axes[0], approaches):
        e = eff[eff["Approach"] == a]
        for j, add in enumerate(added_order):
            ee = e[e["Added"] == add].set_index("Target").reindex(tgt_order)
            ax.bar(np.arange(len(tgt_order)) + (j - 1) * w, ee["Delta"], w, yerr=ee["SD"], capsize=3,
                   color=colors[add], label=add)
        ax.axhline(0, color="black", lw=1)
        ax.set_xticks(np.arange(len(tgt_order)))
        ax.set_xticklabels(tgt_order)
        ax.set_title(str(a), fontweight="bold")
    axes[0, 0].set_ylabel(f"Δ {metric} vs Joint (BG, PL, RU)")
    axes[0, 0].legend(title="Added data")
    fig.suptitle(f"Does the EN / AR data help? ({set_name})", fontsize=14, fontweight="bold")
    fig.tight_layout()
    _finish(fig, save_path, show)
    return eff


def compare_pairs(df: pd.DataFrame, pairs, metric="Macro-F1", set_name="Test") -> pd.DataFrame:
    """
    Summary of the effects of ideas: pairs = [(description, (approach_A, config_A), (approach_B, config_B)), ...].
    Δ = A − B; if both have the same seeds, the difference is paired, otherwise it is the difference of means.
    """
    sub = df[(df["Target"] == "Overall") & (df["Set"] == set_name) & (df["Metric"] == metric)].copy()
    sub["SeedKey"] = sub["Seed"].astype(str)

    def vals(a, c):
        return sub[(sub["Approach"] == a) & (sub["Language"] == c)].set_index("SeedKey")["Value"]

    rows = []
    for label, (a1, c1), (a2, c2) in pairs:
        v1, v2 = vals(a1, c1), vals(a2, c2)
        if v1.empty or v2.empty:
            rows.append({"Idea": label, "A": None, "B": None, "Δ (A − B)": None, "SD Δ": None,
                         "Seeds": 0, "Status": "no results"})
            continue
        paired = (v1 - v2).dropna()
        d = paired if len(paired) else pd.Series([v1.mean() - v2.mean()])
        rows.append({"Idea": label, "A": v1.mean(), "B": v2.mean(), "Δ (A − B)": d.mean(),
                     "SD Δ": d.std() if len(d) > 1 else None, "Seeds": len(d), "Status": ""})
    return pd.DataFrame(rows).set_index("Idea")


def best_configs(df: pd.DataFrame, metric="Macro-F1", set_name="Test", configs=None) -> pd.DataFrame:
    """For each approach: the best configuration (mean over seeds) and its score ± SD."""
    configs = configs or TASK_CONFIGS
    sub = df[(df["Target"] == "Overall") & (df["Set"] == set_name) & (df["Metric"] == metric)
             & (df["Language"].isin(configs))]
    s = _seed_mean_std(sub, ["Approach", "Language"])
    best = s.loc[s.groupby("Approach", observed=True)["mean"].idxmax()]
    best["Config"] = best["Language"].map(SHORT_NAMES)
    return best.set_index("Approach")[["Config", "mean", "std", "n"]].rename(
        columns={"mean": metric, "std": "SD", "n": "Seeds"}).reindex(
        [a for a in _approaches(df) if a in set(best["Approach"])])


def cost_table(run_dirs: dict, df: pd.DataFrame = None, config=TASK_CONFIGS[4], metric="Macro-F1") -> pd.DataFrame:
    """Training time (9 models, mean per seed), peak VRAM, hardware and the score for one configuration."""
    rows = []
    for name, path in run_dirs.items():
        try:
            rt = _load_csv_over_seeds(path, "runtime_metrics.csv")
        except FileNotFoundError:
            continue
        tr = rt[rt["Phase"] == "train"]
        # runs without seed_* folders have Seed = None -> group them as one run (groupby drops NaN keys)
        per_seed = tr.groupby(tr["Seed"].astype(object).fillna("single").astype(str))["Time_Sec"].sum() / 60
        row = {"Approach": name, "Training [min / seed]": per_seed.mean(),
               "VRAM peak [GB]": rt["VRAM_Peak_MB"].max() / 1024,
               "Device": str(rt["Device"].iloc[0]).replace("NVIDIA ", "")}
        if df is not None:
            # the approach with the same name or its variants, e.g. "FT V1" -> "FT V1 (th=0.3)", "FT V1 (tuned th)";
            # with several variants we take the best one (mean over seeds)
            a = df["Approach"].astype(str)
            sub = df[((a == name) | a.str.startswith(name + " (")) & (df["Language"] == config)
                     & (df["Metric"] == metric) & (df["Set"] == "Test") & (df["Target"] == "Overall")]
            means = sub.groupby(sub["Approach"].astype(str))["Value"].mean()
            row[f"{metric} ({SHORT_NAMES.get(config, config)})"] = means.max() if len(means) else None
            row["Variant"] = means.idxmax() if len(means) else None
        rows.append(row)
    return pd.DataFrame(rows).set_index("Approach")


# =============================================================================
# 5. ST1 decision rules (V1 and V2): results, predictions, bootstrap, parameters
# =============================================================================
ST1_RULE_SOURCES = {  # method: (V2 subdirectory, V1 directory in results/, CSV file, NPZ file, key suffix)
    "(a) Detector": ("rules", "st1_rules_xlm_finetune", "evaluations_a.csv", "predictions_abc.npz", "a"),
    "(b) Derived from ST2": ("rules", "st1_rules_xlm_finetune", "evaluations_b.csv", "predictions_abc.npz", "b"),
    "(c) Hard OR (a OR b)": ("rules", "st1_rules_xlm_finetune", "evaluations_c.csv", "predictions_abc.npz", "c"),
    "Selective OR": ("selective_or", "st1_selective_or_xlm_finetune", "evaluations_selective_or.csv",
                     "predictions_selective_or.npz", "sel_or"),
    "Blend (Max)": ("prob_blending", "st1_prob_blending_xlm_finetune", "evaluations_prob_blending_max.csv",
                    "predictions_prob_blending_max.npz", "pred"),
    "Blend (Noisy-OR)": ("prob_blending", "st1_prob_blending_xlm_finetune", "evaluations_prob_blending_noisy_or.csv",
                         "predictions_prob_blending_noisy_or.npz", "pred"),
}
ST1_MODELS = {"independent": TASK_CONFIGS[0], "joint_BG_PL_RU": TASK_CONFIGS[1], "joint_BG_EN_PL_RU": TASK_CONFIGS[2],
              "joint_AR_BG_PL_RU": TASK_CONFIGS[3], "joint_AR_BG_EN_PL_RU": TASK_CONFIGS[4]}


def _st1_locations(source, version):
    """List of (seed, {method: directory}) for ST1 rule results of V1 (results/) or V2 (st1_v2_*/seed_*)."""
    source = Path(source)
    if version == "v1":
        flat = {m: source / v1 for m, (_, v1, *_rest) in ST1_RULE_SOURCES.items()}
        # re-run V1 rules: results/st1_rules_xlm_finetune/seed_<S>/ etc.; archived V1: flat folders
        seeds = sorted({s for d in flat.values() for s, sd in _seed_dirs(d) if s is not None}, key=str)
        if not seeds:
            return [(None, flat)]
        return [(s, {m: d / f"seed_{s}" for m, d in flat.items()}) for s in seeds]
    return [(seed, {m: d / v2 for m, (v2, *_rest) in ST1_RULE_SOURCES.items()}) for seed, d in _seed_dirs(source)]


def load_st1_rules(source, version="v2", prefix="") -> pd.DataFrame:
    """Results of all ST1 rules (evaluations.csv format) in one DataFrame; Approach = prefix + method."""
    frames = []
    for seed, locs in _st1_locations(source, version):
        for m, d in locs.items():
            f = d / ST1_RULE_SOURCES[m][2]
            if f.exists():
                x = pd.read_csv(f)
                x["Seed"], x["Approach"] = seed, f"{prefix}{m}"
                frames.append(x)
    if not frames:
        raise FileNotFoundError(f"No ST1 rule results in {source}")
    df = pd.concat(frames, ignore_index=True)
    order = [f"{prefix}{m}" for m in ST1_RULE_SOURCES if f"{prefix}{m}" in set(df["Approach"])]
    df["Approach"] = pd.Categorical(df["Approach"], categories=order, ordered=True)
    return df


def load_st1_test_predictions(source, version="v2") -> dict:
    """{(method, model, seed): prediction vector on test BG+PL+RU}; Independent = concatenated mono BG/PL/RU."""
    out = {}
    for seed, locs in _st1_locations(source, version):
        for m, d in locs.items():
            f = d / ST1_RULE_SOURCES[m][3]
            if not f.exists():
                continue
            z, suf = np.load(f), ST1_RULE_SOURCES[m][4]
            for model in ST1_MODELS:
                if model == "independent":
                    keys = [f"mono_{l}__eval_{l}__test__{suf}" for l in ["BG", "PL", "RU"]]
                else:
                    keys = [f"{model}__pooled_task__test__{suf}"]
                if all(k in z.files for k in keys):
                    out[(m, model, seed)] = np.concatenate([z[k] for k in keys]).astype(int)
    return out


def _macro_f1_binary_batch(Y, P):
    """Macro-F1 (classes 0 and 1) for many vectors at once: Y, P of shape (B, n)."""
    tp = (Y & P).sum(1);
    tn = (~Y & ~P).sum(1);
    fp = (~Y & P).sum(1);
    fn = (Y & ~P).sum(1)
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    f0 = np.where(2 * tn + fp + fn > 0, 2 * tn / np.maximum(2 * tn + fp + fn, 1), 0.0)
    return (f1 + f0) / 2


def _pos_f1_binary_batch(Y, P):
    """F1 of the positive class (official ST1 metric) for many vectors at once: Y, P of shape (B, n)."""
    tp = (Y & P).sum(1);
    fp = (~Y & P).sum(1);
    fn = (Y & ~P).sum(1)
    return np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)


# metric argument of bootstrap_rule_deltas -> (name used in the evaluation CSVs, batch function)
BOOTSTRAP_METRICS = {"positive": ("Positive-F1", _pos_f1_binary_batch), "macro": ("Macro-F1", _macro_f1_binary_batch)}


def select_rules_on_validation(rules: pd.DataFrame, metric="Positive-F1") -> pd.DataFrame:
    """
    The ST1 rule chosen on VALIDATION for each model configuration (BG+PL+RU pooled task rows):
    highest validation `metric`, mean over seeds. Ties go to the earlier rule in ST1_RULE_SOURCES order
    ((a) Detector first = the simplest). Test values are shown for the chosen rule only as information.
    `rules` = load_st1_rules(...) (evaluation CSVs; Positive-F1 rows exist in the re-run results).
    """
    df = rules[
        (rules["Target"] == "Overall") & (rules["Metric"] == metric) & rules["Language"].isin(ST1_MODELS.values())]
    if df.empty:
        raise ValueError(f"No '{metric}' rows in the rule results -- results from before the re-run have no "
                         f"Positive-F1 rows (use metric='Macro-F1', or results/st1_positive_f1 from calculate_f1.py)")
    agg = (df.groupby(["Language", "Approach", "Set"], observed=True)["Value"]
           .agg(["mean", "std", "count"]).reset_index())
    val, test = agg[agg["Set"] == "Validation"], agg[agg["Set"] == "Test"].set_index(["Language", "Approach"])
    rows = []
    for cfg in ST1_MODELS.values():
        v = val[val["Language"] == cfg]
        if v.empty:
            continue
        v = v.sort_values("Approach", kind="stable")  # categorical order = ST1_RULE_SOURCES order
        best = v.loc[v["mean"].idxmax()]  # idxmax returns the first maximum -> earlier (simpler) rule on ties
        det = v[v["Approach"].astype(str).str.endswith("(a) Detector")]
        t = test.loc[(cfg, best["Approach"])] if (cfg, best["Approach"]) in test.index else None
        rows.append({"Model": SHORT_NAMES[cfg], "Selected rule": best["Approach"],
                     f"Val {metric}": best["mean"], "Val SD": best["std"],
                     f"Val Δ vs (a)": best["mean"] - det["mean"].iloc[0] if len(det) else np.nan,
                     f"Test {metric}": None if t is None else t["mean"], "Test SD": None if t is None else t["std"],
                     "Seeds": int(best["count"])})
    return pd.DataFrame(rows)


def bootstrap_rule_deltas(preds: dict, y=None, baseline="(a) Detector", n_boot=2000, seed=0,
                          metric="positive", selected: pd.DataFrame = None) -> pd.DataFrame:
    """
    Δ `metric` of each rule vs `baseline` (same model, same seed), averaged over seeds;
    95% confidence interval from a sentence-level bootstrap (same samples for both rules), p = P(Δ ≤ 0).
      metric   -- "positive" (F1 of class 1, official ST1 metric; default) or "macro" (Macro-F1 over classes 0/1),
      selected -- output of select_rules_on_validation(); adds a "Selected on valid" column.
    The bootstrap is POOLED over the BG+PL+RU test sentences (one resample of the concatenated task test set),
    so the interval is for the pooled metric, not for the mean of the per-language scores.
    The rule is chosen on validation; the interval only shows whether its gain over `baseline` is real.
    """
    name, f = BOOTSTRAP_METRICS[metric]
    if y is None:
        y, _, _ = _task_labels()
    y = np.asarray(y).astype(bool)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (n_boot, len(y)))
    Yb = y[idx]
    methods = list(dict.fromkeys(m for m, _, _ in preds))
    chosen = {} if selected is None else dict(zip(selected["Model"], selected["Selected rule"].astype(str)))
    rows = []
    for model in ST1_MODELS:
        seeds = sorted({s for (m, mo, s) in preds if mo == model and m == baseline}, key=str)
        short = SHORT_NAMES[ST1_MODELS[model]]
        for m in methods:
            if m == baseline:
                continue
            pairs = [(preds[(m, model, s)], preds[(baseline, model, s)]) for s in seeds if (m, model, s) in preds]
            if not pairs:
                continue
            boot = np.mean([f(Yb, pm.astype(bool)[idx]) - f(Yb, pa.astype(bool)[idx]) for pm, pa in pairs], axis=0)
            point = np.mean([f(y[None], pm.astype(bool)[None])[0] - f(y[None], pa.astype(bool)[None])[0]
                             for pm, pa in pairs])
            lo, hi = np.percentile(boot, [2.5, 97.5])
            row = {"Model": short, "Rule": m, f"Δ {name}": point,
                   "CI 2.5%": lo, "CI 97.5%": hi, "P(Δ ≤ 0)": (boot <= 0).mean(), "Seeds": len(pairs),
                   "Significant": "yes" if lo > 0 or hi < 0 else "no"}
            if selected is not None:
                row["Selected on valid"] = "yes" if chosen.get(short, "").endswith(m) else ""
            rows.append(row)
    return pd.DataFrame(rows)


def plot_rule_pr(preds: dict, y=None, models=("independent", "joint_BG_PL_RU", "joint_AR_BG_EN_PL_RU"),
                 title="", save_path=None, show=True):
    """Precision vs Recall of class 1 for each rule (mean over seeds), one panel per model."""
    from sklearn.metrics import precision_score, recall_score
    if y is None:
        y, _, _ = _task_labels()
    methods = list(dict.fromkeys(m for m, _, _ in preds))
    markers = dict(zip(methods, ["o", "s", "^", "D", "P", "X", "v"]))
    sns.set_theme(style="whitegrid")
    models = [m for m in models if any(k[1] == m for k in preds)]
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5.5), sharex=True, sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models):
        for m in methods:
            pr = [(precision_score(y, v, zero_division=0), recall_score(y, v)) for (mm, mo, s), v in preds.items()
                  if mm == m and mo == model]
            if pr:
                p, r = np.mean(pr, axis=0)
                ax.scatter(r, p, s=110, marker=markers[m], label=m, edgecolor="black")
        ax.axhline(np.mean(y), ls=":", color="gray", label="precision of 'always 1'")
        ax.set_title(SHORT_NAMES[ST1_MODELS[model]], fontweight="bold")
        ax.set_xlabel("Recall (class 1)")
    axes[0, 0].set_ylabel("Precision (class 1)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.08))
    fig.suptitle(title or "ST1 rules: precision vs recall (test)", fontweight="bold", y=1.12)
    fig.tight_layout()
    _finish(fig, save_path, show)


def load_st1_params(source, version="v2") -> tuple:
    """(blending parameters, Selective OR thresholds) selected on valid; Seed column."""
    blend, selor = [], []
    for seed, locs in _st1_locations(source, version):
        for agg in ["max", "noisy_or"]:
            f = locs["Blend (Max)"] / f"selected_blend_params_{agg}.csv"
            if f.exists():
                blend.append(pd.read_csv(f).assign(Seed=seed))
        f = locs["Selective OR"] / "selected_thresholds_or.csv"
        if f.exists():
            selor.append(pd.read_csv(f).assign(Seed=seed))
    cat = lambda x: pd.concat(x, ignore_index=True) if x else pd.DataFrame()
    return cat(blend), cat(selor)


# =============================================================================
# CLI
# =============================================================================
def main(argv=None):
    p = argparse.ArgumentParser(description="Plots for experiment results (V1/V2).")
    p.add_argument("paths", nargs="*", help="experiment / seed directories or evaluations.csv files")
    p.add_argument("--compare", nargs="+", metavar="NAME=PATH",
                   help="compare approaches: CSV table + bar plot")
    p.add_argument("--out", default=None, help="output directory (default: <path>/plots)")
    args = p.parse_args(argv)

    for path in args.paths:
        out = generate_plots(path, output_dir=Path(args.out) / Path(path).name if args.out else None, show=False)
        print(f"[OK] {path} -> {out}")

    if args.compare:
        exps = dict(item.split("=", 1) for item in args.compare)
        df = load_experiments(exps)
        out = Path(args.out or "plots_compare")
        out.mkdir(parents=True, exist_ok=True)
        summarize_seeds(df).to_csv(out / "summary_test.csv")
        plot_approaches_comparison(df, save_path=out / "approaches_comparison.png", show=False)
        if not is_detection(df):
            plot_per_class_f1_heatmap(df, save_path=out / "per_class_f1.png", show=False)
        print(f"[OK] comparison -> {out}")
    if not args.paths and not args.compare:
        p.print_help()


if __name__ == "__main__":
    sys.exit(main())
