"""
report_tables -- per-language view of the results for the analysis notebooks (notebooks/).

The report gives headline numbers per language (BG / PL / RU) and their unweighted mean,
not the pooled BG+PL+RU score. This module turns the evaluations loaded by `plots_v2.load_experiments` into
that view, so the existing tables and plots of `plots_v2` can be reused unchanged:

    df   = load_experiments(...)              # pooled rows + per-language rows, all seeds
    mean = lang_mean_view(df)                 # rows "<config> -> (BG, PL, RU)" now hold mean(BG, PL, RU) per seed
    per_language_table(df, "Macro-F1")        # Approach x Config -> BG | PL | RU | Mean, "mean ± SD" over seeds

Per-language rows used for each configuration:
    Independent (BG/PL/RU)  -> the monolingual in-domain rows "BG -> BG", "PL -> PL", "RU -> RU"
    Joint (...)             -> "Joint Model (...) -> BG" / "-> PL" / "-> RU"
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.plots_v2 import SHORT_NAMES, TASK_CONFIGS, _approaches

TASK_LANGS = ["BG", "PL", "RU"]
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _lang_row(config: str, lang: str) -> str:
    """Evaluation row that holds the score of `config` on one target language."""
    if config.startswith("Independent"):
        return f"{lang} -> {lang}"
    return f"{config.split(' -> ')[0]} -> {lang}"


def seed_key(seed: pd.Series) -> pd.Series:
    """Seed column as text; single deterministic runs (Seed = None) become "single" (pandas 3 keeps None as NA)."""
    return seed.astype(object).where(seed.notna(), "single").astype(str)


def report_missing(mapping: dict, label: str = "") -> None:
    """Prints the entries of a result registry that have no results yet, with paths relative to the project root."""
    from scripts.experiments import PROJECT_DIR, available
    have = available(mapping, verbose=False)
    for name, path in mapping.items():
        if name not in have:
            p = Path(path)
            rel = p.relative_to(PROJECT_DIR) if p.is_relative_to(PROJECT_DIR) else p
            print(f"[not computed yet] {label}{name}: {rel.as_posix()}")


def st1_metric(df: pd.DataFrame, preferred: str = "Positive-F1") -> str:
    """The official ST1 metric (positive-class F1) if the results contain it, otherwise Macro-F1 (older results)."""
    if (df["Metric"] == preferred).any():
        return preferred
    print(f"[note] no '{preferred}' rows in these results (first runs) -> showing Macro-F1 instead. "
          f"Re-run the training script or recompute with scripts/calculate_f1.py to get {preferred}.")
    return "Macro-F1"


def _per_language_long(df: pd.DataFrame, metric: str, set_name: str = "Test", configs=None) -> pd.DataFrame:
    """Long table: Approach, Config, Seed, Lang (BG/PL/RU/Mean), Value. Mean = unweighted mean of BG, PL, RU per seed."""
    configs = configs or TASK_CONFIGS
    sub = df[(df["Target"] == "Overall") & (df["Set"] == set_name) & (df["Metric"] == metric)]
    rows = []
    for cfg in configs:
        wanted = {_lang_row(cfg, l): l for l in TASK_LANGS}
        s = sub[sub["Language"].isin(wanted)].copy()
        if s.empty:
            continue
        s["Lang"] = s["Language"].map(wanted)
        s["Config"] = cfg
        rows.append(s[["Approach", "Config", "Seed", "Lang", "Value"]])
    if not rows:
        return pd.DataFrame(columns=["Approach", "Config", "Seed", "Lang", "Value"])
    long = pd.concat(rows, ignore_index=True)
    long["SeedKey"] = seed_key(long["Seed"])
    wide = long.pivot_table(index=["Approach", "Config", "SeedKey"], columns="Lang", values="Value",
                            observed=True).dropna(subset=TASK_LANGS)
    wide["Mean"] = wide[TASK_LANGS].mean(axis=1)
    out = wide.reset_index().melt(id_vars=["Approach", "Config", "SeedKey"], value_vars=TASK_LANGS + ["Mean"],
                                  var_name="Lang", value_name="Value")
    out["Approach"] = pd.Categorical(out["Approach"], categories=_approaches(df), ordered=True)
    return out


def per_language_table(df: pd.DataFrame, metric: str, set_name: str = "Test", configs=None,
                       as_text: bool = True) -> pd.DataFrame:
    """Approach x Config -> BG | PL | RU | Mean (mean ± SD over seeds; single runs without SD) + number of seeds."""
    configs = configs or TASK_CONFIGS
    long = _per_language_long(df, metric, set_name, configs)
    g = long.groupby(["Approach", "Config", "Lang"], observed=True)["Value"]
    s = g.agg(mean="mean", std="std", n="count").reset_index()
    s["std"] = s["std"].fillna(0.0)
    if as_text:
        s["cell"] = s.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}" if r["n"] > 1 else f"{r['mean']:.3f}", axis=1)
        tab = s.pivot_table(index=["Approach", "Config"], columns="Lang", values="cell", aggfunc="first", observed=True)
    else:
        tab = s.pivot_table(index=["Approach", "Config"], columns="Lang", values="mean", observed=True)
    tab["Seeds"] = s.groupby(["Approach", "Config"], observed=True)["n"].max()
    order = pd.MultiIndex.from_product([_approaches(df), configs], names=["Approach", "Config"])
    tab = tab.reindex(order).dropna(how="all")
    tab.index = tab.index.set_levels([SHORT_NAMES.get(c, c) for c in tab.index.levels[1]], level=1)
    return tab[[c for c in TASK_LANGS + ["Mean", "Seeds"] if c in tab.columns]]


def lang_mean_view(df: pd.DataFrame, metrics=None, configs=None) -> pd.DataFrame:
    """
    Copy of the evaluations in which every pooled configuration row ("<config>", Target Overall) is replaced by the
    unweighted mean of the BG, PL and RU scores of the same seed. The result has the same columns as `df`, so
    `plots_v2` functions (pivot_by_config, plot_approaches_comparison, plot_fix_ladder, compare_pairs, ...) can be
    applied to it directly and then show the per-language mean (D8) instead of the pooled score.
    Per-class rows and non-configuration rows are kept as they are.
    """
    configs = configs or TASK_CONFIGS
    metrics = metrics or sorted(df.loc[df["Target"] == "Overall", "Metric"].unique())
    frames = []
    for set_name in df["Set"].unique():
        for m in metrics:
            long = _per_language_long(df, m, set_name, configs)
            long = long[long["Lang"] == "Mean"]
            if long.empty:
                continue
            frames.append(pd.DataFrame({"Language": long["Config"], "Set": set_name, "Target": "Overall",
                                        "Metric": m, "Value": long["Value"], "Seed": long["SeedKey"],
                                        "Approach": long["Approach"].astype(str)}))
    keep = df[~((df["Target"] == "Overall") & df["Language"].isin(configs) & df["Metric"].isin(metrics))].copy()
    keep["Approach"] = keep["Approach"].astype(str)
    out = pd.concat([keep] + frames, ignore_index=True)
    out["Approach"] = pd.Categorical(out["Approach"], categories=_approaches(df), ordered=True)
    return out


def select_on_validation(df: pd.DataFrame, metric: str, configs=None) -> pd.DataFrame:
    """
    For each approach: the configuration with the highest validation score (mean of BG, PL, RU; mean over seeds),
    as in the report (D4, D8). Test scores of the chosen configuration are shown for information only.
    """
    configs = configs or TASK_CONFIGS
    val = per_language_table(df, metric, "Validation", configs, as_text=False)
    test = per_language_table(df, metric, "Test", configs, as_text=False)
    test_sd = _per_language_long(df, metric, "Test", configs)
    test_sd = test_sd[test_sd["Lang"] == "Mean"].groupby(["Approach", "Config"], observed=True)["Value"].std()
    rows = []
    for a in _approaches(df):
        if a not in val.index.get_level_values(0):
            continue
        v = val.xs(a, level="Approach")["Mean"]
        cfg = v.idxmax()
        full = next(c for c in configs if SHORT_NAMES.get(c, c) == cfg)
        t = test.loc[(a, cfg)]
        rows.append({"Approach": a, "Chosen config (valid)": cfg, "Valid mean": v.max(),
                     "Margin to 2nd (valid)": v.max() - v.drop(cfg).max() if len(v) > 1 else np.nan,
                     "Test BG": t["BG"], "Test PL": t["PL"], "Test RU": t["RU"], "Test mean": t["Mean"],
                     "Test mean SD": test_sd.get((a, full), np.nan), "Seeds": int(t["Seeds"])})
    return pd.DataFrame(rows).set_index("Approach")


def _parse_techniques(path: Path) -> pd.Series:
    return pd.read_csv(path)["techniques"].apply(ast.literal_eval)


def f1_by_frequency_band(df: pd.DataFrame, config: str = TASK_CONFIGS[4], set_name: str = "Test",
                         bands=((0, 20, "<20"), (20, 100, "20–100"), (100, np.inf, ">100")),
                         data_dir=None) -> pd.DataFrame:
    """
    Mean per-technique F1 (ST2) by training-frequency band. Frequency = number of positive sentences in the
    BG+PL+RU training data (the target languages). Shows whether a method helps rare techniques or only frequent ones.
    """
    data_dir = Path(data_dir or DATA_DIR)
    counts = pd.Series([t for l in TASK_LANGS for ts in _parse_techniques(data_dir / l / "train.csv") for t in ts]
                       ).value_counts()
    sub = df[(df["Target"] != "Overall") & (df["Language"] == config) & (df["Set"] == set_name)
             & (df["Metric"] == "F1-score")]
    pc = sub.groupby(["Approach", "Target"], observed=True)["Value"].mean().reset_index()
    pc["Train count"] = pc["Target"].map(counts).fillna(0)
    labels = [b[2] for b in bands]
    pc["Band"] = pd.cut(pc["Train count"], [b[0] for b in bands] + [bands[-1][1]], right=False, labels=labels)
    tab = pc.pivot_table(index="Approach", columns="Band", values="Value", aggfunc="mean", observed=False)
    n = pc.drop_duplicates("Target")["Band"].value_counts().reindex(labels)
    tab.columns = [f"{b} (n={int(n[b])})" for b in tab.columns]
    tab["All 25"] = pc.groupby("Approach", observed=True)["Value"].mean()
    return tab.reindex([a for a in _approaches(df) if a in tab.index])


def trivial_per_language(data_dir=None, split: str = "test") -> pd.DataFrame:
    """
    Trivial reference scores per target language and their mean: ST1 'always 1' (positive-class F1 and Macro-F1)
    and ST2 'all 25 labels = 1' (Macro-F1). A learned model below these numbers has learned nothing useful.
    """
    from sklearn.metrics import f1_score
    data_dir = Path(data_dir or DATA_DIR)
    parse = lambda s: pd.read_csv(s)["techniques"].apply(ast.literal_eval)
    classes = sorted({t for l in ["AR", "BG", "EN", "PL", "RU"] for sp in ["train", "valid", "test"]
                      for ts in parse(data_dir / l / f"{sp}.csv") for t in ts})
    rows = {}
    for l in TASK_LANGS:
        tech = parse(data_dir / l / f"{split}.csv")
        Y = np.array([[int(c in ts) for c in classes] for ts in tech])
        y = (Y.sum(axis=1) > 0).astype(int)
        rows[l] = {"ST1 always 1: Positive-F1": f1_score(y, np.ones_like(y)),
                   "ST1 always 1: Macro-F1": f1_score(y, np.ones_like(y), average="macro"),
                   "ST2 all labels: Macro-F1": f1_score(Y, np.ones_like(Y), average="macro", zero_division=0)}
    out = pd.DataFrame(rows)
    out["Mean"] = out[TASK_LANGS].mean(axis=1)
    return out
