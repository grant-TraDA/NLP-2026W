"""
ST1: positive-class F1 recomputed from predictions that are already saved -- no retraining, no GPU.

The official scorer (PersuasionNLPTools) scores Subtask 1 with the F1 of the positive class only
(f1_score(..., average="binary", pos_label=1)), while the pipelines report Macro-F1 over classes 0/1.
This script rebuilds every evaluation row (same row labels as evaluations.csv) from the saved
predictions / probabilities and writes Positive-F1 next to a recomputed Macro-F1. The recomputed
Macro-F1 is compared with the value already stored in the matching evaluations CSV, so every source
carries its own consistency check ("Macro_Check_Diff" -- should be ~0).

Sources (all optional; a missing folder is reported and skipped):
  * FT V2 detector         results/detection_xlm_finetune_v2/seed_*/probs.npz + learned_thresholds.csv
  * ST1 rules on V2        results/st1_v2_{bce,asl}/seed_*/{rules,selective_or,prob_blending}/*.npz
  * FT V1 detector         results/st1_rules_xlm_finetune/predictions_abc.npz, rule (a) (= V1 detector predictions)
  * ST1 rules on V1        results/st1_rules_xlm_finetune/, st1_selective_or_xlm_finetune/,
                           st1_prob_blending_xlm_finetune/
  * supplementary          results/st1_rules_xlm_finetune_th03/ (V1 rules, ST2 classifier at threshold 0.3):
                           only in positive_f1_long / _summary, not in the final tables
  * TF-IDF / XLM-R feat    no predictions are saved -> Positive-F1 rows come from the evaluations.csv
                           written by run_lr_baselines.py (re-run layout: seed_* folders)
  * both layouts work: seed_* folders (full re-run) and the archived flat V1 folders (= seed 42);
    point --results_dir at the archive to recompute the old results

Metrics per row (full ST1 table): Positive-F1 (official), F1 (0), Macro-F1, Precision (1), Recall (1), Accuracy.
The always-positive reference (predict 1 for every sentence) is computed for every row from the gold labels and
listed first; it is also written as results/st1_always_positive/evaluations.csv (usual format) for the notebooks.

Outputs (default results/st1_positive_f1/):
  positive_f1_long.csv     Approach, Seed, Language (row label), Set, all metrics, Macro_Check_Diff
  positive_f1_summary.csv  mean / SD / n over seeds per Approach x row label x Set, all metrics
  positive_f1_task.csv     compact Test table for the task-level rows (Independent and Joint -> BG, PL, RU), Positive-F1
  st1_full_table.csv       Test, task-level rows, all metrics (mean and SD) -- the appendix table
  (the last two leave out the supplementary approaches)

Usage (from the project root or scripts/; only numpy, pandas, scikit-learn needed):
  python scripts/calculate_f1.py
  python scripts/calculate_f1.py --results_dir results --out_dir results/st1_positive_f1
"""
import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

PROJECT_DIR = Path(__file__).resolve().parents[1]

LANGS = ["AR", "BG", "EN", "PL", "RU"]
TASK_LANGS = ["BG", "PL", "RU"]
JOINT_CONFIGS = [
    ["BG", "PL", "RU"],
    ["BG", "EN", "PL", "RU"],
    ["AR", "BG", "PL", "RU"],
    ["AR", "BG", "EN", "PL", "RU"],
]
TASK = "__TASK__"  # pseudo-target: the pooled BG/PL/RU set
ALWAYS_POSITIVE = "Always positive (reference)"


# =============================================================================
# Gold labels (same construction as prepare_detection_data in the pipelines)
# =============================================================================
def load_gold(data_dir: Path, languages) -> dict:
    """{lang: {"valid": y, "test": y}} with y = 1 if the sentence has at least one technique."""
    gold = {}
    for lang in languages:
        gold[lang] = {}
        for split in ["valid", "test"]:
            df = pd.read_csv(data_dir / lang / f"{split}.csv")
            tech = df["techniques"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
            gold[lang][split] = tech.apply(lambda t: 1 if len(t) > 0 else 0).to_numpy(dtype=int)
    return gold


# =============================================================================
# Row layout: identical labels and pooling as baseline_v2._run_pipeline / detection_variation.py
# =============================================================================
def row_layout(languages, task_languages, joint_configs):
    """List of (row label, [(model name, target), ...]); target = language or TASK."""
    task_str = ", ".join(task_languages)
    rows = []
    for tl in languages:
        m = f"mono_{tl}"
        rows.append((f"{tl} -> {tl}", [(m, tl)]))
        for el in languages:
            if el != tl:
                rows.append((f"Model {tl} -> {el}", [(m, el)]))
        others = [l for l in task_languages if l != tl]
        if others:
            rows.append((f"Model {tl} -> Task ({', '.join(others)})", [(m, l) for l in others]))
    rows.append((f"Independent Models ({'/'.join(task_languages)}) -> Pooled ({task_str})",
                 [(f"mono_{l}", l) for l in task_languages]))
    for cfg in joint_configs:
        m = f"joint_{'_'.join(cfg)}"
        rows.append((f"Joint Model ({', '.join(cfg)}) -> ({task_str})", [(m, TASK)]))
        for l in languages:
            rows.append((f"Joint Model ({', '.join(cfg)}) -> {l}", [(m, l)]))
    return rows


# =============================================================================
# Prediction getters: (model, target, split) -> 0/1 array or None
# =============================================================================
def getter_probs(run_dir: Path):
    """V2 detector: probs.npz (P(y=1|x)) thresholded with the per-model threshold from learned_thresholds.csv."""
    probs = np.load(run_dir / "probs.npz")
    th = pd.read_csv(run_dir / "learned_thresholds.csv").drop_duplicates("Model", keep="last")
    th = dict(zip(th["Model"], th["Threshold"]))

    def get(model, target, split):
        key = f"{model}__{target}__{split}"
        if target == TASK or key not in probs or model not in th:
            return None
        return (np.asarray(probs[key]).ravel() >= th[model]).astype(int)

    return get


def getter_npz(npz_path: Path, suffix: str):
    """ST1 rule outputs: keys {model}__eval_{lang}__{split}__{suffix} and {model}__pooled_task__{split}__{suffix}."""
    preds = np.load(npz_path)

    def get(model, target, split):
        key = (f"{model}__pooled_task__{split}__{suffix}" if target == TASK
               else f"{model}__eval_{target}__{split}__{suffix}")
        return np.asarray(preds[key]).ravel().astype(int) if key in preds else None

    return get


def evaluate_source(get, gold, layout, task_languages):
    out, missing = [], 0
    for label, pieces in layout:
        for split, set_name in [("valid", "Validation"), ("test", "Test")]:
            ys, ps = [], []
            for model, target in pieces:
                p = get(model, target, split)
                if p is None and target == TASK:  # pooled task = BG, PL, RU concatenated in this order
                    parts = [get(model, l, split) for l in task_languages]
                    p = None if any(x is None for x in parts) else np.concatenate(parts)
                if p is None:
                    break
                y = (np.concatenate([gold[l][split] for l in task_languages]) if target == TASK
                     else gold[target][split])
                if len(y) != len(p):
                    raise ValueError(f"Length mismatch for {model} -> {target} ({split}): {len(y)} vs {len(p)}")
                ys.append(y)
                ps.append(p)
            else:
                y, p = np.concatenate(ys), np.concatenate(ps)
                out.append({"Language": label, "Set": set_name, **binary_metrics(y, p)})
                continue
            missing += 1
    return pd.DataFrame(out), missing


# Full ST1 table: official metric first, then the per-class metrics (names as in the evaluation CSVs)
METRICS = ["Positive-F1", "F1 (0)", "Macro-F1", "Precision (1)", "Recall (1)", "Accuracy"]


def binary_metrics(y, p) -> dict:
    return {
        "Positive-F1": round(f1_score(y, p, average="binary", pos_label=1, zero_division=0.0), 4),
        "F1 (0)": round(f1_score(y, p, average="binary", pos_label=0, zero_division=0.0), 4),
        "Macro-F1": round(f1_score(y, p, average="macro", zero_division=0.0), 4),
        "Precision (1)": round(precision_score(y, p, zero_division=0.0), 4),
        "Recall (1)": round(recall_score(y, p, zero_division=0.0), 4),
        "Accuracy": round(accuracy_score(y, p), 4),
    }


def getter_always_positive(gold):
    """The always-positive reference: predicts 1 for every sentence (depends only on the gold labels)."""
    def get(model, target, split):
        return None if target == TASK else np.ones(len(gold[target][split]), dtype=int)
    return get


def read_reference(ref_csv: Path) -> pd.DataFrame:
    """Overall ST1 metrics of an evaluations CSV, wide by Metric (accuracy = 'Exact Match Ratio' there)."""
    df = pd.read_csv(ref_csv)
    df = df[df["Target"] == "Overall"].replace({"Metric": {"Exact Match Ratio": "Accuracy"}})
    df = df[df["Metric"].isin(METRICS)]
    return df.pivot_table(index=["Language", "Set"], columns="Metric", values="Value", aggfunc="first").reset_index()


def to_evaluations_format(df: pd.DataFrame) -> pd.DataFrame:
    """Wide metrics -> rows Language, Set, Target, Metric, Value (as in evaluations.csv; accuracy also as
    Micro-F1 / Exact Match Ratio, which are the same number for a binary task)."""
    long = df.melt(id_vars=["Language", "Set"], value_vars=METRICS, var_name="Metric", value_name="Value")
    extra = long[long["Metric"] == "Accuracy"]
    long = pd.concat([long[long["Metric"] != "Accuracy"], extra.assign(Metric="Micro-F1"),
                      extra.assign(Metric="Exact Match Ratio")], ignore_index=True)
    long.insert(2, "Target", "Overall")
    order = {l: i for i, l in enumerate(dict.fromkeys(df["Language"]))}
    return long.sort_values(["Language", "Set"], key=lambda s: s.map(order) if s.name == "Language" else
                            s.map({"Validation": 0, "Test": 1}), kind="stable").reset_index(drop=True)


def attach_check(df: pd.DataFrame, ref_csv: Path | None) -> pd.DataFrame:
    df = df.copy()
    df["Macro_Check_Diff"] = np.nan
    if ref_csv is not None and ref_csv.exists():
        ref = read_reference(ref_csv).rename(columns={"Macro-F1": "Macro_Ref"})
        df = df.merge(ref[["Language", "Set", "Macro_Ref"]], on=["Language", "Set"], how="left")
        df["Macro_Check_Diff"] = (df["Macro-F1"] - df["Macro_Ref"]).abs().round(4)
        df = df.drop(columns="Macro_Ref")
    return df


# =============================================================================
# Source registry
# =============================================================================
def seed_dirs(root: Path):
    return sorted(p for p in root.glob("seed_*") if p.is_dir()) if root.exists() else []


def runs(root: Path):
    """[(seed name, run dir)]: seed_* subfolders (re-run layout) or the flat folder itself (archived, seed 42)."""
    sd = seed_dirs(root)
    if sd:
        return [(p.name, p) for p in sd]
    return [("seed_42", root)] if root.exists() else []


def collect_sources(res: Path):
    """List of dicts: approach, seed, kind ('probs' | 'npz' | 'evaluations'), path, suffix, ref."""
    S = []

    # ---- V2 detector: probs.npz + thresholds
    for seed, sd in runs(res / "detection_xlm_finetune_v2"):
        if (sd / "probs.npz").exists():
            S.append(dict(approach="FT V2", seed=seed, kind="probs", path=sd, ref=sd / "evaluations.csv"))
        elif (sd / "evaluations.csv").exists():
            S.append(dict(approach="FT V2", seed=seed, kind="evaluations", path=sd / "evaluations.csv"))

    # ---- ST1 rules on V2 models
    for variant in ["bce", "asl"]:
        for seed, sd in runs(res / f"st1_v2_{variant}"):
            add_rule_sources(S, f"V2 {variant.upper()}", seed, sd / "rules", sd / "selective_or",
                             sd / "prob_blending")

    # ---- V1 detector + V1 rules (seed_* after the re-run, flat in the archive)
    sel_root, blend_root = res / "st1_selective_or_xlm_finetune", res / "st1_prob_blending_xlm_finetune"
    det_root, th03_root = res / "detection_xlm_finetune", res / "st1_rules_xlm_finetune_th03"
    for seed, rules_dir in runs(res / "st1_rules_xlm_finetune"):
        pick = (lambda root: root / seed) if rules_dir.name == seed else (lambda root: root)
        add_rule_sources(S, "V1", seed, rules_dir, pick(sel_root), pick(blend_root),
                         det_ref=pick(det_root) / "evaluations.csv")
        th03 = pick(th03_root)
        if (th03 / "predictions_abc.npz").exists():
            for r in ["b", "c"]:
                S.append(dict(approach=f"V1 th0.3: rule ({r})", seed=seed, kind="npz",
                              path=th03 / "predictions_abc.npz", suffix=r, ref=th03 / f"evaluations_{r}.csv"))

    # ---- TF-IDF / XLM-R features: no predictions saved -> Positive-F1 rows written by run_lr_baselines.py
    for name, folder in [("TF-IDF", "detection_tfidf"), ("XLM-R feat", "detection_xlm_features")]:
        found = False
        for seed, sd in runs(res / folder):
            ev = sd / "evaluations.csv"
            if ev.exists() and (pd.read_csv(ev, usecols=["Metric"])["Metric"] == "Positive-F1").any():
                S.append(dict(approach=name, seed=seed, kind="evaluations", path=ev))
                found = True
        if not found:
            print(f"[needs re-run] {name}: no Positive-F1 rows in results/{folder} -> re-run "
                  f"run_lr_baselines.sh")
    return S


def add_rule_sources(S, tag, seed, rules_dir, selor_dir, blend_dir, det_ref=None):
    rules_npz = rules_dir / "predictions_abc.npz"
    if rules_npz.exists():
        if det_ref is not None:  # V1: rule (a) = the V1 detector itself
            S.append(dict(approach="FT V1", seed=seed, kind="npz", path=rules_npz, suffix="a", ref=det_ref))
        for r in ["a", "b", "c"]:
            S.append(dict(approach=f"{tag}: rule ({r})", seed=seed, kind="npz", path=rules_npz, suffix=r,
                          ref=rules_dir / f"evaluations_{r}.csv"))
    sel = selor_dir / "predictions_selective_or.npz"
    if sel.exists():
        S.append(dict(approach=f"{tag}: selective OR", seed=seed, kind="npz", path=sel, suffix="sel_or",
                      ref=selor_dir / "evaluations_selective_or.csv"))
    for agg in ["max", "noisy_or"]:
        b = blend_dir / f"predictions_prob_blending_{agg}.npz"
        if b.exists():
            S.append(dict(approach=f"{tag}: blending ({agg})", seed=seed, kind="npz", path=b, suffix="pred",
                          ref=blend_dir / f"evaluations_prob_blending_{agg}.csv"))


# =============================================================================
# Main
# =============================================================================
# Computed and kept in the long / summary files, left out of the final tables (task table, appendix table)
SUPPLEMENTARY_PREFIXES = ("V1 th0.3:",)


def is_task_row(label: str) -> bool:
    return label.startswith("Independent Models") or (label.startswith("Joint Model") and label.endswith(")"))


def main(argv=None):
    p = argparse.ArgumentParser(description="ST1 positive-class F1 from saved predictions")
    p.add_argument("--results_dir", default=str(PROJECT_DIR / "results"))
    p.add_argument("--data_dir", default=str(PROJECT_DIR / "data"))
    p.add_argument("--out_dir", default=None, help="default: <results_dir>/st1_positive_f1")
    p.add_argument("--languages", nargs="+", default=LANGS)
    p.add_argument("--task_languages", nargs="+", default=TASK_LANGS)
    args = p.parse_args(argv)

    res = Path(args.results_dir)
    out_dir = Path(args.out_dir) if args.out_dir else res / "st1_positive_f1"
    out_dir.mkdir(parents=True, exist_ok=True)

    gold = load_gold(Path(args.data_dir), args.languages)
    joint_configs = [c for c in JOINT_CONFIGS if all(l in args.languages for l in c)]
    layout = row_layout(args.languages, args.task_languages, joint_configs)

    # ---- always-positive reference (gold labels only): first approach in every table, and an evaluations.csv
    #      in the usual format so the notebooks can show it next to every ST1 result
    ref_df, _ = evaluate_source(getter_always_positive(gold), gold, layout, args.task_languages)
    ref_dir = res / "st1_always_positive"
    ref_dir.mkdir(parents=True, exist_ok=True)
    to_evaluations_format(ref_df).to_csv(ref_dir / "evaluations.csv", index=False)
    ref_df["Macro_Check_Diff"] = np.nan
    ref_df.insert(0, "Seed", "-")
    ref_df.insert(0, "Approach", ALWAYS_POSITIVE)
    frames = [ref_df]
    print(f"[ok] {ALWAYS_POSITIVE:<34} {'-':<8} rows={len(ref_df):>3}  -> {ref_dir / 'evaluations.csv'}")

    for src in collect_sources(res):
        if src["kind"] == "evaluations":
            ref = read_reference(src["path"])
            if "Positive-F1" not in ref.columns:
                print(f"[skip] {src['approach']} {src['seed']}: no Positive-F1 rows in {src['path']}")
                continue
            df = attach_check(ref.reindex(columns=["Language", "Set"] + METRICS), src.get("ref"))
            missing = 0
        else:
            get = getter_probs(src["path"]) if src["kind"] == "probs" else getter_npz(src["path"], src["suffix"])
            df, missing = evaluate_source(get, gold, layout, args.task_languages)
            df = attach_check(df, src.get("ref"))
        df.insert(0, "Seed", src["seed"])
        df.insert(0, "Approach", src["approach"])
        frames.append(df)
        diff = df["Macro_Check_Diff"].max()
        print(f"[ok] {src['approach']:<34} {src['seed']:<8} rows={len(df):>3}"
              f"{f'  missing={missing}' if missing else ''}  max |Macro-F1 - stored| = {diff:.4f}")

    if len(frames) == 1:
        print("No model results found -- check --results_dir.")
    long = pd.concat(frames, ignore_index=True)
    long.to_csv(out_dir / "positive_f1_long.csv", index=False)

    bad = long[long["Macro_Check_Diff"] > 0.001]
    if len(bad):
        print(f"\n[WARNING] {len(bad)} rows where recomputed Macro-F1 differs from the stored value by > 0.001:")
        print(bad.groupby("Approach").size().to_string())

    # mean / SD over seeds for every metric (SD empty for single runs and the reference)
    agg = {}
    for m in METRICS:
        agg[f"{m} mean"] = (m, "mean")
        agg[f"{m} SD"] = (m, "std")
    summary = (long.groupby(["Approach", "Language", "Set"], sort=False)
               .agg(**agg, n_seeds=("Seed", "nunique")).round(4).reset_index())
    summary.to_csv(out_dir / "positive_f1_summary.csv", index=False)

    # final tables: without the supplementary approaches (V1 rules with the ST2 classifier at threshold 0.3; they
    # stay in positive_f1_long.csv / positive_f1_summary.csv)
    final = summary[~summary["Approach"].str.startswith(SUPPLEMENTARY_PREFIXES)]
    task = final[(final["Set"] == "Test") & final["Language"].map(is_task_row)]
    task_wide = task.pivot_table(index="Approach", columns="Language", values="Positive-F1 mean", sort=False)
    task_wide.to_csv(out_dir / "positive_f1_task.csv")
    # full ST1 table (appendix): Test, task-level rows, every metric, always-positive reference first
    task[["Approach", "Language"] + [c for c in task.columns if c.endswith((" mean", " SD"))] + ["n_seeds"]] \
        .to_csv(out_dir / "st1_full_table.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.max_colwidth", 40):
        short = {c: c.replace("Joint Model ", "J ").replace("Independent Models ", "Indep ")
                     .replace(" -> (BG, PL, RU)", "").replace(" -> Pooled (BG, PL, RU)", "")
                 for c in task_wide.columns}
        print("\nTest, Positive-F1 (mean over seeds), task-level rows:")
        print(task_wide.rename(columns=short).round(3).to_string())
    print(f"\nSaved: {out_dir / 'positive_f1_long.csv'}\n       {out_dir / 'positive_f1_summary.csv'}"
          f"\n       {out_dir / 'positive_f1_task.csv'}\n       {out_dir / 'st1_full_table.csv'}")


if __name__ == "__main__":
    main()
