"""
E2 / T2 on V2: ST2 V2 models evaluated at a FIXED threshold (default 0.3) instead of the per-label thresholds tuned
on valid -- from the saved probabilities (probs.npz), no retraining and no GPU.

Together with V1 (evaluations.csv = fixed 0.3, evaluation_adjusted_th.csv = tuned per label) this gives the
threshold comparison for both training procedures:  V1: 0.3 vs tuned,  V2 (BCE / ASL): 0.3 vs tuned.

What it does, per V2 run and seed (results/classification_xlm_finetune_v2_{bce,asl}/seed_*/):
  1. builds every evaluation row of evaluations.csv (same labels, pooling and per-class rows) from probs.npz,
  2. writes evaluations_th03.csv  = predictions  probs >= 0.3   (same format as evaluations.csv),
  3. self-check: the same rows with the tuned thresholds from learned_thresholds.csv must reproduce the stored
     evaluations.csv -- printed as  max |Macro-F1 - stored|  (should be 0.0000).
Reference without learning ("All labels": all 25 techniques for every sentence; 0.058 Macro-F1 on BG+PL+RU test):
  results/st2_all_labels/evaluations.csv  every row, usual format (shown next to every ST2 result in the notebooks)
Then a summary for E2 (all approaches, mean / SD over seeds; the all-labels reference listed first):
  results/st2_thresholds/e2_long.csv      Approach, Threshold, Seed, Language (row label), Set, Macro-F1, Micro-F1,
                                          Zero-F1 techniques (techniques with support > 0 and F1 = 0)
  results/st2_thresholds/e2_summary.csv   mean / SD / n over seeds
  results/st2_thresholds/e2_task.csv      Test, per-language rows of the Joint models + pooled rows, compact

Usage (from the project root; only numpy, pandas, scikit-learn needed):
  python scripts/evaluate_fixed_threshold.py
  python scripts/evaluate_fixed_threshold.py --threshold 0.3 --results_dir results
"""
import argparse
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calculate_f1 import JOINT_CONFIGS, LANGS, TASK, TASK_LANGS, row_layout, runs

PROJECT_DIR = Path(__file__).resolve().parents[1]
V2_RUNS = {"FT V2 BCE": "classification_xlm_finetune_v2_bce", "FT V2 ASL": "classification_xlm_finetune_v2_asl"}
V1_RUN = "classification_xlm_finetune"


# =============================================================================
# Gold labels (same construction as baseline_v2.prepare_multiclassification_data)
# =============================================================================
def parse(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def load_gold(data_dir: Path, languages):
    techniques = set()
    frames = {}
    for lang in languages:
        for split in ["train", "valid", "test"]:
            df = pd.read_csv(data_dir / lang / f"{split}.csv")
            tech = df["techniques"].apply(parse)
            for t in tech:
                techniques.update(t)
            frames[(lang, split)] = tech
    classes = sorted(techniques)
    idx = {c: i for i, c in enumerate(classes)}
    gold = {}
    for lang in languages:
        gold[lang] = {}
        for split in ["valid", "test"]:
            tech = frames[(lang, split)]
            y = np.zeros((len(tech), len(classes)), dtype=int)
            for r, ts in enumerate(tech):
                for t in ts:
                    y[r, idx[t]] = 1
            gold[lang][split] = y
    return classes, gold


# =============================================================================
# Evaluation rows (format identical to baseline_v2.create_evaluation)
# =============================================================================
def evaluation_rows(label, y_v, p_v, y_t, p_t, classes):
    rec = []
    for set_name, y, p in [("Validation", y_v, p_v), ("Test", y_t, p_t)]:
        rec += [
            {"Language": label, "Set": set_name, "Target": "Overall", "Metric": "Macro-F1",
             "Value": f1_score(y, p, average="macro", zero_division=0.0)},
            {"Language": label, "Set": set_name, "Target": "Overall", "Metric": "Micro-F1",
             "Value": f1_score(y, p, average="micro", zero_division=0.0)},
            {"Language": label, "Set": set_name, "Target": "Overall", "Metric": "Exact Match Ratio",
             "Value": accuracy_score(y, p)},
        ]
    for set_name, y, p in [("Validation", y_v, p_v), ("Test", y_t, p_t)]:
        rep = classification_report(y, p, target_names=classes, zero_division=0, output_dict=True)
        for cls in classes:
            for metric, value in rep[cls].items():
                rec.append({"Language": label, "Set": set_name, "Target": cls, "Metric": metric.capitalize(),
                            "Value": value})
    return rec


def evaluate_run(probs, thresholds_for, gold, classes, layout):
    """thresholds_for(model) -> scalar or (K,) vector; returns a DataFrame in evaluations.csv format."""
    records = []
    for label, pieces in layout:
        ys = {"valid": [], "test": []}
        ps = {"valid": [], "test": []}
        for model, target in pieces:
            langs = TASK_LANGS if target == TASK else [target]
            th = thresholds_for(model)
            for split in ["valid", "test"]:
                for l in langs:
                    ys[split].append(gold[l][split])
                    ps[split].append((np.asarray(probs[f"{model}__{l}__{split}"]) >= th).astype(int))
        cat = np.concatenate
        records += evaluation_rows(label, cat(ys["valid"]), cat(ps["valid"]), cat(ys["test"]), cat(ps["test"]),
                                   classes)
    df = pd.DataFrame(records)
    df["Value"] = df.apply(lambda r: int(r["Value"]) if r["Metric"] == "Support" else round(r["Value"], 4), axis=1)
    return df


ALL_LABELS = "All labels (reference)"


class AllTechniques:
    """probs.npz stand-in for the all-labels reference: probability 1 for every technique and sentence."""

    def __init__(self, gold, n_classes):
        self.gold, self.k = gold, n_classes

    def __getitem__(self, key):  # key = {model}__{lang}__{split}
        _, lang, split = key.split("__")
        return np.ones((len(self.gold[lang][split]), self.k), dtype=np.float32)


def tuned_thresholds(run_dir: Path, classes):
    th = pd.read_csv(run_dir / "learned_thresholds.csv")
    out = {}
    for model, sub in th.groupby("Model"):
        m = dict(zip(sub["Class"], sub["Threshold"]))
        out[model] = np.array([m[c] for c in classes], dtype=float)
    return out


def overall(df):
    return df[df["Target"] == "Overall"].pivot_table(index=["Language", "Set"], columns="Metric", values="Value",
                                                     aggfunc="first")


# =============================================================================
# E2 summary: Macro-/Micro-F1 + number of techniques with F1 = 0, for every approach x threshold x seed
# =============================================================================
def summarise(ev: pd.DataFrame, approach, threshold, seed):
    ov = overall(ev).reset_index()
    cls = ev[(ev["Target"] != "Overall")].pivot_table(index=["Language", "Set", "Target"], columns="Metric",
                                                      values="Value", aggfunc="first").reset_index()
    zero = (cls[(cls["Support"] > 0) & (cls["F1-score"] == 0)]
            .groupby(["Language", "Set"]).size().rename("Zero-F1 techniques").reset_index())
    out = ov.merge(zero, on=["Language", "Set"], how="left").fillna({"Zero-F1 techniques": 0})
    out.insert(0, "Seed", seed)
    out.insert(0, "Threshold", threshold)
    out.insert(0, "Approach", approach)
    return out[["Approach", "Threshold", "Seed", "Language", "Set", "Macro-F1", "Micro-F1", "Zero-F1 techniques"]]


def main(argv=None):
    p = argparse.ArgumentParser(description="ST2 V2 at a fixed threshold from saved probabilities (E2 / T2)")
    p.add_argument("--results_dir", default=str(PROJECT_DIR / "results"))
    p.add_argument("--data_dir", default=str(PROJECT_DIR / "data"))
    p.add_argument("--threshold", type=float, default=0.3)
    p.add_argument("--out_dir", default=None, help="default: <results_dir>/st2_thresholds")
    args = p.parse_args(argv)

    res = Path(args.results_dir)
    out_dir = Path(args.out_dir) if args.out_dir else res / "st2_thresholds"
    out_dir.mkdir(parents=True, exist_ok=True)
    th_tag = f"th{str(args.threshold).replace('0.', '0').replace('.', '')}"  # 0.3 -> th03
    th_name = f"fixed {args.threshold:g}"

    classes, gold = load_gold(Path(args.data_dir), LANGS)
    layout = row_layout(LANGS, TASK_LANGS, [c for c in JOINT_CONFIGS if all(l in LANGS for l in c)])
    summaries = []

    # ---- reference without learning: all 25 techniques for every sentence (depends only on the gold labels).
    #      Written in the usual evaluations.csv format so the notebooks show it next to every ST2 result.
    ref = evaluate_run(AllTechniques(gold, len(classes)), lambda m: 0.5, gold, classes, layout)
    ref_dir = res / "st2_all_labels"
    ref_dir.mkdir(parents=True, exist_ok=True)
    ref.to_csv(ref_dir / "evaluations.csv", index=False)
    summaries.append(summarise(ref, ALL_LABELS, "-", "-"))
    print(f"[ok] {ALL_LABELS:<24} -> {ref_dir / 'evaluations.csv'}")

    # ---- V2: compute the fixed-threshold evaluations from probs.npz (+ self-check with the tuned thresholds)
    for approach, folder in V2_RUNS.items():
        for seed, run_dir in runs(res / folder):
            if not (run_dir / "probs.npz").exists():
                print(f"[skip] {approach} {seed}: no probs.npz in {run_dir}")
                continue
            probs = np.load(run_dir / "probs.npz")
            n_cols = probs[next(iter(probs.keys()))].shape[1]
            if n_cols != len(classes):
                raise ValueError(f"{run_dir}: probs have {n_cols} columns, data has {len(classes)} techniques")

            fixed = evaluate_run(probs, lambda m: args.threshold, gold, classes, layout)
            out_file = run_dir / f"evaluations_{th_tag}.csv"
            fixed.to_csv(out_file, index=False)

            tuned_th = tuned_thresholds(run_dir, classes)
            tuned = evaluate_run(probs, lambda m: tuned_th[m], gold, classes, layout)
            stored = pd.read_csv(run_dir / "evaluations.csv")
            diff = (overall(tuned)["Macro-F1"] - overall(stored)["Macro-F1"]).abs().max()
            flag = "" if diff <= 0.0001 else "   [WARNING: tuned thresholds do not reproduce evaluations.csv]"
            print(f"[ok] {approach:<10} {seed:<8} -> {out_file.name}  (self-check max |Macro-F1 - stored| = "
                  f"{diff:.4f}){flag}")

            summaries.append(summarise(fixed, approach, th_name, seed))
            summaries.append(summarise(stored, approach, "tuned per label", seed))

    # ---- V1: both variants already exist (evaluations.csv = 0.3, evaluation_adjusted_th.csv = tuned)
    for seed, run_dir in runs(res / V1_RUN):
        for fname, th in [("evaluations.csv", "fixed 0.3"), ("evaluation_adjusted_th.csv", "tuned per label")]:
            if (run_dir / fname).exists():
                summaries.append(summarise(pd.read_csv(run_dir / fname), "FT V1", th, seed))

    if len(summaries) == 1:
        print("No model results found -- check --results_dir (the all-labels reference was still written).")
    long = pd.concat(summaries, ignore_index=True)
    long.to_csv(out_dir / "e2_long.csv", index=False)
    summary = (long.groupby(["Approach", "Threshold", "Language", "Set"], sort=False)
               .agg(MacroF1_mean=("Macro-F1", "mean"), MacroF1_sd=("Macro-F1", "std"),
                    MicroF1_mean=("Micro-F1", "mean"), MicroF1_sd=("Micro-F1", "std"),
                    ZeroF1_mean=("Zero-F1 techniques", "mean"), n_seeds=("Seed", "nunique"))
               .round(4).reset_index())
    summary.to_csv(out_dir / "e2_summary.csv", index=False)

    # compact view: Test, Joint (all languages) per task language + mean over the 3 languages (D8) + pooled
    joint_all = f"Joint Model ({', '.join(JOINT_CONFIGS[-1])})"
    test = summary[summary["Set"] == "Test"]
    rows = {f"{joint_all} -> {l}": l for l in TASK_LANGS}
    rows[f"{joint_all} -> ({', '.join(TASK_LANGS)})"] = "pooled"
    rows[f"Independent Models ({'/'.join(TASK_LANGS)}) -> Pooled ({', '.join(TASK_LANGS)})"] = "Indep. pooled"
    t = test[test["Language"].isin(rows)].assign(Row=lambda d: d["Language"].map(rows))
    wide = t.pivot_table(index=["Approach", "Threshold"], columns="Row", values="MacroF1_mean", sort=False)
    wide["mean BG/PL/RU"] = wide[TASK_LANGS].mean(axis=1)
    zero = t[t["Row"] == "pooled"].set_index(["Approach", "Threshold"])["ZeroF1_mean"].rename("Zero-F1 (pooled)")
    wide = wide.join(zero)
    wide.to_csv(out_dir / "e2_task.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(f"\nE2, Test Macro-F1 (mean over seeds), {joint_all}; Zero-F1 = techniques with F1 = 0 (of 25):")
        print(wide.round(3).to_string())
    print(f"\nSaved: {out_dir / 'e2_long.csv'}\n       {out_dir / 'e2_summary.csv'}\n       {out_dir / 'e2_task.csv'}")


if __name__ == "__main__":
    main()
