"""
Comparison with B3 (Piskorski et al., LREC 2026, Table 7) using saved V2 predictions (probs.npz + learned thresholds).

Metrics per language (BG, PL, RU) on the test split:
  Macro-26 / Micro-26 : 25 techniques + "Without any PT" (as in Table 7 of the paper),
  Macro-25            : 25 techniques only (B3 value recomputed from the per-class F1 in Table 7),
  F1 no-PT            : F1 of the "no technique" class (ST2-derived, ST1 detector, ST1 blend).
B3 = single run from the paper; ours = mean +- SD over 3 seeds.
Systems: every model configuration (4 Joint + mono X->X) for ST2 V2 BCE / ASL, the ST1 V2 detector and the ST1
noisy-OR blending, so the selected systems (e.g. ST2 = V2 ASL Joint (AR,BG,EN,PL,RU)) are always included.

Usage (from the project root):  python scripts/compare_b3.py .
Output: results/b3_comparison/{b3_comparison_table.csv, b3_comparable_metrics_per_seed.csv, b3_deltas.csv}
"""
import ast, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):          # Windows consoles (cp1250 / cp1252) cannot print Δ and ±
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(sys.argv[1]); R = ROOT / "results"; D = ROOT / "data"
LANGS = ["BG", "PL", "RU"]
ALL = ["AR", "BG", "EN", "PL", "RU"]
classes = sorted({t for l in ALL for s in ["train", "valid", "test"]
                  for ts in pd.read_csv(D / l / f"{s}.csv")["techniques"].apply(ast.literal_eval) for t in ts})
Y = {}
for l in LANGS:
    tech = pd.read_csv(D / l / "test.csv")["techniques"].apply(ast.literal_eval)
    Y[l] = np.array([[int(c in ts) for c in classes] for ts in tech])

B3 = {"Macro-26": [0.24, 0.23, 0.07], "Micro-26": [0.46, 0.44, 0.28], "Macro-25": [0.224, 0.219, 0.049],
      "F1 no-PT": [0.64, 0.63, 0.57]}

def add_nopt(M):
    return np.hstack([M, (M.sum(1) == 0).astype(int)[:, None]])

def st2_metrics(y, p):
    y26, p26 = add_nopt(y), add_nopt(p)
    return {"Macro-26": f1_score(y26, p26, average="macro", zero_division=0),
            "Micro-26": f1_score(y26, p26, average="micro", zero_division=0),
            "Macro-25": f1_score(y, p, average="macro", zero_division=0),
            "F1 no-PT": f1_score(y26[:, -1], p26[:, -1], zero_division=0)}

# All model configurations (the selected systems are among the Joint ones, e.g. ST2 = V2 ASL Joint (AR,BG,EN,PL,RU));
# the text quotes the selected row, the appendix can show all of them.
JOINTS = ["joint_BG_PL_RU", "joint_BG_EN_PL_RU", "joint_AR_BG_PL_RU", "joint_AR_BG_EN_PL_RU"]
MODEL_KINDS = JOINTS + ["mono"]


def config_label(model_kind):
    """joint_AR_BG_PL_RU -> 'Joint (AR,BG,PL,RU)'; mono -> 'mono X->X' (same labels as before)."""
    return "mono X->X" if model_kind == "mono" else f"Joint ({','.join(model_kind.split('_')[1:])})"


rows = []
# ---------------- ST2 (and no-PT derived from ST2)
for variant in ["bce", "asl"]:
    base = R / f"classification_xlm_finetune_v2_{variant}"
    for sd in sorted(base.glob("seed_*")):
        probs = np.load(sd / "probs.npz")
        th = pd.read_csv(sd / "learned_thresholds.csv")
        for model_kind in MODEL_KINDS:
            for l in LANGS:
                model = f"mono_{l}" if model_kind == "mono" else model_kind
                t = th[th.Model == model].set_index("Class").loc[classes, "Threshold"].to_numpy()
                p = (probs[f"{model}__{l}__test"] >= t).astype(int)
                m = st2_metrics(Y[l], p)
                rows.append({"Task": "ST2", "System": f"FT V2 {variant.upper()} {config_label(model_kind)}",
                             "Seed": sd.name, "Lang": l, **m})

# ---------------- ST1 detectors: F1 of the negative ("no technique") class
det = R / "detection_xlm_finetune_v2"
for sd in sorted(det.glob("seed_*")):
    probs = np.load(sd / "probs.npz"); th = pd.read_csv(sd / "learned_thresholds.csv").set_index("Model")["Threshold"]
    for model_kind in MODEL_KINDS:
        for l in LANGS:
            model = f"mono_{l}" if model_kind == "mono" else model_kind
            pred = (probs[f"{model}__{l}__test"] >= th[model]).astype(int)
            y = (Y[l].sum(1) > 0).astype(int)
            rows.append({"Task": "ST1", "System": f"FT V2 detector {config_label(model_kind)}",
                         "Seed": sd.name, "Lang": l, "F1 no-PT": f1_score(1 - y, 1 - pred)})
# noisy-OR blending of detector + ST2 classifier (BCE classifier: label as before; ASL classifier marked)
for variant in ["bce", "asl"]:
    tag = "" if variant == "bce" else " (ASL cls)"
    for sd in sorted((R / f"st1_v2_{variant}").glob("seed_*")):
        f = sd / "prob_blending" / "predictions_prob_blending_noisy_or.npz"
        if not f.exists():
            continue
        z = np.load(f)
        for model_kind in JOINTS:
            for l in LANGS:
                pred = z[f"{model_kind}__eval_{l}__test__pred"].astype(int)
                y = (Y[l].sum(1) > 0).astype(int)
                rows.append({"Task": "ST1", "System": f"FT V2 Blend noisy-OR{tag} {config_label(model_kind)}",
                             "Seed": sd.name, "Lang": l, "F1 no-PT": f1_score(1 - y, 1 - pred)})

df = pd.DataFrame(rows)
metrics = ["Macro-26", "Micro-26", "Macro-25", "F1 no-PT"]
agg = df.groupby(["Task", "System", "Lang"])[metrics].agg(["mean", "std"])

def fmt(sys_name, task):
    out = {}
    for m in metrics:
        for i, l in enumerate(LANGS):
            if (task, sys_name, l) in agg.index and not np.isnan(agg.loc[(task, sys_name, l), (m, "mean")]):
                mu, sdv = agg.loc[(task, sys_name, l), (m, "mean")], agg.loc[(task, sys_name, l), (m, "std")]
                out[(m, l)] = f"{mu:.3f} ± {sdv:.3f}"
    return out

table = {"B3 (Piskorski et al. 2026, Table 7)": {(m, l): f"{B3[m][i]:.3f}" for m in metrics for i, l in enumerate(LANGS)}}
for task in ["ST2", "ST1"]:
    for s in df[df.Task == task].System.unique():
        table[s] = fmt(s, task)
T = pd.DataFrame(table).T
T.columns = pd.MultiIndex.from_tuples(T.columns)
T = T.reindex(columns=pd.MultiIndex.from_product([metrics, LANGS]))
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30)
for m in metrics:
    print(f"\n=== {m} (test) ===")
    print(T[m].dropna(how="all").to_string())

# deltas vs B3 (mean over seeds)
print("\n=== Δ vs B3 (mean over seeds) ===")
dl = []
for (task, s, l), r in agg.iterrows():
    for m in metrics:
        mu = r[(m, "mean")]
        if not np.isnan(mu):
            dl.append({"System": s, "Metric": m, "Lang": l, "Delta": mu - B3[m][LANGS.index(l)],
                       "SD": r[(m, "std")]})
dd = pd.DataFrame(dl).pivot_table(index=["Metric", "System"], columns="Lang", values="Delta").round(3)
print(dd.to_string())

out = R / "b3_comparison"; out.mkdir(exist_ok=True)
df.to_csv(out / "b3_comparable_metrics_per_seed.csv", index=False)
T.to_csv(out / "b3_comparison_table.csv")
pd.DataFrame(dl).to_csv(out / "b3_deltas.csv", index=False)
print("\nsaved to", out)
