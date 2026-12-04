"""All PoC analyses that need no extra human input (concept section 3).

  python analyze.py --run-dir RUN

Reads RUN/graded/*.csv and RUN/logs, writes RUN/metrics/*.csv, RUN/figures/*.png, RUN/REPORT.md.
Every random step (bootstrap) is seeded from config.yaml, so re-running gives identical numbers.
"""
import argparse
import glob
import json
import os
import platform
import re
import tracemalloc
from itertools import combinations

import numpy as np
import pandas as pd
import time

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from statsmodels.stats.multitest import multipletests

from common import load_config, read_jsonl, write_json

METHODS = ["M0", "M1", "M2", "M3", "M4"]
BASELINES = ["B1", "TP", "B2", "QR", "QT", "QTN"]
METHOD_NAMES = {"M0": "M0 detection-only", "M1": "M1 plain (EX1)", "M2": "M2 defect-aware (EX2)",
                "M3": "M3 structured defect-menu CoT (EX3)", "M4": "M4 committee vote", "TP": "type-prior baseline",
                "B1": "B1 always relevant", "B2": "B2 metadata LR (question type + target misleader)",
                "M2T": "M2-T text-only Qwen (M2 prompt, no image)",
                "QR": "Q-rule: relevant iff the question ends with a detached ' ?'",
                "QT": "Q-text LR (character 1-4-gram TF-IDF of the question)",
                "QTN": "Q-text LR on normalised questions (stripped, lower-cased, detached ' ?' joined)"}
# prespecified contrasts (A, B): Phase 2 plan, then the two added after the PoC (mid-term Q&A)
CONTRASTS = [("M1", "M0"), ("M2", "M1"), ("M3", "M1"), ("M3", "M4"), ("M3", "B2"), ("M2", "M2T")]
ADDED_AFTER_POC = {("M3", "B2"), ("M2", "M2T")}
# exploratory family added at the Phase 2 revision (Holm within this family only): success levels 1 and 2
EXPLORATORY = [("M2", "M0"), ("M3", "M0"), ("M2", "TP"), ("M3", "TP")]
CLASSES = ["relevant", "irrelevant"]
COMMITTEE = ["qwen", "internvl", "kimi"]
OUTCOMES = ["CC", "CI", "IC", "II"]
# reference palette (dataviz skill, light mode), validated for 4 categorical slots
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK2, GRID, AXIS = "#0b0b0b", "#5e5e5e", "#e7e7e7", "#c2c2c2"


# ---------------------------------------------------------------- core metrics
def _f1(gt, pred, cls):
    tp = np.sum((pred == cls) & (gt == cls))
    p = tp / max(np.sum(pred == cls), 1)
    r = tp / max(np.sum(gt == cls), 1)
    return (2 * p * r / (p + r) if p + r else 0.0), p, r


def macro_f1(gt, pred):
    """Macro-F1 over {relevant, irrelevant}; undetermined / parse_error count as errors."""
    return float(np.mean([_f1(gt, pred, c)[0] for c in CLASSES]))


def pair_accuracy(df):
    ok = (df.pred == df.truth).groupby(df.sample_id).agg(["all", "size"])
    ok = ok[ok["size"] == 2]
    return float(ok["all"].mean()) if len(ok) else np.nan


def metrics(df):
    gt, pred = df.truth.to_numpy(), df.pred.to_numpy()
    out = dict(n=len(df), accuracy=float(np.mean(gt == pred)), macro_f1=macro_f1(gt, pred),
               mcc=float(matthews_corrcoef(gt, pred)) if len(set(pred)) > 1 else 0.0,
               pair_accuracy=pair_accuracy(df), predicted_relevant_rate=float(np.mean(pred == "relevant")),
               coverage=float(np.mean(np.isin(pred, CLASSES))), parse_error_rate=float(np.mean(pred == "parse_error")))
    for c in CLASSES:
        f, p, r = _f1(gt, pred, c)
        out.update({f"precision_{c}": float(p), f"recall_{c}": float(r), f"f1_{c}": float(f)})
    cov = df[np.isin(pred, CLASSES)]      # selective performance on decided questions (secondary; M4 abstains)
    out["macro_f1_covered_only"] = macro_f1(cov.truth.to_numpy(), cov.pred.to_numpy()) if len(cov) else np.nan
    out["accuracy_covered_only"] = float(np.mean(cov.truth == cov.pred)) if len(cov) else np.nan
    return out


# Item-level count matrix: one row per item, columns = counts that macro-F1, accuracy and pair accuracy are built
# from. Resampling or permuting whole items is then a matrix product (both questions of an item stay together).
_CNT = ["tp_rel", "pred_rel", "gt_rel", "tp_irr", "pred_irr", "gt_irr", "correct", "n", "pair_ok"]


def item_counts(df, items):
    d = df.assign(ok=df.pred == df.truth)
    g = d.groupby("sample_id")
    c = pd.DataFrame({
        "tp_rel": g.apply(lambda x: ((x.pred == "relevant") & (x.truth == "relevant")).sum(), include_groups=False),
        "pred_rel": g.apply(lambda x: (x.pred == "relevant").sum(), include_groups=False),
        "gt_rel": g.apply(lambda x: (x.truth == "relevant").sum(), include_groups=False),
        "tp_irr": g.apply(lambda x: ((x.pred == "irrelevant") & (x.truth == "irrelevant")).sum(), include_groups=False),
        "pred_irr": g.apply(lambda x: (x.pred == "irrelevant").sum(), include_groups=False),
        "gt_irr": g.apply(lambda x: (x.truth == "irrelevant").sum(), include_groups=False),
        "correct": g.ok.sum(), "n": g.size(),
        "pair_ok": g.apply(lambda x: float(len(x) == 2 and x.ok.all()), include_groups=False)})
    return c.reindex(items)[_CNT].to_numpy(float)


def _from_sums(S, n_items):
    """macro-F1, accuracy, pair accuracy from summed counts (rows = resamples)."""
    def f1(tp, pr, gt):
        p = np.divide(tp, np.maximum(pr, 1))
        r = np.divide(tp, np.maximum(gt, 1))
        return np.where(p + r > 0, 2 * p * r / np.where(p + r > 0, p + r, 1), 0.0)
    mf1 = (f1(S[:, 0], S[:, 1], S[:, 2]) + f1(S[:, 3], S[:, 4], S[:, 5])) / 2
    return mf1, S[:, 6] / S[:, 7], S[:, 8] / n_items


def _resample_weights(n_items, cfg):
    """Bootstrap weights (B x n_items): how often each item is drawn; same draws for every method (paired)."""
    b = cfg["bootstrap"]
    rng = np.random.default_rng(b["seed"])
    idx = rng.integers(0, n_items, size=(b["resamples"], n_items))
    W = np.zeros((b["resamples"], n_items))
    np.add.at(W, (np.repeat(np.arange(b["resamples"]), n_items), idx.ravel()), 1)
    return W


def _ci(v, cfg):
    q = cfg["bootstrap"]["ci"]
    return [float(np.nanpercentile(v, (1 - q) / 2 * 100)), float(np.nanpercentile(v, (1 + q) / 2 * 100))]


def bootstrap(df, cfg, items=None, W=None):
    """Percentile CIs from item-level resampling (both questions of an item stay together)."""
    items = items if items is not None else np.array(sorted(df.sample_id.unique()))
    W = W if W is not None else _resample_weights(len(items), cfg)
    f1, acc, pair = _from_sums(W @ item_counts(df, items), len(items))
    return {"accuracy_ci": _ci(acc, cfg), "macro_f1_ci": _ci(f1, cfg), "pair_accuracy_ci": _ci(pair, cfg)}


def binarise(pred):
    return (pred == "relevant").astype(int)


# ---------------------------------------------------------------- analyses
def type_prior(preds):
    """Zero-cost baseline (C4): majority label of the question class, leave-one-item-out."""
    q = preds[preds.method == "M1"][["sample_id", "label", "truth", "question_class", "misleader",
                                     "chart_type"]].copy()
    out = []
    for _, r in q.iterrows():
        rest = q[(q.sample_id != r.sample_id) & (q.question_class == r.question_class)]
        share = (rest.truth == "relevant").mean() if len(rest) else 0.5
        out.append("relevant" if share >= 0.5 else "irrelevant")
    return q.assign(method="TP", pred=out)


def paired_tests(allp, cfg, contrasts=None, family="prespecified"):
    """Prespecified contrasts (CONTRASTS). Primary: paired item-level bootstrap 95% CI of the macro-F1 difference;
    significance: paired item-level permutation test (the two methods' predictions swapped within an item),
    two-sided, Holm-corrected across the contrasts that could be computed. Secondary: pair-accuracy difference CI.
    Same resamples (seed) for every contrast."""
    b = cfg["bootstrap"]
    items = np.array(sorted(allp.sample_id.unique()))
    W = _resample_weights(len(items), cfg)
    rng = np.random.default_rng(b["seed"] + 1)
    Sw = rng.integers(0, 2, size=(b["resamples"], len(items))).astype(float)   # 1 = swap within item
    rows = []
    for a, c in (contrasts or CONTRASTS):
        A, B = allp[allp.method == a], allp[allp.method == c]
        if not len(A) or not len(B):
            continue
        CA, CB = item_counts(A, items), item_counts(B, items)
        fa, _, pa = _from_sums(CA.sum(0, keepdims=True), len(items))
        fb, _, pb = _from_sums(CB.sum(0, keepdims=True), len(items))
        d_obs, dp_obs = float(fa[0] - fb[0]), float(pa[0] - pb[0])
        bfa, _, bpa = _from_sums(W @ CA, len(items))
        bfb, _, bpb = _from_sums(W @ CB, len(items))
        pfa, _, _ = _from_sums((1 - Sw) @ CA + Sw @ CB, len(items))
        pfb, _, _ = _from_sums(Sw @ CA + (1 - Sw) @ CB, len(items))
        perm = pfa - pfb
        p = (1 + np.sum(np.abs(perm) >= abs(d_obs) - 1e-12)) / (len(perm) + 1)
        rows.append(dict(contrast=f"{a} vs {c}", a=a, b=c, family=family,
                         added_after_poc=(a, c) in ADDED_AFTER_POC or family != "prespecified",
                         macro_f1_a=float(fa[0]), macro_f1_b=float(fb[0]), macro_f1_diff=d_obs,
                         macro_f1_diff_ci=_ci(bfa - bfb, cfg), p_perm=float(p),
                         pair_acc_diff=dp_obs, pair_acc_diff_ci=_ci(bpa - bpb, cfg)))
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm"] = multipletests(t.p_perm, method="holm")[1]
        t["significant_0.05"] = t.p_holm < 0.05
    return t


QTEXT_TFIDF = dict(analyzer="char", ngram_range=(1, 4), lowercase=False, sublinear_tf=True, min_df=1)


def detached_qmark(s):
    """PlotQA's detached question mark: the question ends with ' ?' (space before '?')."""
    return str(s).rstrip().endswith(" ?")


def normalise_question(s):
    """Stripped, lower-cased, whitespace collapsed, the space before the final '?' removed."""
    return re.sub(r"\s+\?$", "?", re.sub(r"\s+", " ", str(s).strip().lower()))


def cv_baselines(preds, qtext, cfg):
    """B2 (metadata: one-hot question type + target misleader), QT (character 1-4-gram TF-IDF of the question) and
    QTN (the same on normalised questions) as logistic regressions, plus the Q-rule QR (no fitting); out-of-fold predictions from 5-fold CV grouped by item (both questions of an item in the
    same fold), preprocessing fitted inside each training fold, fixed hyperparameters, no search."""
    q = preds[preds.method == "M1"][["sample_id", "label", "truth", "question_class", "misleader",
                                     "chart_type"]].merge(qtext, on=["sample_id", "label"]).reset_index(drop=True)
    q["question_norm"] = q.question.map(normalise_question)
    y = (q.truth == "relevant").astype(int).to_numpy()
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=cfg["seed"])
    lr = dict(C=1.0, solver="lbfgs", max_iter=1000, class_weight=None)
    specs = {
        "B2": Pipeline([("enc", ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"),
                                                    ["question_class", "misleader"])])),
                        ("lr", LogisticRegression(**lr))]),
    }
    for name, col in [("QT", "question"), ("QTN", "question_norm")]:
        specs[name] = Pipeline([("enc", ColumnTransformer([("tfidf", TfidfVectorizer(**QTEXT_TFIDF), col)])),
                                ("lr", LogisticRegression(**lr))])
    from sklearn.base import clone
    out, timing = [], {}
    folds = list(cv.split(q, y, groups=q.sample_id))
    for name, pipe in specs.items():
        pred = np.empty(len(q), dtype=object)
        fold_s = []
        for tr, te in folds:
            t0 = time.perf_counter()
            m = clone(pipe).fit(q.iloc[tr], y[tr])
            fold_s.append(time.perf_counter() - t0)
            pred[te] = np.where(m.predict(q.iloc[te]) == 1, "relevant", "irrelevant")
        timing[name] = dict(fold_seconds=fold_s, total_seconds=sum(fold_s))
        out.append(q.drop(columns=["question", "question_norm"]).assign(method=name, pred=pred))
    base = q.drop(columns=["question", "question_norm"])
    b1 = base.assign(method="B1", pred="relevant")
    qr = base.assign(method="QR", pred=np.where(q.question.map(detached_qmark), "relevant", "irrelevant"))
    return pd.concat(out + [b1, qr], ignore_index=True), timing, (q, y, folds, specs)


def fit_memory(q, y, folds, specs):
    """Peak Python heap (tracemalloc) while fitting one fold of each fitted baseline; for the training-cost table."""
    from sklearn.base import clone
    out = {}
    for name, pipe in specs.items():
        tr, _ = folds[0]
        tracemalloc.start()
        clone(pipe).fit(q.iloc[tr], y[tr])
        out[name] = tracemalloc.get_traced_memory()[1] / 2 ** 20
        tracemalloc.stop()
    return out


def text_only_preds(extra_run, questions):
    """M2-T predictions (Qwen, M2 prompt without the image) from the Phase 2 extra run, if it exists."""
    path = os.path.join(extra_run, "raw", "qwen.jsonl") if extra_run else ""
    if not path or not os.path.exists(path):
        return pd.DataFrame()
    from grade import GT, parse_yes_no
    rows = []
    for r in read_jsonl(path):
        if r["method"] != "m2_text_only":
            continue
        q = questions.loc[(r["sample_id"], r["label"])]
        rows.append(dict(method="M2T", sample_id=r["sample_id"], label=r["label"], truth=GT[r["label"]],
                         misleader=q.misleader, question_class=q.question_class, chart_type=q.chart_type,
                         pred={"yes": "relevant", "no": "irrelevant"}.get(parse_yes_no(r["output"]), "parse_error")))
    return pd.DataFrame(rows)


def method_agreement(preds):
    w = preds.pivot_table(index=["sample_id", "label"], columns="method", values="pred", aggfunc="first")
    rows = []
    for a, b in combinations([m for m in METHODS if m in w], 2):
        rows.append(dict(a=a, b=b, kappa=float(cohen_kappa_score(w[a], w[b])), raw_agreement=float((w[a] == w[b]).mean())))
    gt = preds.drop_duplicates(["sample_id", "label"]).set_index(["sample_id", "label"]).truth
    correct = w.eq(gt, axis=0)
    hard = correct[~correct.any(axis=1)].index.tolist()
    return pd.DataFrame(rows), correct, hard


def stratified(preds, by):
    rows = []
    for (m, k), g in preds.groupby(["method", by]):
        rows.append(dict(method=m, **{by: k}, n=len(g), accuracy=float((g.pred == g.truth).mean()),
                         predicted_relevant_rate=float((g.pred == "relevant").mean())))
    return pd.DataFrame(rows)


def value_of_information(strat):
    w = strat.pivot_table(index="misleader", columns="method", values="accuracy")
    out = pd.DataFrame(index=w.index)
    for m in ["M2", "M3"]:
        if m in w and "M1" in w:
            out[f"{m}-M1"] = w[m] - w["M1"]
    out["n"] = strat[strat.method == "M1"].set_index("misleader").n
    return out.reset_index()


def diagnosis(preds):
    """M3: did the CoT name the true misleader? M0 detections as a condition for M1 (analysis 7)."""
    rows = []
    m3 = preds[preds.method == "M3"]
    for named, g in m3.groupby(m3.named_true_misleader.map({1.0: "yes", 0.0: "no"}).fillna("unparsed")):
        rows.append(dict(analysis="M3 accuracy | M3 named true misleader", condition=named, n=len(g),
                         accuracy=float((g.pred == g.truth).mean())))
    m0 = preds[preds.method == "M0"].set_index(["sample_id", "label"]).named_true_misleader
    m1 = preds[preds.method == "M1"].set_index(["sample_id", "label"])
    m1 = m1.assign(m0_named=m0.reindex(m1.index).map({1.0: "yes", 0.0: "no"}).fillna("unparsed"))
    for named, g in m1.groupby("m0_named"):
        rows.append(dict(analysis="M1 accuracy | M0 detected true misleader", condition=named, n=len(g),
                         accuracy=float((g.pred == g.truth).mean())))
    det = preds[preds.method == "M0"].drop_duplicates("sample_id")
    per = det.groupby("misleader").agg(n_charts=("sample_id", "size"),
                                       detection_recall=("named_true_misleader", "mean"),
                                       any_flag_rate=("pred", lambda p: (p == "relevant").mean())).reset_index()
    return pd.DataFrame(rows), per


def target_diagnostics(preds, audit_path):
    """Target-misleader metrics (C4, B6): M0 target recall/precision on the misleading chart, the share of M0 flags
    that name a feature the spec audit finds on the ORIGINAL chart (pre-existing), M3's defect list (mean length,
    target precision), and M1-M3 on the spec-clean subset (original chart without any spec-flagged feature)."""
    out = {}
    m0 = preds[preds.method == "M0"].drop_duplicates("sample_id")
    flags = [d.split(";") if isinstance(d, str) and d else [] for d in m0.defects]
    n_flags = sum(len(f) for f in flags)
    hit = [t in f for t, f in zip(m0.misleader, flags)]
    out.update(m0_charts=len(m0), m0_flags=n_flags, m0_charts_any_flag=int(sum(bool(f) for f in flags)),
               m0_target_recall=float(np.mean(hit)), m0_target_precision=float(sum(hit) / n_flags) if n_flags else np.nan,
               m0_mean_flags=float(n_flags / len(m0)))
    m3 = preds[(preds.method == "M3") & preds.defects.notna()]
    lists = [d.split(";") if d else [] for d in m3.defects.astype(str).replace("nan", "")]
    n3 = sum(len(x) for x in lists)
    out.update(m3_mean_defects=float(n3 / len(lists)) if lists else np.nan,
               m3_target_precision=float(sum(t in x for t, x in zip(m3.misleader, lists)) / n3) if n3 else np.nan)
    if not audit_path or not os.path.exists(audit_path):
        return out, pd.DataFrame()
    from phase2_extra.audit_original_charts import FEATURE_TO_MISLEADER
    au = pd.read_csv(audit_path)
    orig = au[au.version == "original"].set_index("sample_id")
    pre = {sid: {FEATURE_TO_MISLEADER[f] for f in FEATURE_TO_MISLEADER if r[f]} for sid, r in orig.iterrows()}
    nontarget = [(sid, x) for sid, t, f in zip(m0.sample_id, m0.misleader, flags) for x in f if x != t]
    out.update(m0_nontarget_flags=len(nontarget),
               m0_flags_preexisting=int(sum(x in pre.get(sid, set()) for sid, x in nontarget)),
               m0_flags_preexisting_share=float(sum(x in pre.get(sid, set()) for sid, x in flags_all)
                                                / n_flags) if (flags_all := [(sid, x) for sid, f in
                                                                             zip(m0.sample_id, flags) for x in f])
               else np.nan,
               spec_clean_items=int((orig.n_features == 0).sum()), orig_charts=int(len(orig)))
    clean = set(orig.index[orig.n_features == 0])
    rows = []
    for m in ["M0", "M1", "M2", "M3", "M4"]:
        for subset, g in [("all", preds[preds.method == m]), ("spec-clean", preds[(preds.method == m) &
                                                                                   preds.sample_id.isin(clean)])]:
            if len(g):
                rows.append(dict(method=m, subset=subset, n_items=g.sample_id.nunique(), n=len(g),
                                 accuracy=float((g.pred == g.truth).mean()),
                                 macro_f1=macro_f1(g.truth.to_numpy(), g.pred.to_numpy())))
    return out, pd.DataFrame(rows)


def answer_is_text(gold):
    """Answer type as in eda_phase2.answer_type: yes/no, numeric, else text."""
    g = str(gold).strip()
    if g.lower() in ("yes", "no"):
        return False
    try:
        float(g.replace(",", ""))
        return False
    except ValueError:
        return True


def _cpu_name():
    try:
        import subprocess
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"]).decode().strip()
    except Exception:
        return platform.processor() or platform.machine()


def _ram_gib():
    try:
        import subprocess
        return round(int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 2 ** 30, 1)
    except Exception:
        try:
            return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30, 1)
        except Exception:
            return None


def flip_by_model(oc, preds):
    """Committee flip rate per misleader on relevant questions: share of C->W among original-correct questions,
    for each committee model and for the majority (>= 2 of 3 correct on the original, then >= 2 of 3 wrong on the
    misleading chart). Descriptive; n per cell."""
    mis = preds[preds.method == "M1"][["sample_id", "label", "misleader"]]
    rel = oc[oc.label == "affected"].merge(mis, on=["sample_id", "label"])
    rows = []
    for m, g in rel.groupby("model"):
        c = g[g.clean_correct.astype(bool)]
        for mi, h in c.groupby("misleader"):
            rows.append(dict(misleader=mi, who=m, n=len(h), flip_rate=float((h.outcome == "CI").mean())))
    maj = rel.groupby(["sample_id", "misleader"]).agg(cc=("clean_correct", "sum"), mc=("mis_correct", "sum")).reset_index()
    maj = maj[maj.cc >= 2]
    for mi, h in maj.groupby("misleader"):
        rows.append(dict(misleader=mi, who="majority", n=len(h), flip_rate=float((h.mc <= 1).mean())))
    return pd.DataFrame(rows).sort_values(["misleader", "who"])


def committee_analyses(oc, preds, qa):
    dist = oc.groupby(["model", "label", "outcome"]).size().unstack(fill_value=0).reindex(columns=OUTCOMES,
                                                                                            fill_value=0)
    m4 = preds[preds.method == "M4"].copy()
    m4["n_CI"] = m4.votes.str.count(":CI")
    m4["n_CC"] = m4.votes.str.count(":CC")
    pattern = m4.groupby(["label", "n_CI", "n_CC"]).size().rename("n").reset_index()
    # dissent: which member disagrees with a decided majority
    dis = []
    piv = oc.pivot_table(index=["sample_id", "label"], columns="model", values="outcome", aggfunc="first")
    for (sid, lab), r in piv.iterrows():
        dec = m4.set_index(["sample_id", "label"]).pred.get((sid, lab))
        if dec not in CLASSES:
            continue
        want = "CI" if dec == "relevant" else "CC"
        for m in r.index:
            dis.append(dict(model=m, label=lab, dissent=r[m] != want))
    dissent = pd.DataFrame(dis).groupby(["model", "label"]).dissent.mean().unstack() if dis else pd.DataFrame()
    # flip rate per misleader (CI among clean-correct), by GT class
    cc = oc[oc.clean_correct].merge(preds[preds.method == "M1"][["sample_id", "label", "misleader"]],
                                    on=["sample_id", "label"])
    flip = cc.assign(flip=cc.outcome == "CI").groupby(["misleader", "label"]).flip.agg(["mean", "size"]).reset_index()
    # QA accuracy clean vs misleading by GT class; targeted deception
    acc = qa.groupby(["model", "label", "set"]).correct.mean().unstack()
    wrong_mis = qa[(qa.set == "misleading") & (~qa.correct.astype(bool)) & (qa.label == "affected")]
    targeted = wrong_mis.groupby("model").targeted_deception.agg(["mean", "size"]).rename(
        columns={"mean": "targeted_rate", "size": "n_wrong_affected_misleading"})
    # common-mode failures: identical wrong answers across members on the misleading chart
    wm = qa[(qa.set == "misleading") & (~qa.correct.astype(bool))]
    same = wm.assign(a=wm.answer.str.lower().str.strip()).groupby(["sample_id", "label"]).a.agg(
        lambda s: s.duplicated(keep=False).any() if len(s) > 1 else np.nan).dropna()
    common = dict(questions_with_2plus_wrong=int(len(same)), share_identical_wrong=float(same.mean()) if len(same) else np.nan)
    return dist, pattern, dissent, flip, acc, targeted, common


def rq2(preds, oc):
    """Agreement between Qwen's relevance predictions and observed flips (clean-correct only)."""
    rows = []
    targets = {f"flip_{m}": oc[oc.model == m] for m in COMMITTEE}
    for meth in ["M0", "M1", "M2", "M3"]:
        p = preds[preds.method == meth].set_index(["sample_id", "label"]).pred
        for tname, o in targets.items():
            o = o[o.clean_correct].set_index(["sample_id", "label"])
            j = o.join(p, how="inner")
            j = j[j.pred.isin(CLASSES)]
            if len(j) < 2:
                continue
            y, x = (j.outcome == "CI").astype(int), binarise(j.pred)
            rows.append(dict(method=meth, target=tname, relation="self" if tname == "flip_qwen" else "peer", n=len(j),
                             kappa=float(cohen_kappa_score(x, y)) if len(set(x)) > 1 or len(set(y)) > 1 else np.nan,
                             mcc=float(matthews_corrcoef(x, y)) if len(set(x)) > 1 and len(set(y)) > 1 else 0.0,
                             p_flip_given_rel=float(y[x == 1].mean()) if (x == 1).any() else np.nan,
                             p_flip_given_irr=float(y[x == 0].mean()) if (x == 0).any() else np.nan))
        m4 = preds[preds.method == "M4"].set_index(["sample_id", "label"]).pred
        j = pd.DataFrame(dict(p=p, t=m4)).dropna()
        j = j[j.p.isin(CLASSES) & j.t.isin(CLASSES)]
        if len(j) > 1:
            x, y = binarise(j.p), binarise(j.t)
            rows.append(dict(method=meth, target="majority_flip(M4)", relation="majority", n=len(j),
                             kappa=float(cohen_kappa_score(x, y)),
                             mcc=float(matthews_corrcoef(x, y)) if len(set(x)) > 1 and len(set(y)) > 1 else 0.0,
                             p_flip_given_rel=float(y[x == 1].mean()) if (x == 1).any() else np.nan,
                             p_flip_given_irr=float(y[x == 0].mean()) if (x == 0).any() else np.nan))
    t = pd.DataFrame(rows)
    if len(t):
        t["flip_rate_difference"] = t.p_flip_given_rel - t.p_flip_given_irr
    return t


def cost_table(run, summary):
    rows, per_method = [], []
    for envf in sorted(glob.glob(os.path.join(run, "logs", "*", "env.json"))):
        model = os.path.basename(os.path.dirname(envf))
        env = json.load(open(envf))
        tim = pd.DataFrame(read_jsonl(os.path.join(run, "logs", model, "timing.jsonl")))
        n_gpu = len(env.get("env", {}).get("gpus") or []) or 0
        peak = {}
        vf = os.path.join(run, "logs", model, "vram_trace.csv")
        if os.path.exists(vf):
            v = pd.read_csv(vf)
            if len(v):
                peak = v.groupby("gpu").mem_used_mib.max().to_dict()
        gen = float(tim.seconds.sum()) if len(tim) else 0.0
        rows.append(dict(model=model, repo=env["model_cfg"]["repo"], backend=env.get("backend"),
                         gpus=", ".join(g["name"] for g in env.get("env", {}).get("gpus") or []) or "none",
                         n_calls=int(tim.n.sum()) if len(tim) else 0, download_s=round(env.get("download_seconds") or 0, 1),
                         load_s=round(env.get("load_seconds") or 0, 1), generate_s=round(gen, 1),
                         gpu_seconds=round(gen * n_gpu, 1),
                         s_per_call=round(gen / tim.n.sum(), 3) if len(tim) and tim.n.sum() else np.nan,
                         prompt_tokens=int(tim.prompt_tokens.sum()) if len(tim) else 0,
                         output_tokens=int(tim.output_tokens.sum()) if len(tim) else 0,
                         truncated_outputs=int(tim.truncated.sum()) if len(tim) else 0,
                         peak_vram_mib_per_gpu=json.dumps({str(k): int(x) for k, x in peak.items()}),
                         peak_vram_mib_total=int(sum(peak.values())) if peak else np.nan))
        if len(tim):
            for meth, g in tim.groupby("method"):
                per_method.append(dict(model=model, method=meth, n_calls=int(g.n.sum()), generate_s=round(g.seconds.sum(), 1),
                                       gpu_seconds=round(g.seconds.sum() * n_gpu, 1),
                                       s_per_call=round(g.seconds.sum() / g.n.sum(), 3),
                                       prompt_tokens=int(g.prompt_tokens.sum()), output_tokens=int(g.output_tokens.sum()),
                                       mean_output_tokens=round(g.output_tokens.sum() / g.n.sum(), 1)))
    pm = pd.DataFrame(per_method)
    if len(pm):
        key = {"m0_detect": "M0", "m1_plain": "M1", "m2_defect_aware": "M2", "m3_cot": "M3"}
        f1 = {r["method"]: r["macro_f1"] for r in summary}
        pm["relevance_method"] = pm.method.map(key)
        pm["macro_f1_per_gpu_hour"] = [f1.get(m, np.nan) / (s / 3600) if isinstance(m, str) and s > 0 else np.nan
                                       for m, s in zip(pm.relevance_method, pm.gpu_seconds)]
    return pd.DataFrame(rows), pm


# ---------------------------------------------------------------- figures
def _style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def figures(run, summary, strat, dist):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    fig_dir = os.path.join(run, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2})

    # 1. macro-F1 per method with bootstrap CI (one series -> no legend; title names it)
    s = pd.DataFrame(summary)
    s = s[s.method.isin(METHODS + ["TP"])].iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    y = np.arange(len(s))
    ax.barh(y, s.macro_f1, height=0.45, color=CAT[0])
    lo = s.macro_f1 - s.macro_f1_ci.str[0]
    hi = s.macro_f1_ci.str[1] - s.macro_f1
    ax.errorbar(s.macro_f1, y, xerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=1.2, capsize=3)
    for yi, v in zip(y, s.macro_f1):
        ax.text(0.01, yi, f"{v:.2f}", va="center", ha="left", color="#ffffff", fontsize=9, fontweight="bold")
    ax.axvline(1 / 3, color=AXIS, linestyle="--", linewidth=1)
    ax.set_ylim(-1.0, len(s) - 0.5)
    ax.text(1 / 3, -0.8, " always 'relevant' = 0.33", color=INK2, fontsize=8, va="center")
    ax.set_yticks(y, [METHOD_NAMES[m] for m in s.method])
    ax.set_xlim(0, 1)
    ax.set_xlabel("macro-F1 (95% bootstrap CI over items)")
    ax.set_title("Relevance classification on misleading charts: macro-F1", loc="left", fontsize=11)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "01_macro_f1.png"), dpi=160)
    plt.close(fig)

    # 2. accuracy heatmap misleader x method (sequential one-hue ramp, n in every cell)
    w = strat[strat.method.isin(METHODS)].pivot_table(index="misleader", columns="method", values="accuracy")
    n = strat[strat.method == "M1"].set_index("misleader").n
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(w.to_numpy(), cmap=ListedColormap(SEQ), vmin=0, vmax=1, aspect="auto")
    for i in range(w.shape[0]):
        for j in range(w.shape[1]):
            v = w.iat[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="#ffffff" if v >= 0.45 else INK)
    ax.set_xticks(range(w.shape[1]), w.columns)
    ax.set_yticks(range(w.shape[0]), [f"{m} (n={n.get(m, 0)})" for m in w.index])
    ax.set_title("Accuracy by misleader (descriptive; PoC cells are small)", loc="left", fontsize=11)
    cb = fig.colorbar(im, ax=ax, fraction=0.04)
    cb.outline.set_visible(False)
    cb.set_label("accuracy", color=INK2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "02_accuracy_by_misleader.png"), dpi=160)
    plt.close(fig)

    # 3. committee outcome distribution (stacked, 2px surface gaps, counts printed, legend); report terms
    if len(dist):
        d = dist.reset_index()
        mname = {"qwen": "Qwen2.5-VL", "internvl": "InternVL3", "kimi": "Kimi-VL"}
        lname = {"affected": "relevant", "unaffected": "irrelevant"}
        oname = {"CC": "C\u2192C", "CI": "C\u2192W", "IC": "W\u2192C", "II": "W\u2192W"}
        d["row"] = d.model.map(mname).fillna(d.model) + ", " + d.label.map(lname).fillna(d.label)
        d = d.iloc[::-1]
        tot = d[OUTCOMES].sum(axis=1)
        fig, ax = plt.subplots(figsize=(7, 3.6))
        left = np.zeros(len(d))
        for k, o in enumerate(OUTCOMES):
            v = (d[o] / tot).to_numpy()
            ax.barh(range(len(d)), v, left=left, height=0.55, color=CAT[k], edgecolor="#ffffff", linewidth=2,
                    label=oname[o])
            for i, (vi, ci) in enumerate(zip(v, d[o])):
                if vi > 0.07:
                    ax.text(left[i] + vi / 2, i, str(ci), ha="center", va="center", fontsize=8,
                            color="#0b0b0b" if CAT[k] == "#f2a600" else "#ffffff")
            left += v
        ax.set_yticks(range(len(d)), d.row)
        ax.set_xlim(0, 1)
        ax.set_xlabel("share of questions (original \u2192 misleading chart; C = correct, W = wrong)", fontsize=9)
        ax.set_title("Committee answers (AttackViz test split, PoC; 68 questions per bar)", loc="left", fontsize=10)
        ax.legend(ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.22), fontsize=9)
        _style(ax)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "03_committee_outcomes.png"), dpi=160)
        plt.close(fig)


# ---------------------------------------------------------------- report
def md(df, floatfmt=".3f", index=False):
    if df is None or len(df) == 0:
        return "_(empty)_\n"
    return df.to_markdown(index=index, floatfmt=floatfmt) + "\n"


def error_gallery(preds, raw_by_id, k=2):
    lines = []
    for m in ["M0", "M1", "M2", "M3"]:
        g = preds[preds.method == m]
        for (tr, pr), cell in g.groupby(["truth", "pred"]):
            if tr == pr:
                continue
            lines.append(f"**{m}: human = {tr}, predicted = {pr}** ({len(cell)} questions)\n")
            for _, r in cell.head(k).iterrows():
                q = raw_by_id.get((r.sample_id, r.label), {})
                lines.append(f"- `{r.sample_id}` {r.misleader} / {r.question_class}: *{q.get('question', '')}*"
                             f" — gold `{q.get('gold', '')}`")
            lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--record-timing", action="store_true",
                    help="also write metrics/cpu_timing.json (B2 fit and analysis wall-clock time)")
    ap.add_argument("--extra-run", default=None,
                    help="Phase 2 extra run (results/phase2_extra/run): adds M2-T to RQ1 and the contrasts")
    ap.add_argument("--audit", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                                                    "results", "phase2_extra", "original_chart_audit.csv"),
                    help="original-chart audit (phase2_extra/audit_original_charts.py)")
    a = ap.parse_args()
    t_start = time.perf_counter()
    cfg = load_config()
    run = a.run_dir
    gd, md_dir = os.path.join(run, "graded"), os.path.join(run, "metrics")
    os.makedirs(md_dir, exist_ok=True)
    preds = pd.read_csv(os.path.join(gd, "predictions.csv"), dtype={"named_true_misleader": object})
    preds["named_true_misleader"] = preds.named_true_misleader.map(
        {"True": 1.0, "False": 0.0, True: 1.0, False: 0.0})
    qa = pd.read_csv(os.path.join(gd, "qa.csv"))
    oc = pd.read_csv(os.path.join(gd, "outcomes.csv"))
    manifest = json.load(open(os.path.join(run, "manifest.json")))
    status = json.load(open(os.path.join(run, "run_status.json"))) if os.path.exists(
        os.path.join(run, "run_status.json")) else {}

    tp = type_prior(preds)
    qtext = qa[["sample_id", "label", "question"]].drop_duplicates(["sample_id", "label"])
    bl, bl_seconds, fitdata = cv_baselines(preds, qtext, cfg)
    qtab = preds[preds.method == "M1"].set_index(["sample_id", "label"], drop=False)
    m2t = text_only_preds(a.extra_run, qtab)
    allp = pd.concat([preds, tp, bl, m2t], ignore_index=True)

    # 1-2. per-method metrics with CIs (one set of item resamples for all methods), confusion matrices
    items = np.array(sorted(preds.sample_id.unique()))
    W = _resample_weights(len(items), cfg)
    summary = []
    for m in METHODS + BASELINES + ["M2T"]:
        g = allp[allp.method == m]
        if len(g):
            summary.append(dict(method=m, name=METHOD_NAMES[m], **metrics(g), **bootstrap(g, cfg, items, W)))
    sm = pd.DataFrame(summary)
    sm.to_csv(os.path.join(md_dir, "rq1_summary.csv"), index=False)
    conf = allp.groupby(["method", "truth", "pred"]).size().unstack(fill_value=0)
    conf.to_csv(os.path.join(md_dir, "rq1_confusion.csv"))
    items = []
    for (m, sid), g in preds.groupby(["method", "sample_id"]):
        ok = g.set_index("label").apply(lambda r: r.pred == r.truth, axis=1)
        items.append(dict(method=m, outcome="both right" if ok.all() else "only relevant right" if ok.get("affected", False)
                     else "only irrelevant right" if ok.get("unaffected", False) else "both wrong"))
    item_tab = pd.DataFrame(items).groupby(["method", "outcome"]).size().unstack(fill_value=0)
    item_tab.to_csv(os.path.join(md_dir, "rq1_item_outcomes.csv"))

    # 3. prespecified contrasts: paired item-level bootstrap CI + permutation test, Holm-corrected
    mc = pd.concat([paired_tests(allp, cfg), paired_tests(allp, cfg, EXPLORATORY, "exploratory")],
                   ignore_index=True)
    mc.to_csv(os.path.join(md_dir, "rq1_contrasts.csv"), index=False)
    tdiag, spec_clean = target_diagnostics(preds, a.audit)
    spec_clean.to_csv(os.path.join(md_dir, "spec_clean_subset.csv"), index=False)
    # 4. method overlap
    agree, correct, hard = method_agreement(preds)
    agree.to_csv(os.path.join(md_dir, "method_agreement.csv"), index=False)
    correct.astype(int).to_csv(os.path.join(md_dir, "correct_by_method.csv"))
    # 6, 13. strata
    s_mis, s_cls = stratified(allp, "misleader"), stratified(allp, "question_class")
    s_mis.to_csv(os.path.join(md_dir, "rq3_by_misleader.csv"), index=False)
    s_cls.to_csv(os.path.join(md_dir, "rq3_by_question_class.csv"), index=False)
    voi = value_of_information(s_mis)
    voi.to_csv(os.path.join(md_dir, "value_of_information.csv"), index=False)
    # 7. diagnosis
    diag, det = diagnosis(preds)
    diag.to_csv(os.path.join(md_dir, "diagnosis.csv"), index=False)
    det.to_csv(os.path.join(md_dir, "m0_detection_by_misleader.csv"), index=False)
    # 8, 9, 12. committee
    dist, pattern, dissent, flip, qacc, targeted, common = committee_analyses(oc, preds, qa)
    dist.to_csv(os.path.join(md_dir, "committee_outcomes.csv"))
    pattern.to_csv(os.path.join(md_dir, "committee_vote_patterns.csv"), index=False)
    flip.to_csv(os.path.join(md_dir, "flip_rate_by_misleader.csv"), index=False)
    qacc.to_csv(os.path.join(md_dir, "qa_accuracy.csv"))
    targeted.to_csv(os.path.join(md_dir, "targeted_deception.csv"))
    # 10-11. RQ2
    r2 = rq2(preds, oc)
    r2.to_csv(os.path.join(md_dir, "rq2_relevance_vs_flip.csv"), index=False)
    # 14. question form
    q = preds[preds.method == "M1"].merge(qa[["sample_id", "label", "question"]].drop_duplicates(), on=["sample_id", "label"])
    q["n_words"] = q.question.str.split().str.len()
    qlen = q.groupby("label").n_words.describe()
    len_auc = roc_auc_score((q.label == "affected").astype(int), q.n_words)
    cls_mix = pd.crosstab(q.question_class, q.label)
    gold = qa[["sample_id", "label", "gold"]].drop_duplicates(["sample_id", "label"])
    q = q.merge(gold, on=["sample_id", "label"])
    q["text_answer"] = q.gold.map(answer_is_text)
    q["detached"] = q.question.map(detached_qmark)
    qform = dict(
        detached_share={lab: float(g.detached.mean()) for lab, g in q.groupby("label")},
        text_answer_share={lab: float(g.text_answer.mean()) for lab, g in q.groupby("label")},
        n={lab: int(len(g)) for lab, g in q.groupby("label")})
    fm = flip_by_model(oc, preds)
    fm.to_csv(os.path.join(md_dir, "flip_rate_by_misleader_model.csv"), index=False)
    # 15. judge vs deterministic grader
    jd = qa[qa.judge_correct.notna()]
    judge_stats = dict(n=int(len(jd)), agreement=float((jd.judge_correct.astype(bool) == jd.det_correct.astype(bool)).mean()) if len(jd) else np.nan,
                       kappa=float(cohen_kappa_score(jd.judge_correct.astype(bool), jd.det_correct.astype(bool))) if len(jd) else np.nan,
                       judge_unparsed=int(qa.judge_correct.isna().sum()))
    for f in sorted(glob.glob(os.path.join(run, "raw", "*_check.jsonl"))):
        rows = read_jsonl(f)
        from grade import parse_judge
        ok = [parse_judge(r["output"]) == (r["expected"] == "CORRECT") for r in rows]
        judge_stats[f"{os.path.basename(f)[:-6]}_accuracy_on_hand_labelled"] = float(np.mean(ok)) if ok else np.nan
    disagree = jd[jd.judge_correct.astype(bool) != jd.det_correct.astype(bool)][
        ["model", "set", "question", "gold", "answer", "judge_correct", "det_correct"]]
    disagree.to_csv(os.path.join(md_dir, "judge_vs_deterministic_disagreements.csv"), index=False)
    # 19. cost
    cost, cost_m = cost_table(run, summary)
    cost.to_csv(os.path.join(md_dir, "cost_by_model.csv"), index=False)
    cost_m.to_csv(os.path.join(md_dir, "cost_by_method.csv"), index=False)

    figures(run, summary, s_mis, dist)
    write_json(os.path.join(md_dir, "summary.json"), dict(
        rq1=summary, contrasts=mc.to_dict("records"), rq2=r2.to_dict("records"), judge=judge_stats,
        common_mode=common, hard_core=[list(h) for h in hard], question_length_auc=len_auc,
        target_diagnostics=tdiag, spec_clean=spec_clean.to_dict("records"), question_form=qform,
        grader=str(qa.graded_by.mode().iloc[0]) if len(qa) else None))
    if a.record_timing:      # wall-clock CPU times vary between runs, so they are kept out of summary.json
        mem = fit_memory(*fitdata)
        write_json(os.path.join(md_dir, "cpu_timing.json"), dict(
            baseline_fit_seconds={k: round(v["total_seconds"], 3) for k, v in bl_seconds.items()},
            baseline_fold_seconds={k: [round(s, 4) for s in v["fold_seconds"]] for k, v in bl_seconds.items()},
            baseline_fit_peak_mib={k: round(v, 1) for k, v in mem.items()},
            cpu=_cpu_name(), cpu_count=os.cpu_count(),
            ram_gib=_ram_gib(), python=platform.python_version(),
            analysis_seconds=round(time.perf_counter() - t_start, 1), machine=platform.platform()))

    # ---------------------------------------------------------------- REPORT.md
    reqs = {(r["sample_id"], r["label"]): r for r in read_jsonl(os.path.join(run, "requests", "qwen.jsonl"))
            if r["method"] == "m1_plain"}
    mock = manifest.get("backend") == "mock"
    show = ["method", "name", "n", "macro_f1", "macro_f1_ci", "accuracy", "accuracy_ci", "mcc", "pair_accuracy",
            "pair_accuracy_ci", "predicted_relevant_rate", "coverage", "parse_error_rate", "macro_f1_covered_only"]
    smd = sm[show].copy()
    for c in ["macro_f1_ci", "accuracy_ci", "pair_accuracy_ci"]:
        smd[c] = smd[c].apply(lambda v: f"[{v[0]:.2f}, {v[1]:.2f}]")
    rep = [f"# PoC results — run `{manifest['run_id']}`\n"]
    if mock:
        rep.append("> **MOCK RUN.** Outputs come from the deterministic mock backend, not from models. "
                   "The numbers below only show that the pipeline works; they mean nothing.\n")
    rep += [
        "## Setup\n",
        f"- Data: `{manifest['qa_csv']}` (sha256 `{manifest['qa_csv_sha256'][:16]}…`), "
        f"{manifest['n_items']} items / {manifest['n_questions']} questions (1 relevant + 1 irrelevant per item), test split.",
        f"- Git commit: `{manifest.get('git_commit')}`; seed {manifest['seed']}; bootstrap "
        f"{cfg['bootstrap']['resamples']} item resamples; greedy decoding (temperature 0).",
        f"- Calls: {json.dumps(manifest.get('calls'))}; run status: "
        f"{json.dumps({k: (v['done'], v['expected'], v['complete']) for k, v in status.items()})}",
        "- Methods: M0–M3 = Qwen2.5-VL-32B (AWQ) on the misleading chart; M4 = committee "
        "(Qwen2.5-VL-32B, InternVL3-38B, Kimi-VL-A3B) answering on both charts, graded by the LLM judge "
        f"({cfg['models']['judge']['repo']}) "
        "(≥2 CI → relevant, ≥2 CC → irrelevant, otherwise undetermined = error).\n",
        "## RQ1 — relevance classification (human ground truth)\n", md(smd),
        "TP = type-prior baseline (majority label of the question class, leave-one-item-out); B1 = always relevant; "
        "B2 = logistic regression on metadata (question type + target misleader), out-of-fold from 5-fold CV grouped by item; "
        "M2T = M2 prompt without the image (Phase 2 extra run). M4 abstains (undetermined) on some questions: it "
        "counts as a miss for the true class and adds no false positive; `*_covered_only` = decided questions only.\n",
        "![macro-F1](figures/01_macro_f1.png)\n",
        "### Confusion matrices\n", md(conf, index=True),
        "### Item-level outcomes (both questions of an item)\n", md(item_tab, index=True),
        "### Prespecified contrasts (paired item-level bootstrap CI and permutation test, Holm-corrected)\n", md(mc),
        f"Target-misleader diagnostics: {json.dumps(tdiag)}\n", "Spec-clean subset:\n", md(spec_clean),
        "### Method agreement (Cohen's κ)\n", md(agree),
        f"Questions no method classifies correctly (hard core): {len(hard)}\n",
        "## RQ2 — predicted relevance vs observed answer flips\n",
        "Flip = correct on the clean chart, incorrect on the misleading chart; restricted to clean-correct answers. "
        "`self` = Qwen's own flips, `peer` = another committee member, `majority` = M4 decision.\n", md(r2),
        "## Committee QA\n", "QA accuracy (share correct) by model, human label and chart:\n", md(qacc, index=True),
        "![committee](figures/03_committee_outcomes.png)\n",
        md(dist, index=True), "Vote patterns (number of members with CI / CC):\n", md(pattern),
        "Dissent rate against a decided majority:\n", md(dissent, index=True),
        "Targeted deception (wrong misleading-chart answer equals the AttackViz misleading answer), affected questions:\n",
        md(targeted, index=True), f"Common-mode failures: {json.dumps(common)}\n",
        "## RQ3 — by misleader and question class (descriptive only at PoC size)\n",
        "![heatmap](figures/02_accuracy_by_misleader.png)\n",
        "Value of information (accuracy difference vs M1):\n", md(voi),
        "Accuracy by question class:\n", md(s_cls.pivot_table(index="question_class", columns="method", values="accuracy"), index=True),
        "## Diagnosis (detection vs relevance reasoning)\n", md(diag), "M0 detection by misleader:\n", md(det),
        "## Question form check (C4)\n", "Question-class mix by label:\n", md(cls_mix, index=True),
        f"Question length (words) by label:\n\n{md(qlen, index=True)}\nAUC of length for predicting 'relevant': {len_auc:.3f}\n",
        "## Grading check (C8)\n",
        f"Judge vs deterministic grader: {json.dumps(judge_stats)}. Disagreements: "
        "`metrics/judge_vs_deterministic_disagreements.csv`. Human validation sample (to be graded by a person): "
        "`graded/human_validation_sample.csv`.\n", md(disagree.head(10)),
        "## Runtime and memory (measured)\n", md(cost), md(cost_m),
        "GPU-seconds = generation wall-clock × number of GPUs; peak VRAM = maximum of `nvidia-smi` samples (1 s) per GPU. "
        "vLLM pre-allocates `gpu_memory_utilization` of each GPU, so peak VRAM reflects the reservation, not the minimum need. "
        "Training time is zero (zero-shot).\n",
        "## Error gallery (misclassified examples)\n", error_gallery(preds, reqs),
        "## PoC limitations\n",
        "- 68 items (32 of 100 annotated items dropped in annotation); RQ3 strata are 3–8 items and descriptive only.\n"
        "- Single run per method: no clean-chart control set, no noise-floor repeat, no prompt sweep.\n"
        "- Models run 4-bit (AWQ) or with CPU weight offload in fp16 on 2× T4, not in bf16 as in AttackViz.\n"
        "- Judge is Phi-4 instead of the planned Gemma-3-27B (vLLM refuses Gemma-3 in fp16; T4 has no bf16).\n"
        "- Relevant questions were selected by AttackViz because these committee models flipped on them (circularity, C1): "
        "M4's recall on relevant questions is a replication check, not performance.\n"
        "- The LLM judge is not yet validated against human grades.\n",
    ]
    with open(os.path.join(run, "REPORT.md"), "w") as f:
        f.write("\n".join(rep))
    print(sm[["method", "macro_f1", "accuracy", "pair_accuracy", "coverage"]].to_string(index=False))
    print("report:", os.path.join(run, "REPORT.md"))


if __name__ == "__main__":
    main()
