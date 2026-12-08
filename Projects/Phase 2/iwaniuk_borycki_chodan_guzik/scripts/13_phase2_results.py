"""Step 13: Phase 2 results tables (LaTeX, booktabs), figures (PDF) and a machine-readable numbers file.

Reads only existing outputs (no API call): runs/<run>/{config,usage,evaluations}.json,
results/pilot_14/iaa_and_validation_*.json, results/pilot_14/stability_*.json, results/eda/eda_summary.json,
results/parse/eda_350_parse_diagnostics.csv, results/runtime/runtime_memory.json, data/annotations/pilot_14.

  uv run python scripts/13_phase2_results.py

Writes docs/phase2/tables/t{1..7}*.tex, docs/phase2/figures/f{1..4}*.pdf and
docs/phase2/notes/results_numbers.json. Every number is labelled with its split and n.
Run 07_validate.py (every pilot run, both majority votes) and 10_stability.py first.
"""

import _bootstrap  # noqa: F401  (puts src/ on sys.path)

import csv
import json
import statistics
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from emnlp_audit import paths  # noqa: E402
from emnlp_audit.analysis.bootstrap import bootstrap, effective_strata  # noqa: E402
from emnlp_audit.analysis.iaa import cohens_kappa, load_double_annotations, raw_agreement  # noqa: E402
from emnlp_audit.analysis.stats import proportion  # noqa: E402
from emnlp_audit.analysis.summary import V1_GEMINI_PRICE, normalize_usage  # noqa: E402
from emnlp_audit.analysis.validation import _metrics_for, _pairs, load_adjudicated_labels, reference_labels  # noqa: E402
from emnlp_audit.files import load_sample, read_json, write_json  # noqa: E402

D = "2026-11-29_pilot_14_"
MUSE_FS = D + "meta--muse-ember_rubric-v2.0.0_anon_effort-medium"
MUSE_NX = D + "meta--muse-ember_rubric-v2.0.0_noexamples_anon_effort-medium"
DS_FS = D + "deepseek--deepseek-v4.1-flash_rubric-v2.0.0_anon_effort-medium_rep1"
DS_NX = D + "deepseek--deepseek-v4.1-flash_rubric-v2.0.0_noexamples_anon_effort-medium_rep1"
MUSE_LOW = D + "meta--muse-ember_rubric-v2.0.0_anon_rep1"
MUSE_RAW = D + "meta--muse-ember_rubric-v2.0.0_raw_effort-medium_rep1"
RULES_V2 = "2026-11-16_pilot_14_rule-baseline-v1_rubric-v2.0.0"
RULES_V1 = "2026-11-15_pilot_14_rule-baseline-v1_rubric-v1.0.0"
GEMINI_V1 = "2026-11-15_pilot_14_gemini-2.5-flash_rubric-v1.0.0"
EDA_LLM = "2026-11-29_eda_350_meta--muse-ember_rubric-v2.0.0_noexamples_anon_effort-medium_rep1"  # primary (frozen prompt)
EDA_LLM_FS = "2026-11-29_eda_350_meta--muse-ember_rubric-v2.0.0_anon_effort-medium_rep1"  # sensitivity
EDA_RULES = "2026-11-29_eda_350_rule-baseline-v1.1_rubric-v2.0.0"
ITEMS = ["I1_limitations_section", "I2_specific_limitation", "I3_ethical_risks", "I4_computational_budget",
         "I5_asset_licensing", "I6_ai_assistance"]
ISHORT = {i: i.split("_")[0] for i in ITEMS}
INAME = {"I1_limitations_section": "Limitations section", "I2_specific_limitation": "Specific limitation",
         "I3_ethical_risks": "Ethical risks", "I4_computational_budget": "Compute budget",
         "I5_asset_licensing": "Asset licensing", "I6_ai_assistance": "AI assistance"}
STATUSES = ["not_applicable", "not_reported", "explicitly_reported_inadequate", "adequately_reported", "uncertain"]
SSHORT = {"not_applicable": "NA", "not_reported": "NR", "explicitly_reported_inadequate": "Inad",
          "adequately_reported": "Adeq", "uncertain": "Unc"}
THAEPPRASIT_EMNLP = {2020: 0.048, 2021: 0.042, 2022: 0.978, 2025: 1.0}  # Sec. 4.1 / Fig. 2, p. 51265
OKABE = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "blue": "#0072B2",
         "verm": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}

TAB = paths.REPO_ROOT / "docs" / "phase2" / "tables"
FIG = paths.REPO_ROOT / "docs" / "phase2" / "figures"
NUM = paths.REPO_ROOT / "docs" / "phase2" / "notes" / "results_numbers.json"
RES = paths.RESULTS_DIR / "pilot_14"

plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})


# ----------------------------------------------------------------------------------------- helpers
def f3(x, d=3):
    return "--" if x is None else f"{x:.{d}f}"


def ci(lo, hi, d=2):
    return "--" if lo is None else f"[{lo:.{d}f}, {hi:.{d}f}]"


def c2(x):
    """Compact 2-decimal number without leading zero: 0.87 -> .87, 1.0 -> 1.00, -0.05 -> -.05."""
    if x is None:
        return "--"
    t = f"{x:.2f}"
    return t.replace("0.", ".", 1) if abs(x) < 1 else t


def cic(lo, hi):
    return "--" if lo is None else f"[{c2(lo)}, {c2(hi)}]"


def pct(p):
    return f"{100 * p['rate']:.0f} [{100 * p['ci95_low']:.0f}, {100 * p['ci95_high']:.0f}]"


def msd(xs, d=3):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "--"
    return f"{statistics.mean(xs):.{d}f}$\\pm${statistics.stdev(xs):.{d}f}" if len(xs) > 1 else f3(xs[0], d)


def tex_escape(s):
    return s.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def write_tex(name, body):
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / name).write_text("% generated by scripts/13_phase2_results.py -- do not edit by hand\n" + body,
                            encoding="utf-8")


def report(run_key):
    return read_json(RES / f"iaa_and_validation_{run_key}.json")


def run_dir(run):
    return paths.RUNS_DIR / run


def run_stats(run):
    """Cost, latency, tokens, failures and quote verification of one run folder."""
    d = run_dir(run)
    cfg = read_json(d / "config.json") if (d / "config.json").exists() else {}
    ev = read_json(d / "evaluations.json")
    quoted = [e for e in ev if (e.get("evidence_quote") or "").strip()]
    has_qv = quoted and "quote_verified_in_text" in quoted[0]
    out = {"n_records": len(ev), "n_quoted": len(quoted),
           "quote_verified": sum(1 for e in quoted if e.get("quote_verified_in_text")) if has_qv else None,
           "n_uncertain": sum(e["evidence_status"] == "uncertain" for e in ev)}
    out["quote_rate"] = round(out["quote_verified"] / len(quoted), 4) if has_qv and quoted else None
    if (d / "usage.json").exists():
        us = [u for u in read_json(d / "usage.json") if not u.get("skipped")]
        rows = [normalize_usage(u) for u in us]
        lat = [r["latency"] for r in rows if r["latency"]]
        cost = sum(r["cost"] for r in rows) if all(r["cost"] is not None for r in rows) else \
            sum(r["prompt"] * V1_GEMINI_PRICE["input"] + (r["completion"] + r["reasoning"]) * V1_GEMINI_PRICE["output"]
                for r in rows)
        out.update({
            "n_calls": len(us), "cost_usd": round(cost, 6),
            "cost_source": "provider usage.cost" if all(r["cost"] is not None for r in rows) else
            "tokens x Phase 1 list price (0.15/0.60 USD per M)",
            "latency_mean_sec": round(statistics.mean(lat), 2) if lat else None,
            "latency_p95_sec": round(sorted(lat)[min(len(lat) - 1, int(0.95 * len(lat)))], 2) if lat else None,
            "prompt_tokens_mean": round(statistics.mean(r["prompt"] for r in rows)),
            "completion_tokens_mean": round(statistics.mean(
                r["completion"] + (0 if r["reasoning_in_completion"] else r["reasoning"]) for r in rows)),
            "reasoning_tokens_mean": round(statistics.mean(r["reasoning"] for r in rows)),
            "cached_tokens_share": round(sum(u.get("cached_tokens") or 0 for u in us)
                                         / max(1, sum(r["prompt"] for r in rows)), 4),
            "providers": sorted({u.get("provider") for u in us if u.get("provider")}),
        })
    out["n_invalid_json"] = cfg.get("n_invalid_json_after_retries")
    out["n_missing_items"] = cfg.get("n_items_missing_in_response")
    out["n_quote_failed"] = cfg.get("n_items_quote_verification_failed",
                                    (out["n_quoted"] - out["quote_verified"]) if out["quote_verified"] is not None
                                    else None)
    out["n_retried_calls"] = cfg.get("n_calls_retried")
    return out


def _cm_metrics(cms):
    """Unrounded point metrics from per-item reference x evaluator confusion matrices.

    The validation JSONs store every point estimate rounded to 4 decimals (iaa.raw_agreement,
    iaa.cohens_kappa, validation.macro_f1). Formatting those to 3 decimals rounds twice (e.g.
    79/84 = 0.94048 -> 0.9405 -> 0.941), so the tables are formatted from these exact values instead.
    Returns per-item {macro_f1, macro_f1_all_labels, raw_agreement, kappa} and the pooled overall values."""
    def from_counts(cm):
        classes = sorted(set(cm) | {p for row in cm.values() for p in row})
        n = sum(v for row in cm.values() for v in row.values())
        ref = {c: sum(cm.get(c, {}).values()) for c in classes}
        pred = {c: sum(cm.get(r, {}).get(c, 0) for r in cm) for c in classes}
        agree = sum(cm.get(c, {}).get(c, 0) for c in classes)
        f1s, f1s_all = [], []
        for c in classes:
            if ref[c] == 0 and pred[c] == 0:
                continue
            tp = cm.get(c, {}).get(c, 0)
            prec = tp / pred[c] if pred[c] else 0.0
            rec = tp / ref[c] if ref[c] else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            f1s_all.append(f1)
            if ref[c]:
                f1s.append(f1)
        po = agree / n
        pe = sum(ref[c] / n * pred[c] / n for c in classes)
        kappa = 1.0 if abs(1.0 - pe) < 1e-9 else (po - pe) / (1.0 - pe)
        return {"macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
                "macro_f1_all_labels": sum(f1s_all) / len(f1s_all) if f1s_all else 0.0,
                "raw_agreement": po, "kappa": kappa}

    per_item = {iid: from_counts(cm) for iid, cm in cms.items()}
    pooled = defaultdict(lambda: defaultdict(int))
    for cm in cms.values():
        for r, row in cm.items():
            for c, v in row.items():
                pooled[r][c] += v
    ov = from_counts(pooled)
    overall = {"macro_f1": statistics.mean(m["macro_f1"] for m in per_item.values()),
               "macro_f1_all_labels": statistics.mean(m["macro_f1_all_labels"] for m in per_item.values()),
               "raw_agreement": ov["raw_agreement"], "kappa": ov["kappa"]}
    return per_item, overall


def exact_metrics(rep):
    return _cm_metrics({iid: v["confusion_matrix_reference_x_evaluator"] for iid, v in rep["per_item"].items()})


def headline(rep):
    pe, cis = rep["bootstrap"]["point_estimates"], rep["bootstrap"]["cis"]
    _, ex = exact_metrics(rep)
    for name, key in (("macro_f1_all_labels", "overall.mean_item_macro_f1_all_labels"),
                      ("macro_f1", "overall.mean_item_macro_f1"), ("raw_agreement", "overall.pooled_raw_agreement"),
                      ("kappa", "overall.pooled_cohens_kappa")):
        assert abs(ex[name] - pe[key]) <= 1.01e-4, (rep.get("run"), key, ex[name], pe[key])  # mean of 4-dp values
    pe = {**pe, "overall.mean_item_macro_f1_all_labels": ex["macro_f1_all_labels"],
          "overall.mean_item_macro_f1": ex["macro_f1"], "overall.pooled_raw_agreement": ex["raw_agreement"],
          "overall.pooled_cohens_kappa": ex["kappa"]}
    k = "overall.mean_item_macro_f1_all_labels"
    ov = rep.get("prompt_example_overlap") or {}
    return {
        "macro_f1_all_labels": pe[k], "macro_f1_all_labels_ci": [cis[k]["ci95_low"], cis[k]["ci95_high"]],
        "macro_f1_reference_classes": pe["overall.mean_item_macro_f1"],
        "macro_f1_reference_classes_ci": [cis["overall.mean_item_macro_f1"]["ci95_low"],
                                          cis["overall.mean_item_macro_f1"]["ci95_high"]],
        "raw_agreement": pe["overall.pooled_raw_agreement"],
        "raw_agreement_ci": [cis["overall.pooled_raw_agreement"]["ci95_low"],
                             cis["overall.pooled_raw_agreement"]["ci95_high"]],
        "kappa": pe["overall.pooled_cohens_kappa"],
        "kappa_ci": [cis["overall.pooled_cohens_kappa"]["ci95_low"], cis["overall.pooled_cohens_kappa"]["ci95_high"]],
        "agr_cited": (ov.get("cited_as_example") or {}).get("raw_agreement", {}).get("rate"),
        "n_cited": (ov.get("cited_as_example") or {}).get("n_units"),
        "agr_uncited": (ov.get("not_cited") or {}).get("raw_agreement", {}).get("rate"),
        "agr_uncited_ci": [(ov.get("not_cited") or {}).get("raw_agreement", {}).get("ci95_low"),
                           (ov.get("not_cited") or {}).get("raw_agreement", {}).get("ci95_high")],
        "kappa_uncited": (ov.get("not_cited") or {}).get("cohens_kappa"),
        "n_uncited": (ov.get("not_cited") or {}).get("n_units"),
        "examples_in_prompt": ov.get("examples_in_prompt", bool(ov)),
        "n_units": rep["n_units_compared"], "n_papers": rep["n_papers"],
        "ci_method": rep["bootstrap"].get("method"),
        **{f"{name}_ci_year_stratified": [rep["bootstrap_year_stratified"]["cis"][key]["ci95_low"],
                                          rep["bootstrap_year_stratified"]["cis"][key]["ci95_high"]]
           for name, key in (("macro_f1_all_labels", "overall.mean_item_macro_f1_all_labels"),
                             ("raw_agreement", "overall.pooled_raw_agreement"),
                             ("kappa", "overall.pooled_cohens_kappa"))},
    }


# ------------------------------------------------------------------------------------ data loading
def load_reference():
    sheet = paths.ANNOTATIONS_DIR / "pilot_14" / "annotation_sheet.csv"
    grouped = load_double_annotations(sheet)
    adj = load_adjudicated_labels(paths.ANNOTATIONS_DIR / "pilot_14" / "adjudication.csv")
    gold, pending = reference_labels(grouped, adj)
    meta = {p["anthology_id"]: {"year": int(p["year"]), "track": p["track"]} for p in load_sample("pilot_14")}
    return gold, meta


def paired_difference(gold, meta, recs_a, recs_b, n_boot=2000, seed=42):
    """Paper-level bootstrap of metric(b) - metric(a) on the same units: PRIMARY unstratified (all 14 papers
    resampled together), secondary year x track stratified (2 papers per stratum on pilot_14, too narrow)."""
    pa, pb = _pairs(gold, recs_a, meta), _pairs(gold, recs_b, meta)
    by_a, by_b = defaultdict(list), defaultdict(list)
    for p in pa:
        by_a[p["anthology_id"]].append(p)
    for p in pb:
        by_b[p["anthology_id"]].append(p)
    strata_s = effective_strata({a: meta[a] for a in by_a})
    strata_u = {"all": sorted(by_a)}
    keys = ["overall.mean_item_macro_f1_all_labels", "overall.pooled_raw_agreement", "overall.pooled_cohens_kappa"]

    def stat(drawn):
        ma = _metrics_for([p for a in drawn for p in by_a[a]])
        mb = _metrics_for([p for a in drawn for p in by_b[a]])
        return {k: mb[k] - ma[k] for k in keys}

    point = stat(sorted(by_a))
    cis = bootstrap(strata_u, stat, n_boot=n_boot, seed=seed)
    cis_s = bootstrap(strata_s, stat, n_boot=n_boot, seed=seed)
    ka = {(p["anthology_id"], p["item_id"]): p["evaluator"] == p["reference"] for p in pa}
    kb = {(p["anthology_id"], p["item_id"]): p["evaluator"] == p["reference"] for p in pb}
    return {"point": {k: round(v, 4) for k, v in point.items()},
            "ci95": {k: [cis[k]["ci95_low"], cis[k]["ci95_high"]] for k in keys},
            "ci95_year_stratified": {k: [cis_s[k]["ci95_low"], cis_s[k]["ci95_high"]] for k in keys},
            "discordant_units": {"only_b_correct": sum(kb[u] and not ka[u] for u in ka),
                                 "only_a_correct": sum(ka[u] and not kb[u] for u in ka)},
            "method": "unstratified paper-level bootstrap (2,000 replicates, seed 42) of b - a on identical units "
                      "(ci95, primary); ci95_year_stratified = resampling within year x track strata (sensitivity). "
                      "Descriptive only at n = 14: use the discordant counts / exact McNemar test for inference."}


# ------------------------------------------------------------------------------------------- T1
def t1(gold, meta):
    rows, numbers = [], {}

    def single(key, label, prompt, run, comparable=True):
        h = headline(report(run))
        s = run_stats(run)
        numbers[key] = {"label": label, "prompt": prompt, "run": run, **h, **s}
        rows.append((label, prompt, h, s, None, comparable))

    def triple(key, label, prompt, prefix):
        reps = [f"{prefix}_rep{k}" for k in (1, 2, 3)]
        hs = [headline(report(r)) for r in reps]
        ss = [run_stats(r) for r in reps]
        maj = headline(report(f"stability_{prefix}_majority_vote"))
        numbers[key] = {"label": label, "prompt": prompt, "runs": reps,
                        "per_repeat": [{**h, **s} for h, s in zip(hs, ss)],
                        "mean_sd": {m: [round(statistics.mean(h[m] for h in hs), 4),
                                        round(statistics.stdev(h[m] for h in hs), 4)]
                                    for m in ("macro_f1_all_labels", "macro_f1_reference_classes", "raw_agreement",
                                              "kappa", "agr_cited", "agr_uncited")},
                        "majority_vote": maj}
        rows.append((label + ", mean$\\pm$sd", prompt, hs, ss, "mean", True))
        rows.append((label + ", majority", prompt, maj, ss, "maj", True))

    single("rules_v2", "Rule baseline", "--", RULES_V2)
    triple("muse_fewshot", "muse FS", "few-shot", MUSE_FS)
    triple("muse_noexamples", "muse no-ex.", "no-examples", MUSE_NX)
    single("deepseek_fewshot", "DeepSeek FS", "few-shot", DS_FS)
    single("deepseek_noexamples", "DeepSeek no-ex.", "no-examples", DS_NX)
    single("muse_fewshot_medium_rep1", "muse FS, effort medium (rep1)", "few-shot", MUSE_FS + "_rep1")
    single("muse_fewshot_low_effort", "muse FS, effort low$^a$", "few-shot", MUSE_LOW)
    single("muse_fewshot_raw", "muse FS, not anonymised", "few-shot", MUSE_RAW)
    single("gemini_v1", "Gemini 2.5 Flash, Phase 1$^b$", "rubric v1", GEMINI_V1, comparable=False)
    single("rules_v1", "Rule baseline, Phase 1$^b$", "rubric v1", RULES_V1, comparable=False)

    # paired differences (majority votes; rep1 vs ablation arms)
    def recs(run):
        p = run_dir(run) if (run_dir(run)).exists() else RES / run.removesuffix("_majority_vote") / "majority_vote"
        return read_json(p / "evaluations.json")
    maj_fs = read_json(RES / f"stability_{MUSE_FS}" / "majority_vote" / "evaluations.json")
    maj_nx = read_json(RES / f"stability_{MUSE_NX}" / "majority_vote" / "evaluations.json")
    numbers["paired_differences"] = {
        "muse_noexamples_minus_fewshot_majority": paired_difference(gold, meta, maj_fs, maj_nx),
        "deepseek_noexamples_minus_fewshot": paired_difference(gold, meta, recs(DS_FS), recs(DS_NX)),
        "muse_low_minus_medium_rep1": paired_difference(gold, meta, recs(MUSE_FS + "_rep1"), recs(MUSE_LOW)),
        "muse_raw_minus_anon_rep1": paired_difference(gold, meta, recs(MUSE_FS + "_rep1"), recs(MUSE_RAW)),
        "muse_noexamples_majority_minus_rules": paired_difference(gold, meta, recs(RULES_V2), maj_nx),
    }

    lines = []
    for label, prompt, h, s, kind, comparable in rows:
        if kind == "mean":
            hs, ss = h, s
            cells = [label, msd([x["macro_f1_all_labels"] for x in hs]),
                     msd([x["macro_f1_reference_classes"] for x in hs]), msd([x["raw_agreement"] for x in hs]),
                     msd([x["kappa"] for x in hs]),
                     f"{c2(statistics.mean(x['agr_cited'] for x in hs))} / {c2(statistics.mean(x['agr_uncited'] for x in hs))}",
                     c2(sum(x["quote_verified"] for x in ss) / sum(x["n_quoted"] for x in ss)),
                     f"{sum(x['n_invalid_json'] or 0 for x in ss)}/{sum(x['n_missing_items'] or 0 for x in ss)}/"
                     f"{sum(x['n_quote_failed'] or 0 for x in ss)}",
                     f"{ss[0]['cost_usd']:.3f}$^c$", f"{statistics.mean(x['latency_mean_sec'] for x in ss):.1f}"]
        elif kind == "maj":
            ss = s
            cells = [label, f"{f3(h['macro_f1_all_labels'])} {cic(*h['macro_f1_all_labels_ci'])}",
                     f3(h["macro_f1_reference_classes"]), f3(h["raw_agreement"]), f3(h["kappa"]),
                     f"{c2(h['agr_cited'])} / {c2(h['agr_uncited'])}", "--", "--",
                     f"{sum(x['cost_usd'] for x in ss):.3f}$^d$", "--"]
        else:
            cited = f"{c2(h['agr_cited'])} / {c2(h['agr_uncited'])}" if h["agr_cited"] is not None else "n/a"
            fail = "--" if s.get("n_calls") is None else \
                f"{s['n_invalid_json'] if s['n_invalid_json'] is not None else '?'}/" \
                f"{s['n_missing_items'] if s['n_missing_items'] is not None else '?'}/{s['n_quote_failed']}"
            cells = [label, f"{f3(h['macro_f1_all_labels'])} {cic(*h['macro_f1_all_labels_ci'])}",
                     f3(h["macro_f1_reference_classes"]), f3(h["raw_agreement"]), f3(h["kappa"]), cited,
                     c2(s["quote_rate"]), fail,
                     "0" if s.get("cost_usd") is None else f"{s['cost_usd']:.3f}",
                     "--" if s.get("latency_mean_sec") is None else f"{s['latency_mean_sec']:.1f}"]
        lines.append(" & ".join(cells) + " \\\\")
    mid = {1: "\\midrule", 5: "\\midrule", 7: "\\midrule", 10: "\\midrule"}
    body = []
    for i, ln in enumerate(lines):
        if i in mid:
            body.append(mid[i])
        body.append(ln)
    tex = r"""\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{@{}lccccccccrr@{}}
\toprule
Evaluator (prompt) & MF1 [95\% CI] & MF1$_{\mathrm{ref}}$ & Agr. & $\kappa$ & Agr. cited\,/\,uncited & Quote ver. & Fail & Cost (\$) & Lat. (s) \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\caption{Evaluator comparison on \textbf{pilot\_14} against adjudicated human labels (development set, not
blind: $n=14$ papers, 84 paper$\times$item units). MF1 = mean over the six
items of macro-F1 averaged over all labels in reference or prediction (\textbf{primary}); 95\% CI =
unstratified paper-level (cluster) bootstrap, 2,000 replicates, percentile intervals; at $n=14$ they are
descriptive ranges, not tests (a year-stratified bootstrap, with 2 papers per stratum, gives narrower
intervals that understate the variance; reported as a sensitivity analysis in the text); MF1$_{\mathrm{ref}}$ = secondary variant averaged over
reference classes only. Agr. = pooled raw agreement; $\kappa$ = pooled Cohen's $\kappa$. Agr. cited /
uncited = raw agreement on the 37 units whose paper is cited as a labelled example in rubric v2.0.0 vs the
other 47; in the few-shot prompt these examples are visible (in-sample), in the no-examples (no-ex.) prompt
they are not. Quote ver. = share of non-empty quotes found verbatim in the text the model saw. Fail =
invalid JSON after retries / items missing / quotes failing verification (set to \emph{uncertain}; ? = not recorded). Cost =
USD for the 14 papers; Lat. = mean latency per paper. muse = meta/muse-ember; DeepSeek = DeepSeek-V4.1-Flash;
FS = few-shot rubric v2.0.0 (with pilot-derived examples); no-ex. = derived rubric without any example;
mean$\pm$sd over three repeats (their Quote ver.\ is pooled and Fail summed over the repeats); majority = majority vote of the three repeats. All LLM runs: temperature 0,
seed 42, anonymised input, reasoning effort medium unless stated. $^a$Unplanned smoke-test run. $^b$Phase 1, rubric v1, annotators had seen
its outputs: not comparable. $^c$First (uncached) repeat; repeats 2--3 cost 0.014 each because the provider
served $>$99\% of the prompt from its cache. $^d$Sum of the three repeats.}
\label{tab:evaluators}
\end{table*}
"""
    write_tex("t1_evaluator_comparison.tex", tex)
    return numbers


# ------------------------------------------------------------------------------------------- T2
def t2():
    r_rules = report(RULES_V2)
    r_nx = report(f"stability_{MUSE_NX}_majority_vote")
    r_fs = report(f"stability_{MUSE_FS}_majority_vote")
    r_ds = report(DS_NX)
    ex_rules, ex_nx, ex_fs, ex_ds = (exact_metrics(r)[0] for r in (r_rules, r_nx, r_fs, r_ds))
    out, lines = {}, []
    for iid in ITEMS:
        pi = r_rules["per_item"][iid]
        sup = pi["reference_label_counts"]
        cis = r_nx["bootstrap"]["cis"][f"{iid}.macro_f1_all_labels"]
        row = {
            "support": {s: sup.get(s, 0) for s in STATUSES},
            "human_raw_agreement": pi["human_raw_agreement"], "human_kappa": pi["human_cohens_kappa"],
            "rules_f1": ex_rules[iid]["macro_f1_all_labels"],
            "rules_agr": ex_rules[iid]["raw_agreement"],
            "muse_noex_majority_f1": ex_nx[iid]["macro_f1_all_labels"],
            "muse_noex_majority_f1_ci": [cis["ci95_low"], cis["ci95_high"]],
            "muse_noex_majority_agr": ex_nx[iid]["raw_agreement"],
            "muse_fewshot_majority_f1": ex_fs[iid]["macro_f1_all_labels"],
            "deepseek_noex_f1": ex_ds[iid]["macro_f1_all_labels"],
        }
        out[iid] = row
        s = row["support"]
        lines.append(" & ".join([
            f"{ISHORT[iid]} {INAME[iid]}", *[str(s[k]) for k in STATUSES],
            c2(row["human_raw_agreement"]), c2(row["human_kappa"]),
            c2(row["rules_f1"]), c2(row["muse_fewshot_majority_f1"]),
            f"{c2(row['muse_noex_majority_f1'])} {cic(*row['muse_noex_majority_f1_ci'])}",
            c2(row["deepseek_noex_f1"])]) + " \\\\")
    tex = r"""\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}lccccc cc cccc@{}}
\toprule
& \multicolumn{5}{c}{Reference support ($n=14$ per item)} & \multicolumn{2}{c}{Human--human} & \multicolumn{4}{c}{Macro-F1 (all labels) vs reference} \\
\cmidrule(lr){2-6}\cmidrule(lr){7-8}\cmidrule(l){9-12}
Item & NA & NR & Inad & Adeq & Unc & Agr. & $\kappa$ & Rules & muse FS maj. & muse no-ex. maj. [95\% CI] & DeepSeek no-ex. \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\caption{Per-item results on \textbf{pilot\_14} ($n=14$ papers per item). Support = adjudicated reference
labels (NA not applicable, NR not reported, Inad explicitly reported but inadequate, Adeq adequately
reported, Unc uncertain). Human--human = raw agreement and Cohen's $\kappa$ of the two annotators before
adjudication. Macro-F1 averaged over every label in reference or prediction; FS = few-shot rubric
(in-sample examples), no-ex. = rubric without examples; maj. = majority vote of three repeats;
CI = unstratified paper-level bootstrap (2,000 replicates). With 14 papers per item, one changed label can move an item's F1 by
0.1--0.5 (a wrong label that adds a class scores that class 0, e.g.\ I2 1.00 $\to$ 0.65 in one no-examples
repeat); per-item CIs are wide, skewed and degenerate at [1.00, 1.00] when all 14 labels agree.}
\label{tab:per-item}
\end{table*}
"""
    write_tex("t2_per_item.tex", tex)
    return out


# ------------------------------------------------------------------------------------------- T3
def t3():
    s_fs = read_json(RES / f"stability_{MUSE_FS}.json")
    s_nx = read_json(RES / f"stability_{MUSE_NX}.json")
    lines = []
    for iid in ITEMS + ["overall"]:
        a = s_fs["overall"] if iid == "overall" else s_fs["per_item"][iid]
        b = s_nx["overall"] if iid == "overall" else s_nx["per_item"][iid]
        name = "All items (84 units)" if iid == "overall" else f"{ISHORT[iid]} {INAME[iid]}"
        if iid == "overall":
            lines.append("\\midrule")
        lines.append(" & ".join([name,
                                 f"{a['n_any_disagreement']}/{a['n_units']}", c2(a["flip_rate"]), c2(a["fleiss_kappa"]),
                                 f"{b['n_any_disagreement']}/{b['n_units']}", c2(b["flip_rate"]), c2(b["fleiss_kappa"])])
                     + " \\\\")
    extra = (f"Mean pairwise Cohen's $\\kappa$: few-shot {s_fs['overall']['mean_pairwise_cohens_kappa']:.3f}, "
             f"no-examples {s_nx['overall']['mean_pairwise_cohens_kappa']:.3f}; mean pairwise disagreement "
             f"{s_fs['overall']['mean_pairwise_disagreement']:.3f} vs {s_nx['overall']['mean_pairwise_disagreement']:.3f}; "
             f"majority ties {s_fs['overall']['n_majority_ties']} vs {s_nx['overall']['n_majority_ties']}.")
    tex = r"""\begin{table}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
& \multicolumn{3}{c}{Few-shot rubric} & \multicolumn{3}{c}{No-examples rubric} \\
\cmidrule(lr){2-4}\cmidrule(l){5-7}
Item & flips & rate & Fleiss $\kappa$ & flips & rate & Fleiss $\kappa$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\caption{Label stability of muse-ember over three repeats (temperature 0, seed 42, effort medium,
anonymised) on \textbf{pilot\_14} ($n=14$ papers per item). Flips = units whose three labels are not all
equal; Fleiss $\kappa$ with repeats as raters. """ + extra + r""" Repeats 2--3 were served largely from the
provider's prompt cache, so they are not fully independent draws.}
\label{tab:stability}
\end{table}
"""
    write_tex("t3_stability.tex", tex)
    return {"fewshot": {k: s_fs[k] for k in ("runs", "overall", "per_item", "per_year")},
            "noexamples": {k: s_nx[k] for k in ("runs", "overall", "per_item", "per_year")}}


# ------------------------------------------------------------------------------------------- T4
T4_RUNS = [("Rule baseline", RULES_V2), ("muse FS maj.", f"stability_{MUSE_FS}_majority_vote"),
           ("muse no-ex. maj.", f"stability_{MUSE_NX}_majority_vote"), ("DeepSeek FS", DS_FS),
           ("DeepSeek no-ex.", DS_NX), ("Gemini v1$^b$", GEMINI_V1)]


def t4():
    out, lines = {}, []
    for label, run in T4_RUNS:
        r = report(run)
        per, dirn = r["error_rates"]["by_period"], r["disagreement_direction"]["by_period"]
        a, b = per["2020-2021"]["pooled"], per["2022-2026"]["pooled"]
        da, db = dirn["2020-2021"], dirn["2022-2026"]
        out[run] = {"label": label, "2020-2021": a, "2022-2026": b, "direction": dirn,
                    "by_year": {y: v["pooled"] for y, v in r["error_rates"]["by_year"].items()},
                    "difference_pre_minus_post": round(a["rate"] - b["rate"], 4)}
        lines.append(" & ".join([
            label, f"{a['k']}/{a['n']}", f"{c2(a['rate'])} {cic(a['ci95_low'], a['ci95_high'])}",
            f"{b['k']}/{b['n']}", f"{c2(b['rate'])} {cic(b['ci95_low'], b['ci95_high'])}",
            ("+" if a['rate'] - b['rate'] >= 0 else "") + c2(a['rate'] - b['rate']),
            f"{da['evaluator_higher']}/{da['evaluator_lower']}/{da['other_non_ordinal']}",
            f"{db['evaluator_higher']}/{db['evaluator_lower']}/{db['other_non_ordinal']}"]) + " \\\\")
    tex = r"""\begin{table*}[t]
\centering
\scriptsize
\begin{tabular}{@{}lcccccc cc@{}}
\toprule
& \multicolumn{2}{c}{2020--2021 (4 papers)} & \multicolumn{2}{c}{2022--2026 (10 papers)} & & \multicolumn{2}{c}{Direction higher/lower/other} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){7-8}
Evaluator & errors & rate [95\% CI] & errors & rate [95\% CI] & pre $-$ post & 2020--21 & 2022--26 \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\caption{Evaluator error rate (label $\neq$ adjudicated reference, pooled over the six items) by period on
\textbf{pilot\_14} (24 and 60 paper$\times$item units; Wilson 95\% CIs, which ignore clustering within papers
and are therefore too narrow). Direction on the ordinal scale not reported $<$ inadequate $<$ adequate:
evaluator higher / lower than the reference / other (involves not applicable or uncertain). A pre-mandate error
excess that is mostly ``lower'' would inflate a measured 2022 jump. FS = few-shot, no-ex. = no-examples rubric,
maj. = majority of 3 repeats. $^b$Phase 1, rubric v1, not blind: not comparable.}
\label{tab:error-period}
\end{table*}
"""
    write_tex("t4_error_by_period.tex", tex)
    return out


# ------------------------------------------------------------------------------------------- T5
def _counts_by_item_year(records):
    by = defaultdict(lambda: defaultdict(Counter))
    for e in records:
        by[e["item_id"]][int(e["year"])][e["evidence_status"]] += 1
    return by


def _share(cnt, statuses):
    n = sum(v for k, v in cnt.items() if k != "uncertain")
    return {**proportion(sum(cnt[s] for s in statuses), n), "n_uncertain": cnt["uncertain"]}


LLM_SERIES = {"I1_adequate_llm": ("I1_limitations_section", ["adequately_reported"]),
              "I1_any_llm": ("I1_limitations_section", ["adequately_reported", "explicitly_reported_inadequate"]),
              "I2_adequate_llm": ("I2_specific_limitation", ["adequately_reported"]),
              "I6_disclosed_llm": ("I6_ai_assistance", ["adequately_reported", "explicitly_reported_inadequate"])}
PERIODS_T5 = (("2020-2021", (2020, 2021)), ("2022-2026", (2022, 2023, 2024, 2025, 2026)))


def llm_series(records):
    by = _counts_by_item_year(records)
    years = {y: {k: _share(by[item][y], st) for k, (item, st) in LLM_SERIES.items()} for y in range(2020, 2027)}
    periods = {name: {k: _share(sum((by[item][y] for y in yrs), Counter()), st) for k, (item, st) in LLM_SERIES.items()}
               for name, yrs in PERIODS_T5}
    return years, periods, by


def binary_agreement(a: dict, b: dict) -> dict:
    """Agreement of two binary indicators {paper: bool} on their common papers (raw, Cohen's kappa, both-flag)."""
    common = sorted(set(a) & set(b))
    la, lb = [a[p] for p in common], [b[p] for p in common]
    either = sum(x or y for x, y in zip(la, lb))
    return {"n": len(common), "raw_agreement": raw_agreement(la, lb), "cohens_kappa": cohens_kappa(la, lb),
            "n_flagged_a": sum(la), "n_flagged_b": sum(lb), "n_flagged_either": either,
            "n_flagged_both": sum(x and y for x, y in zip(la, lb))}


def t5():
    eda = read_json(paths.RESULTS_DIR / "eda" / "eda_summary.json")
    heading = eda["eda350_limitations_heading"]
    llm = read_json(run_dir(EDA_LLM) / "evaluations.json")          # PRIMARY: no-examples prompt (frozen)
    llm_fs = read_json(run_dir(EDA_LLM_FS) / "evaluations.json")    # sensitivity: few-shot prompt
    rules = read_json(run_dir(EDA_RULES) / "evaluations.json")
    rby = _counts_by_item_year(rules)
    yrs_nx, per_nx, by = llm_series(llm)
    yrs_fs, per_fs, _ = llm_series(llm_fs)

    years = list(range(2020, 2027))
    out = {"primary_llm_run": EDA_LLM, "sensitivity_llm_run": EDA_LLM_FS, "years": {}, "periods": {},
           "fewshot_sensitivity": {"years": yrs_fs, "periods": per_fs}, "definitions": {
        "heading_rules": heading["definition"] + " (suspect parses excluded)",
        "I1_adequate_llm": "muse-ember (NO-EXAMPLES rubric v2.0.0_noexamples, anonymised, effort medium, 1 run) "
                           "I1 = adequately_reported; denominator excludes `uncertain`",
        "I1_any_llm": "I1 adequately_reported or explicitly_reported_inadequate (any limitations discussion; without a "
                      "dedicated heading the rubric codes I1 as inadequate)",
        "I2_adequate_llm": "I2 = adequately_reported",
        "A1_rules": "rule indicator A1 (source-code repository link) = adequately_reported",
        "I6_disclosed_llm": "I6 adequately_reported or explicitly_reported_inadequate (any in-paper AI-assistance disclosure)",
        "thaepprasit_emnlp": "Thaepprasit et al. 2026 (Findings of EMNLP 2026, Sec. 4.1 and Fig. 2, p. 51265): share of EMNLP "
                             "papers with a Limitations section; 2023-2024 not reported for EMNLP"}}
    lines = []
    for y in years:
        h = heading["by_year"][str(y)]
        row = {"heading_rules": h, **yrs_nx[y],
               "I1_llm_counts": dict(by["I1_limitations_section"][y]),
               "I2_llm_counts": dict(by["I2_specific_limitation"][y]),
               "I6_llm_counts": dict(by["I6_ai_assistance"][y]),
               "A1_rules": _share(rby["A1_code_link"][y], ["adequately_reported"]),
               "thaepprasit_emnlp": THAEPPRASIT_EMNLP.get(y)}
        out["years"][y] = row
        lines.append(" & ".join([str(y), f"{h['k']}/{h['n']}", pct(h), pct(row["I1_adequate_llm"]),
                                 pct(row["I1_any_llm"]), pct(row["I2_adequate_llm"]),
                                 "--" if y not in THAEPPRASIT_EMNLP else f"{100 * THAEPPRASIT_EMNLP[y]:.1f}",
                                 pct(row["A1_rules"]), pct(row["I6_disclosed_llm"])]) + " \\\\")
    for name, yrs in PERIODS_T5:
        out["periods"][name] = {"heading_rules": heading["period_" + name.replace("-", "_")], **per_nx[name],
                                "A1_rules": _share(sum((rby["A1_code_link"][y] for y in yrs), Counter()),
                                                   ["adequately_reported"])}

    # agreement between the rule heading detector and the LLM's I1 (descriptive), primary LLM run
    diag = {r["anthology_id"]: r for r in csv.DictReader(open(paths.RESULTS_DIR / "parse" / "eda_350_parse_diagnostics.csv",
                                                               encoding="utf-8"))}

    def heading_cross(recs):
        i1 = {e["anthology_id"]: e["evidence_status"] for e in recs if e["item_id"] == "I1_limitations_section"}
        pairs = [(diag[a]["has_limitations_heading"] == "True", s) for a, s in i1.items()
                 if diag[a]["parse_suspect"] != "True" and s != "uncertain"]
        return {"n": len(pairs),
                "heading_and_llm_adequate": sum(h and s == "adequately_reported" for h, s in pairs),
                "heading_and_llm_inadequate": sum(h and s == "explicitly_reported_inadequate" for h, s in pairs),
                "heading_and_llm_not_reported": sum(h and s == "not_reported" for h, s in pairs),
                "no_heading_and_llm_adequate": sum((not h) and s == "adequately_reported" for h, s in pairs),
                "no_heading_and_llm_inadequate": sum((not h) and s == "explicitly_reported_inadequate" for h, s in pairs),
                "no_heading_and_llm_not_reported": sum((not h) and s == "not_reported" for h, s in pairs)}
    out["rules_heading_vs_llm_I1"] = heading_cross(llm)
    out["rules_heading_vs_llm_I1_fewshot"] = heading_cross(llm_fs)

    # I6: rule indicator vs LLM disclosure (papers with a definite label in both)
    def i6_flags(recs):
        return {e["anthology_id"]: e["evidence_status"] in ("adequately_reported", "explicitly_reported_inadequate")
                for e in recs if e["item_id"] == "I6_ai_assistance" and e["evidence_status"] != "uncertain"}
    i6 = binary_agreement(i6_flags(rules), i6_flags(llm))
    out["I6_rules_vs_llm"] = i6
    out["I6_rules_vs_llm_fewshot"] = binary_agreement(i6_flags(rules), i6_flags(llm_fs))

    # prompt-variant sensitivity on eda_350: per-item agreement (5-way status) and per-year rate differences
    m_nx = {(e["anthology_id"], e["item_id"]): e["evidence_status"] for e in llm}
    m_fs = {(e["anthology_id"], e["item_id"]): e["evidence_status"] for e in llm_fs}
    agree, sens_lines = {}, []
    for iid in ITEMS:
        keys = sorted(k for k in m_nx if k[1] == iid and k in m_fs)
        a, b = [m_fs[k] for k in keys], [m_nx[k] for k in keys]
        pre = [k for k in keys if int(k[0][:4]) < 2022]
        agree[iid] = {"n": len(keys), "raw_agreement": raw_agreement(a, b), "cohens_kappa": cohens_kappa(a, b),
                      "raw_agreement_2020_2021": raw_agreement([m_fs[k] for k in pre], [m_nx[k] for k in pre]),
                      "raw_agreement_2022_2026": raw_agreement([m_fs[k] for k in keys if k not in set(pre)],
                                                               [m_nx[k] for k in keys if k not in set(pre)]),
                      "fewshot_counts": dict(Counter(a)), "noexamples_counts": dict(Counter(b))}
    diffs = {k: {y: round(yrs_nx[y][k]["rate"] - yrs_fs[y][k]["rate"], 4) for y in years} for k in LLM_SERIES}
    diffs_period = {k: {name: round(per_nx[name][k]["rate"] - per_fs[name][k]["rate"], 4) for name, _ in PERIODS_T5}
                    for k in LLM_SERIES}
    out["prompt_variant_agreement_eda350"] = agree
    out["rate_difference_noexamples_minus_fewshot"] = {"by_year": diffs, "by_period": diffs_period}
    for iid in ITEMS:
        g = agree[iid]
        sens_lines.append(" & ".join([f"{ISHORT[iid]} {INAME[iid]}", f"{c2(g['raw_agreement'])}", c2(g["cohens_kappa"]),
                                      c2(g["raw_agreement_2020_2021"]), c2(g["raw_agreement_2022_2026"])]) + " \\\\")
    lab = {"I1_adequate_llm": "I1 adequate", "I1_any_llm": "I1 adeq.\\,+\\,inad.", "I2_adequate_llm": "I2 adequate",
           "I6_disclosed_llm": "I6 disclosed"}
    def pp(x):
        v = round(100 * x)
        return "0" if v == 0 else f"{v:+d}"
    diff_lines = [" & ".join([lab[k], *[pp(diffs[k][y]) for y in years],
                              pp(diffs_period[k]['2020-2021']), pp(diffs_period[k]['2022-2026'])])
                  + " \\\\" for k in LLM_SERIES]

    tex = r"""\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lcccccccc@{}}
\toprule
& \multicolumn{2}{c}{Limitations heading (rules)} & \multicolumn{3}{c}{muse-ember, no-examples prompt (unvalidated)} & Thaepprasit & A1 code link & I6 AI disclosure \\
\cmidrule(lr){2-3}\cmidrule(lr){4-6}
Year & $k/n$ & rate [95\% CI] & I1 adequate & I1 adeq.\,+\,inad. & I2 adequate & EMNLP & (rules) & (muse-ember) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\caption{Automatic yearly series on \textbf{eda\_350} (separate random sample, seed 45, 50 papers per year,
proportional by track, disjoint from pilot/dev/test; $n$ per year = 50 minus suspect parses for the rule
heading detector, minus \emph{uncertain} labels for the LLM columns). Rates in \% with Wilson 95\% CIs. Limitations
heading = rule detector on the parsed text (line ``Limitation(s)'', optionally numbered, anywhere incl.
appendix). LLM columns: muse-ember with the frozen \textbf{no-examples} rubric, anonymised, effort medium, one run; these labels
are \textbf{not validated} against humans on this sample (few-shot run as sensitivity analysis:
Table~\ref{tab:eda-prompt-sensitivity}). I1 adequate = dedicated Limitations section in
the main body or before the references; I1 adeq.\,+\,inad. also counts limitations discussed without such a
heading (coded inadequate by the rubric), i.e.\ any limitations discussion. A1 = rule indicator for a source-code repository
link; I6 = any in-paper disclosure of AI writing/coding assistance (the rule I6 indicator flags a largely
different set of papers: both flag """ + f"{i6['n_flagged_both']} of the {i6['n_flagged_either']} papers either flags, " \
        f"$\\kappa={i6['cohens_kappa']:.2f}$" + r"""). Thaepprasit = share of EMNLP papers with a
Limitations section reported by \citet{thaepprasit2026limits} (Sec.~4.1, Fig.~2); EMNLP 2023--2024 are not
reported there. The mandate took effect at EMNLP 2022.}
\label{tab:eda-yearly}
\end{table*}
"""
    write_tex("t5_eda_yearly.tex", tex)

    tex = r"""\begin{table}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
& \multicolumn{2}{c}{All years ($n=350$)} & \multicolumn{2}{c}{Raw agreement} \\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
Item & Agr. & $\kappa$ & 2020--21 & 2022--26 \\
\midrule
""" + "\n".join(sens_lines) + r"""
\bottomrule
\end{tabular}

\vspace{4pt}
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{@{}lrrrrrrrrr@{}}
\toprule
Rate (pp) & 20 & 21 & 22 & 23 & 24 & 25 & 26 & pre & post \\
\midrule
""" + "\n".join(diff_lines) + r"""
\bottomrule
\end{tabular}
\caption{Prompt sensitivity of the automatic labels on \textbf{eda\_350} (muse-ember, no-examples vs few-shot
rubric, one run each, same settings). Top: agreement of the five-level status per item (raw agreement and
Cohen's $\kappa$; by period). Bottom: difference in yearly rate, no-examples minus few-shot, in percentage
points (pre = 2020--21, post = 2022--26).}
\label{tab:eda-prompt-sensitivity}
\end{table}
"""
    write_tex("t5b_eda_prompt_sensitivity.tex", tex)
    return out


# ------------------------------------------------------------------------------------------- T6
def t6(t1n):
    rt = read_json(paths.RUNTIME_DIR / "runtime_memory.json")
    hw = rt["hardware"]
    stages = rt["stages"]
    pick = []
    for st, sp in [("download", "eda_350"), ("parse", "eda_350"), ("rules", "eda_350"), ("validation", "pilot_14"),
                   ("stability", "pilot_14"), ("eda", "eda_350")]:
        cands = [s for s in stages if s["stage"] == st and str(s.get("split")) == sp]
        if cands:
            pick.append(max(cands, key=lambda s: s.get("started", "")))
    llm_rows = [s for s in stages if s["stage"] == "llm"]
    eda_llm = [s for s in llm_rows if s.get("split") == "eda_350"]
    # per-paper LLM metrics
    configs = [("muse no-ex., eda\\_350 (350 papers)", EDA_LLM),
               ("muse FS, eda\\_350 (350 papers)", EDA_LLM_FS),
               ("muse FS, pilot\\_14 rep1", MUSE_FS + "_rep1"),
               ("muse FS, pilot\\_14 rep2 (cached)", MUSE_FS + "_rep2"),
               ("muse no-ex., pilot\\_14 rep1", MUSE_NX + "_rep1"),
               ("DeepSeek FS, pilot\\_14", DS_FS), ("DeepSeek no-ex., pilot\\_14", DS_NX)]
    per_paper = {}
    llm_lines = []
    for label, run in configs:
        s = run_stats(run)
        rtj = read_json(run_dir(run) / "runtime.json")
        per_paper[run] = {**s, "cost_per_paper_usd": round(s["cost_usd"] / s["n_calls"], 6),
                          "wall_time_sec": rtj.get("wall_time_sec"), "peak_rss_mb": rtj.get("peak_rss_mb")}
        p = per_paper[run]
        llm_lines.append(" & ".join([label, f"{p['wall_time_sec']:.0f}", f"{p['latency_mean_sec']:.1f}",
                                     f"{p['latency_p95_sec']:.1f}", f"{p['prompt_tokens_mean'] / 1000:.1f}k",
                                     f"{p['completion_tokens_mean']:,}", f"{p['reasoning_tokens_mean']:,}",
                                     (f"{100 * p['cached_tokens_share']:.1f}\\%" if 0.99 < p['cached_tokens_share'] < 1 else f"{100 * p['cached_tokens_share']:.0f}\\%"), f"{1000 * p['cost_per_paper_usd']:.2f}"])
                         + " \\\\")
    # projection to the full corpus from the measured eda_350 cost per paper by year
    counts = read_json(paths.COUNTS_PATH)
    def eda_cost_by_year(run):
        cby = defaultdict(list)
        for u in read_json(run_dir(run) / "usage.json"):
            if not u.get("skipped"):
                cby[str(u["year"])].append(u["cost"])
        return cby
    cost_by_year = eda_cost_by_year(EDA_LLM)
    cost_by_year_fs = eda_cost_by_year(EDA_LLM_FS)
    proj_muse_nx = sum(statistics.mean(cost_by_year[y]) * counts[y]["Total"] for y in counts)
    proj_muse = sum(statistics.mean(cost_by_year_fs[y]) * counts[y]["Total"] for y in counts)
    eda_usage = [u for u in read_json(run_dir(EDA_LLM_FS) / "usage.json") if not u.get("skipped")]
    n_corpus = sum(v["Total"] for v in counts.values())
    pilot_fs, pilot_nx = per_paper[MUSE_FS + "_rep1"]["cost_usd"], per_paper[MUSE_NX + "_rep1"]["cost_usd"]
    ds_fs, ds_nx = per_paper[DS_FS]["cost_usd"], per_paper[DS_NX]["cost_usd"]
    eda_tok = statistics.mean(u["prompt_tokens"] for u in eda_usage)
    pil_tok = per_paper[MUSE_FS + "_rep1"]["prompt_tokens_mean"]
    projection = {
        "basis": "measured eda_350 mean cost per paper per year x corpus papers per year (includes the provider's "
                 "cross-paper prompt-prefix caching as it happened in that run)",
        "corpus_papers": n_corpus,
        "muse_fewshot_one_run_usd": round(proj_muse, 2),
        "muse_noexamples_one_run_usd": round(proj_muse_nx, 2),
        "muse_noexamples_basis": "measured on the eda_350 no-examples run (primary prompt)",
        "muse_noexamples_pilot_scaling_estimate_usd": round(proj_muse * pilot_nx / pilot_fs, 2),
        "muse_noexamples_scaling": f"x {pilot_nx / pilot_fs:.3f} (pilot rep1 cost no-ex. / few-shot, both uncached)",
        "auto_1400_one_run_usd_muse_noexamples": round(sum(statistics.mean(cost_by_year[y]) * 200 for y in counts), 2),
        "auto_1400_additional_1050_usd_muse_noexamples": round(sum(statistics.mean(cost_by_year[y]) * 150 for y in counts), 2),
        "deepseek_fewshot_one_run_usd": round(ds_fs / 14 * n_corpus * eda_tok / pil_tok, 2),
        "deepseek_noexamples_one_run_usd": round(ds_nx / 14 * n_corpus * eda_tok / pil_tok, 2),
        "deepseek_scaling": f"pilot cost/paper x corpus x (eda_350 / pilot mean prompt tokens = {eda_tok / pil_tok:.3f})",
        "muse_noexamples_eda350_mean_cost_per_paper_by_year": {y: round(statistics.mean(v), 5)
                                                               for y, v in sorted(cost_by_year.items())},
        "muse_fewshot_eda350_mean_cost_per_paper_by_year": {y: round(statistics.mean(v), 5)
                                                            for y, v in sorted(cost_by_year_fs.items())},
        "muse_noexamples_eda350_wall_time_sec": per_paper[EDA_LLM]["wall_time_sec"],
        "muse_full_corpus_wall_time_hours_at_concurrency_4":
            round(per_paper[EDA_LLM]["wall_time_sec"] / 350 * n_corpus / 3600, 1),
    }
    N_LABEL = {"download": "350 PDFs", "parse": "350 PDFs", "rules": "350 papers",
               "validation": "84 units", "stability": "84 units $\\times$ 3",
               "eda": "16,618 + 350"}
    st_lines = []
    names = {"download": "Download (1 s pause/request)", "parse": "Parse (PyMuPDF + diagnostics)",
             "rules": "Rule baseline", "validation": "Validation (2,000 bootstrap reps)",
             "stability": "Stability (3 repeats)", "eda": "EDA tables + figures"}
    for s in pick:
        st_lines.append(" & ".join([names[s["stage"]], tex_escape(str(s["split"])), N_LABEL.get(s["stage"], f"{s.get('n_items') or ''}"),
                                    f"{s['wall_time_sec']:.1f}", f"{s['cpu_time_sec']:.1f}",
                                    f"{s['peak_rss_mb']:.0f}"]) + " \\\\")
    tex = r"""\begin{table*}[t]
\centering
\scriptsize
\begin{tabular}{@{}llrrrr@{}}
\toprule
Stage & Split & Input & Wall (s) & CPU (s) & Peak RSS (MiB) \\
\midrule
""" + "\n".join(st_lines) + r"""
\bottomrule
\end{tabular}

\vspace{4pt}
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
& & \multicolumn{2}{c}{Latency (s)} & \multicolumn{3}{c}{Tokens per paper} & & Cost/paper \\
\cmidrule(lr){3-4}\cmidrule(lr){5-7}
LLM run (concurrency 4) & Wall (s) & mean & p95 & prompt & output & reasoning & Cached & (\$$\times10^{-3}$) \\
\midrule
""" + "\n".join(llm_lines) + r"""
\bottomrule
\end{tabular}
\caption{Measured runtime and memory (""" + f"{hw['cpu_model']}, {hw['logical_cores']} cores, {hw['ram_gb']:.0f} GB RAM, " \
        f"macOS, Python {hw['python']}; no GPU, no training stage). Peak RSS = peak resident set size (physical memory of the local process); p95 = 95th " \
        r"percentile of the per-call latency. LLM inference is remote (OpenRouter); local peak RSS " \
        r"of an LLM run is $\approx$70--85 MiB. Output tokens include billed hidden reasoning tokens. Cached = share " \
        r"of prompt tokens the provider served from its prompt cache. Projected cost of one pass over the 16,618-paper " \
        f"corpus: muse-ember no-examples \\${projection['muse_noexamples_one_run_usd']:.0f}, few-shot " \
        f"\\${projection['muse_fewshot_one_run_usd']:.0f} (both measured on eda\\_350); DeepSeek few-shot " \
        f"$\\approx$\\${projection['deepseek_fewshot_one_run_usd']:.0f}, no-examples " \
        f"$\\approx$\\${projection['deepseek_noexamples_one_run_usd']:.0f} (see text for the basis)." + r"""}
\label{tab:runtime}
\end{table*}
"""
    write_tex("t6_runtime.tex", tex)
    return {"hardware": hw, "stages": pick, "llm_per_paper": per_paper, "projection": projection}


# ------------------------------------------------------------------------------------------- T7
def t7():
    eda = read_json(paths.RESULTS_DIR / "eda" / "eda_summary.json")
    pages = {(r["year"], r["track"]): r for r in eda["manifest_page_counts"]["by_year_track"]}
    length = {(r["year"], r["metric"]): r for r in eda["eda350_parsed_length"]["by_year"]}
    pf = eda["parse_flags"]["eda_350"]["by_year"]
    lines = []
    for r in eda["corpus"]["by_year"]:
        y = r["year"]
        w = length[(y, "words")]
        s = pf[str(y)]["suspect"]
        lines.append(" & ".join([str(y), f"{r['Main']:,}", f"{r['Findings']:,}", f"{r['Total']:,}",
                                 f"{pages[(y, 'Main')]['median']:.0f} / {pages[(y, 'Findings')]['median']:.0f}",
                                 f"{w['median']:,.0f} [{w['p25']:,.0f}, {w['p75']:,.0f}]",
                                 f"{s['k']}/{s['n']}"]) + " \\\\")
    tot = eda["corpus"]
    ow = eda["eda350_parsed_length"]["overall"]["words"]
    po = eda["parse_flags"]["eda_350"]["overall"]
    lines.append("\\midrule")
    lines.append(" & ".join(["All", f"{sum(r['Main'] for r in tot['by_year']):,}",
                             f"{sum(r['Findings'] for r in tot['by_year']):,}", f"{tot['total']:,}", "",
                             f"{ow['median']:,.0f} [{ow['p25']:,.0f}, {ow['p75']:,.0f}]",
                             f"{po['suspect']['k']}/{po['suspect']['n']}"]) + " \\\\")
    dl = eda["duplicates_and_leakage"]
    lk = read_json(paths.LEAKAGE_DIR / "overlap_report.json")["split_overlap"]
    n_shared = sum(len(v["shared_anthology_ids"]) + len(v["shared_normalized_titles"]) for v in lk["pairwise"].values())
    names = sorted({x for k in lk["pairwise"] for x in k.split("__")})
    nest = "; ".join(f"{k.split('__contains__')[0]} contains all {v['n_contained']} papers of "
                     f"{k.split('__contains__')[1]} by design" for k, v in lk.get("nested", {}).items())
    leak_text = (f"{n_shared} shared ids or normalised titles between any two of "
                 + ", ".join(n.replace("_", "\\_") for n in names) + (f" ({nest.replace('_', chr(92) + '_')})" if nest else "") + ".")
    tex = r"""\begin{table*}[t]
\centering
\scriptsize
\begin{tabular}{@{}lrrrccc@{}}
\toprule
& \multicolumn{3}{c}{Corpus (EMNLP)} & Pages (median) & Words, eda\_350 & Suspect \\
Year & Main & Findings & Total & Main / Find. & median [IQR] & parses \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\caption{Corpus and sample overview. Corpus = all eligible EMNLP Main and Findings papers in the ACL
Anthology snapshot ($N=16{,}618$); pages = Anthology page range incl.\ appendices. Words and parse flags on
\textbf{eda\_350} (50 papers/year). Suspect parse = failed, low text, garbled, partial or missing
references (propagated as \emph{uncertain}). Duplicates: """ + \
        f"{dl['manifest']['n_duplicate_anthology_ids']} duplicate ids and {dl['manifest']['n_duplicate_title_groups']} " \
        r"duplicate-title group (same year, Main + Findings) in the manifest; " + leak_text + r"}" + r"""
\label{tab:eda-corpus}
\end{table*}
"""
    write_tex("t7a_eda_corpus.tex", tex)

    # label distributions: pilot human reference, eda rules, eda LLM (pooled over years)
    ref = {r["item"]: r for r in eda["pilot14_reference_labels"]["by_item"]}
    llm = read_json(run_dir(EDA_LLM) / "evaluations.json")
    llm_fs = read_json(run_dir(EDA_LLM_FS) / "evaluations.json")
    rules = read_json(run_dir(EDA_RULES) / "evaluations.json")
    cl, cr, cf = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for e in llm:
        cl[e["item_id"]][e["evidence_status"]] += 1
    for e in llm_fs:
        cf[e["item_id"]][e["evidence_status"]] += 1
    for e in rules:
        cr[e["item_id"]][e["evidence_status"]] += 1
    dist = {}
    lines = []
    for iid in ITEMS:
        dist[iid] = {"pilot14_human_reference": {s: ref[iid].get(s, 0) for s in STATUSES},
                     "eda350_rules": {s: cr[iid][s] for s in STATUSES},
                     "eda350_muse_ember_noexamples": {s: cl[iid][s] for s in STATUSES},
                     "eda350_muse_ember_fewshot": {s: cf[iid][s] for s in STATUSES}}
        for src, lab in (("pilot14_human_reference", "pilot, human"),
                         ("eda350_rules", "eda, rules"),
                         ("eda350_muse_ember_noexamples", "eda, muse no-ex."),
                         ("eda350_muse_ember_fewshot", "eda, muse FS")):
            first = f"{ISHORT[iid]} {INAME[iid]}" if src == "pilot14_human_reference" else ""
            lines.append(" & ".join([first, lab, *[str(dist[iid][src][s]) for s in STATUSES]]) + " \\\\")
        if iid != ITEMS[-1]:
            lines.append("\\addlinespace[2pt]")
    tex = r"""\begin{table}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}llrrrrr@{}}
\toprule
Item & Source ($n$) & NA & NR & Inad & Adeq & Unc \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\caption{Label distributions per item: adjudicated human reference on \textbf{pilot\_14} ($n=14$),
and automatic labels on \textbf{eda\_350} ($n=350$, pooled over 2020--2026; rule baseline v1.1, muse-ember with
the no-examples prompt (primary) and with the few-shot prompt (sensitivity), all unvalidated on this sample).
The rule baseline never outputs NA.}
\label{tab:label-dist}
\end{table}
"""
    write_tex("t7b_label_distributions.tex", tex)
    return {"corpus": eda["corpus"], "parse_flags_eda350": eda["parse_flags"]["eda_350"]["overall"],
            "duplicates_and_leakage": {"manifest": dl["manifest"],
                                       "any_leakage": dl["any_leakage_between_or_within_splits"]},
            "label_distributions": dist}


# ------------------------------------------------------------------------------------------ figures
def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    # fixed physical size (no bbox cropping), so every figure is exactly 3.1 in wide
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


def fig1(t5n):
    years = list(range(2020, 2027))
    fig, ax = plt.subplots(layout="constrained", figsize=(3.1, 2.05))
    ax.axvline(2021.5, color=OKABE["grey"], lw=0.8, ls="--", zorder=0)
    ax.text(2021.62, 0.5, "Limitations section\nmandatory from\nEMNLP 2022", fontsize=7, color="#555555",
            va="center", ha="left")

    def series(key, dx, color, marker, label, filled=True):
        r = [t5n["years"][y][key] for y in years]
        x = [y + dx for y in years]
        yv = [p["rate"] for p in r]
        lo = [p["rate"] - p["ci95_low"] for p in r]
        hi = [p["ci95_high"] - p["rate"] for p in r]
        ax.errorbar(x, yv, yerr=[lo, hi], fmt=marker, ms=3.6, color=color, mfc=color if filled else "white",
                    mew=0.9, elinewidth=0.8, capsize=1.6, label=label, lw=0.8, ls="-")
    series("heading_rules", -0.13, OKABE["blue"], "o", "Limitations heading (rules)")
    series("I1_adequate_llm", 0.13, OKABE["orange"], "s", "I1 adequate (LLM, unvalidated)", filled=False)
    series("I2_adequate_llm", 0.0, OKABE["green"], "^", "I2 adequate (LLM, unvalidated)", filled=False)
    tx = sorted(THAEPPRASIT_EMNLP)
    ax.plot(tx, [THAEPPRASIT_EMNLP[y] for y in tx], "D", ms=4.2, color=OKABE["verm"], mfc="none", mew=1.0,
            ls="none", label="Thaepprasit et al. (EMNLP)")
    ax.set_xticks(years)
    ax.set_ylim(-0.03, 1.05)
    ax.set_ylabel("Share of papers (eda_350, 50/year)")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.04), frameon=False, handlelength=1.4, borderaxespad=0.2)
    save(fig, "f1_limitations_by_year")


def fig2():
    rows = list(csv.DictReader(open(paths.RESULTS_DIR / "parse" / "eda_350_parse_diagnostics.csv", encoding="utf-8")))
    years = list(range(2020, 2027))
    data = [[int(r["words"]) / 1000 for r in rows if int(r["year"]) == y and r["parse_suspect"] != "True"]
            for y in years]
    fig, ax = plt.subplots(layout="constrained", figsize=(3.1, 1.9))
    bp = ax.boxplot(data, positions=years, widths=0.55, patch_artist=True, showfliers=True,
                    flierprops={"marker": "o", "ms": 2, "mfc": "none", "mec": OKABE["grey"], "mew": 0.5},
                    medianprops={"color": OKABE["verm"], "lw": 1.1}, whiskerprops={"lw": 0.7},
                    capprops={"lw": 0.7}, boxprops={"lw": 0.7})
    for b in bp["boxes"]:
        b.set_facecolor("#cfe3f2")
    ax.axvline(2021.5, color=OKABE["grey"], lw=0.8, ls="--", zorder=0)
    ax.set_xticks(years)
    ax.set_xticklabels([str(y) for y in years])
    ax.set_ylabel("Words per paper (thousands)")
    ax.set_xlabel("eda_350, 50 papers/year (suspect parses excluded)")
    save(fig, "f2_length_by_year")
    return {str(y): {"n": len(d), "median_k_words": round(statistics.median(d), 2)} for y, d in zip(years, data)}


def fig3(t1n):
    rows = [("Rules", t1n["rules_v2"], None, OKABE["black"], "o"),
            ("muse FS (maj.)", t1n["muse_fewshot"]["majority_vote"], t1n["muse_fewshot"]["per_repeat"],
             OKABE["blue"], "o"),
            ("muse no-ex. (maj.)", t1n["muse_noexamples"]["majority_vote"], t1n["muse_noexamples"]["per_repeat"],
             OKABE["orange"], "s"),
            ("DeepSeek FS", t1n["deepseek_fewshot"], None, OKABE["sky"], "o"),
            ("DeepSeek no-ex.", t1n["deepseek_noexamples"], None, OKABE["verm"], "s"),
            ("muse FS, low effort", t1n["muse_fewshot_low_effort"], None, OKABE["purple"], "^"),
            ("muse FS, raw text", t1n["muse_fewshot_raw"], None, OKABE["green"], "v"),
            ("Gemini v1*", t1n["gemini_v1"], None, OKABE["grey"], "D")]
    fig, ax = plt.subplots(layout="constrained", figsize=(3.1, 2.2))
    for i, (lab, h, reps, col, mk) in enumerate(rows):
        y = len(rows) - 1 - i
        m = h["macro_f1_all_labels"]
        lo, hi = h["macro_f1_all_labels_ci"]
        ax.errorbar([m], [y], xerr=[[m - lo], [hi - m]], fmt=mk, ms=3.8, color=col, mfc=col if mk != "D" else "white",
                    elinewidth=0.9, capsize=1.8)
        if reps:
            ax.plot([r["macro_f1_all_labels"] for r in reps], [y + 0.28] * len(reps), "|", ms=4, color=col, mew=0.9)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlim(0.3, 1.0)
    ax.set_xlabel("Macro-F1, all labels (pilot_14; 95% CI)")
    ax.axhline(0.5, color="#dddddd", lw=0.6)
    ax.grid(axis="x", color="#eeeeee", lw=0.5)
    ax.set_axisbelow(True)
    save(fig, "f3_evaluator_comparison")


def fig4(t4n):
    years = [str(y) for y in range(2020, 2027)]
    sel = [("Rule baseline", RULES_V2, OKABE["black"], "o", -0.2), ("muse FS maj.", f"stability_{MUSE_FS}_majority_vote",
                                                                     OKABE["blue"], "o", -0.07),
           ("muse no-ex. maj.", f"stability_{MUSE_NX}_majority_vote", OKABE["orange"], "s", 0.07),
           ("DeepSeek no-ex.", DS_NX, OKABE["verm"], "^", 0.2)]
    fig, ax = plt.subplots(layout="constrained", figsize=(3.1, 1.95))
    ax.axvline(2021.5, color=OKABE["grey"], lw=0.8, ls="--", zorder=0)
    for lab, run, col, mk, dx in sel:
        by = t4n[run]["by_year"]
        ax.plot([int(y) + dx for y in years], [by[y]["rate"] for y in years], mk + "-", ms=3.2, lw=0.8, color=col,
                mfc=col if mk == "o" else "white", label=lab)  # distinct shapes: orange/vermillion differ little for protans
    ax.set_xticks([int(y) for y in years])
    ax.set_ylim(-0.02, 0.8)
    ax.set_ylabel("Error rate (12 units/year)")
    ax.set_xlabel("pilot_14, 2 papers/year x 6 items")
    ax.legend(frameon=False, ncol=2, loc="upper right", handlelength=1.6, columnspacing=0.8)
    save(fig, "f4_error_by_year")


def main():
    gold, meta = load_reference()
    numbers = {"note": "generated by scripts/13_phase2_results.py; splits and n are stated per block",
               "split_pilot": "pilot_14: 14 papers, 84 paper x item units, adjudicated human reference (non-blind dev set)"}
    numbers["T1_evaluator_comparison"] = t1n = t1(gold, meta)
    numbers["T2_per_item"] = t2()
    numbers["T3_stability"] = t3()
    numbers["T4_error_by_period"] = t4n = t4()
    numbers["T5_eda_yearly"] = t5n = t5()
    numbers["T6_runtime"] = t6(t1n)
    numbers["T7_eda"] = t7()
    fig1(t5n)
    numbers["F2_words_by_year"] = fig2()
    fig3(t1n)
    fig4(t4n)
    write_json(NUM, numbers)
    print(f"Tables -> {TAB}\nFigures -> {FIG}\nNumbers -> {NUM}")


if __name__ == "__main__":
    main()
