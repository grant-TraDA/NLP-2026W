"""Validation of an automatic evaluator (rules or LLM) against the human reference labels.

Reference label per (paper, item): the common label when the two annotators agree, otherwise the
`adjudicated_status` from data/annotations/<split>/adjudication.csv (unresolved disagreements are
excluded and counted). Metric names are evaluator-neutral (`evaluator_vs_reference_*`).

Reported:
- per item: human-human raw agreement and Cohen's kappa (pre-adjudication), evaluator raw agreement,
  Cohen's kappa, macro-F1 and per-class P/R/F1, 5x5 confusion matrix, paper-level bootstrap 95% CIs
  (analysis/bootstrap.py): PRIMARY `bootstrap` = unstratified cluster bootstrap over papers;
  secondary `bootstrap_year_stratified` = resampling within year x track strata (sensitivity; too
  narrow when strata hold 2 papers, as on pilot_14). Two macro-F1 variants are reported:
  `macro_f1_all_labels` (PRIMARY from 2026-11-29) averages over every class in reference or
  prediction (scikit-learn's default), so a class the evaluator predicts but the reference never uses
  (e.g. `not_reported` or `uncertain` on an item where every paper reports) counts with F1 = 0;
  `macro_f1` (secondary, the Phase 1 headline) averages over the classes that occur in the
  *reference* only and can therefore exceed raw agreement;
- overall: pooled raw agreement and Cohen's kappa over all (paper, item) units, mean of the per-item
  macro-F1s, with bootstrap CIs;
- error rate (evaluator != reference) per year and per period (2020-21 vs 2022-26), per item and
  pooled, with support and Wilson CIs;
- direction of disagreement on the ordinal scale not_reported < explicitly_reported_inadequate <
  adequately_reported (evaluator higher / lower than reference; other = involves not_applicable or
  uncertain), per year and item;
- quote-evidence check: does the evaluator's quote overlap a human evidence span (shared 5-word
  sequence or containment) or point to the same page / section?
- prompt-example overlap (when the rubric is given): (paper, item) units whose paper is cited in that
  rubric item's text (positive/negative/boundary examples, which the LLM prompt contains verbatim)
  are in-sample for a prompted evaluator; agreement is reported separately for those units and for
  the remaining ones.
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from emnlp_audit.analysis.bootstrap import bootstrap, effective_strata
from emnlp_audit.analysis.iaa import cohens_kappa, raw_agreement
from emnlp_audit.analysis.stats import proportion
from emnlp_audit.evaluators.compliance import EVIDENCE_STATUSES
from emnlp_audit.files import read_csv, write_csv

ORDINAL = {"not_reported": 0, "explicitly_reported_inadequate": 1, "adequately_reported": 2}
PERIODS = {"2020-2021": range(2020, 2022), "2022-2026": range(2022, 2027)}


def macro_f1(y_true: list[str], y_pred: list[str]) -> dict:
    classes = sorted(set(y_true) | set(y_pred))
    per_class = {}
    f1s, all_f1s = [], []
    for c in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        support = sum(1 for t in y_true if t == c)
        per_class[c] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        all_f1s.append(f1)
        if support > 0:
            f1s.append(f1)
    return {
        "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
        "macro_f1_all_labels": round(sum(all_f1s) / len(all_f1s), 4) if all_f1s else 0.0,
        "per_class": per_class,
    }


def load_adjudicated_labels(adjudication_path: Path | None) -> dict[tuple[str, str], str]:
    """Load resolved reference labels {(anthology_id, item_id): adjudicated_status}."""
    if not adjudication_path or not Path(adjudication_path).exists():
        return {}
    out = {}
    for r in read_csv(adjudication_path):
        val = (r.get("adjudicated_status") or "").strip()
        if val:
            out[(r["anthology_id"], r["item_id"])] = val
    return out


def sync_adjudication_sheet(grouped_human: dict, adjudication_path: Path) -> int:
    """Create or update `adjudication.csv` with any disagreements between annotators A and B."""
    existing = {}
    if Path(adjudication_path).exists():
        for r in read_csv(adjudication_path):
            existing[(r["anthology_id"], r["item_id"])] = r

    rows = []
    unresolved = 0
    for (aid, iid), ann_list in sorted(grouped_human.items()):
        if len(ann_list) >= 2:
            (ann_a, a_val), (ann_b, b_val) = ann_list[0], ann_list[1]
            if a_val != b_val:
                prev = existing.get((aid, iid), {})
                adj_val = (prev.get("adjudicated_status") or "").strip()
                if not adj_val:
                    unresolved += 1
                rows.append({
                    "anthology_id": aid,
                    "item_id": iid,
                    "annotator_a": ann_a,
                    "status_a": a_val,
                    "annotator_b": ann_b,
                    "status_b": b_val,
                    "adjudicated_status": adj_val,
                    "adjudicated_by": prev.get("adjudicated_by", ""),
                    "notes": prev.get("notes", ""),
                })
    unchanged = rows and len(rows) == len(existing) and all(
        {k: str(existing.get((r["anthology_id"], r["item_id"]), {}).get(k, "")) for k in r}
        == {k: str(v) for k, v in r.items()} for r in rows)
    if rows and not unchanged:  # do not rewrite (and re-line-end) a file whose content is unchanged
        write_csv(
            adjudication_path,
            rows,
            [
                "anthology_id",
                "item_id",
                "annotator_a",
                "status_a",
                "annotator_b",
                "status_b",
                "adjudicated_status",
                "adjudicated_by",
                "notes",
            ],
        )
    return unresolved


def reference_labels(grouped_human: dict, adjudicated: dict | None = None) -> tuple[dict, dict]:
    """Return ({(aid, iid): reference_status}, {iid: n_unresolved_disagreements})."""
    adjudicated = adjudicated or {}
    gold, pending = {}, defaultdict(int)
    for (aid, iid), ann_list in grouped_human.items():
        if len(ann_list) < 2:
            continue
        a_val, b_val = ann_list[0][1], ann_list[1][1]
        if a_val == b_val:
            gold[(aid, iid)] = a_val
        elif (aid, iid) in adjudicated:
            gold[(aid, iid)] = adjudicated[(aid, iid)]
        else:
            pending[iid] += 1
    return gold, pending


def confusion_matrix(y_true: list[str], y_pred: list[str], labels=EVIDENCE_STATUSES) -> dict:
    """{reference_label: {predicted_label: count}} over the fixed 5-status label set."""
    cm = {t: {p: 0 for p in labels} for t in labels}
    for t, p in zip(y_true, y_pred):
        cm.setdefault(t, {q: 0 for q in labels}).setdefault(p, 0)
        cm[t][p] += 1
    return cm


def iaa_and_validation_report(
    grouped_human: dict,
    evaluator_records: list[dict],
    adjudicated_labels: dict[tuple[str, str], str] | None = None,
) -> dict:
    """
    Per item: pre-adjudication human-human raw agreement and Cohen's kappa, plus
    evaluator-vs-reference macro-F1, raw agreement, kappa and confusion matrix against reference labels
    (consensus when A == B, or adjudicated_status when A != B).
    """
    gold, pending = reference_labels(grouped_human, adjudicated_labels)
    eval_map = {(e["anthology_id"], e["item_id"]): e["evidence_status"] for e in evaluator_records}

    by_item_a, by_item_b = defaultdict(list), defaultdict(list)
    by_item_gold, by_item_pred = defaultdict(list), defaultdict(list)
    for (aid, iid), ann_list in grouped_human.items():
        if len(ann_list) >= 2:
            by_item_a[iid].append(ann_list[0][1])
            by_item_b[iid].append(ann_list[1][1])
            if (aid, iid) in gold and (aid, iid) in eval_map:
                by_item_gold[iid].append(gold[(aid, iid)])
                by_item_pred[iid].append(eval_map[(aid, iid)])

    report = {}
    for iid in sorted(by_item_a.keys()):
        a_list, b_list = by_item_a[iid], by_item_b[iid]
        g, p = by_item_gold[iid], by_item_pred[iid]
        f1_stats = macro_f1(g, p)
        report[iid] = {
            "n_double_annotated": len(a_list),
            "n_reference_resolved": len(g),
            "n_disagreements_pending_adjudication": pending[iid],
            "human_raw_agreement": raw_agreement(a_list, b_list),
            "human_cohens_kappa": cohens_kappa(a_list, b_list),
            "evaluator_vs_reference_macro_f1": f1_stats["macro_f1"],
            "evaluator_vs_reference_macro_f1_all_labels": f1_stats["macro_f1_all_labels"],
            "evaluator_vs_reference_raw_agreement": raw_agreement(g, p) if g else None,
            "evaluator_vs_reference_cohens_kappa": cohens_kappa(g, p) if g else None,
            "evaluator_per_class": f1_stats["per_class"],
            "confusion_matrix_reference_x_evaluator": confusion_matrix(g, p),
            "reference_label_counts": dict(Counter(g)),
            "evaluator_label_counts": dict(Counter(p)),
        }
    return report


def _pairs(gold: dict, evaluator_records: list[dict], paper_meta: dict) -> list[dict]:
    out = []
    for e in evaluator_records:
        key = (e["anthology_id"], e["item_id"])
        if key in gold:
            meta = paper_meta.get(e["anthology_id"], {})
            out.append({"anthology_id": key[0], "item_id": key[1], "year": int(meta.get("year", e.get("year"))),
                        "track": meta.get("track", e.get("track")), "reference": gold[key],
                        "evaluator": e["evidence_status"], "quote": e.get("evidence_quote", ""),
                        "location": e.get("location", "")})
    return out


def _metrics_for(pairs: list[dict]) -> dict:
    by_item = defaultdict(lambda: ([], []))
    for p in pairs:
        by_item[p["item_id"]][0].append(p["reference"])
        by_item[p["item_id"]][1].append(p["evaluator"])
    out = {}
    f1s, f1s_all = [], []
    for iid, (g, pr) in sorted(by_item.items()):
        m = macro_f1(g, pr)
        f1s.append(m["macro_f1"])
        f1s_all.append(m["macro_f1_all_labels"])
        out[f"{iid}.macro_f1"] = m["macro_f1"]
        out[f"{iid}.macro_f1_all_labels"] = m["macro_f1_all_labels"]
        out[f"{iid}.raw_agreement"] = raw_agreement(g, pr)
    if pairs:
        g_all = [p["reference"] for p in pairs]
        p_all = [p["evaluator"] for p in pairs]
        out["overall.mean_item_macro_f1"] = round(sum(f1s) / len(f1s), 4)
        out["overall.mean_item_macro_f1_all_labels"] = round(sum(f1s_all) / len(f1s_all), 4)
        out["overall.pooled_raw_agreement"] = raw_agreement(g_all, p_all)
        out["overall.pooled_cohens_kappa"] = cohens_kappa(g_all, p_all)
    return out


def paper_strata(paper_ids, paper_meta: dict, stratified: bool = False) -> dict[str, list[str]]:
    """Resampling strata: one stratum of all papers (unstratified cluster bootstrap, the PRIMARY
    definition since 2026-11-29) or the year x track strata of `effective_strata` (secondary)."""
    ids = sorted(a for a in paper_ids if a in paper_meta)
    return effective_strata({a: paper_meta[a] for a in ids}) if stratified else {"all": ids}


def bootstrap_cis(pairs: list[dict], paper_meta: dict, n_boot: int = 2000, seed: int = 42,
                  stratified: bool = False) -> dict:
    """Paper-level (cluster) bootstrap, percentile 95% CIs. Default: unstratified (all papers resampled
    together). With `stratified=True`, papers are resampled within year x track strata; on pilot_14 that
    leaves 2 papers per stratum, which understates the variance (bias factor (n_h - 1)/n_h = 1/2), so the
    stratified intervals are a sensitivity analysis only."""
    by_paper = defaultdict(list)
    for p in pairs:
        by_paper[p["anthology_id"]].append(p)
    strata = paper_strata(by_paper, paper_meta, stratified)

    def stat(drawn):
        return _metrics_for([p for aid in drawn for p in by_paper[aid]])

    cis = bootstrap(strata, stat, n_boot=n_boot, seed=seed)
    method = ("year x track stratified paper-level bootstrap, percentile 95% CI (secondary / sensitivity)"
              if stratified else "unstratified paper-level (cluster) bootstrap, percentile 95% CI (primary)")
    return {"method": method, "stratified": stratified, "n_boot": n_boot, "seed": seed,
            "strata": {k: len(v) for k, v in strata.items()}, "point_estimates": _metrics_for(pairs), "cis": cis}


def error_rates(pairs: list[dict]) -> dict:
    """Error (evaluator != reference) per year and per period, per item and pooled, with Wilson CIs."""
    def block(ps):
        items = defaultdict(list)
        for p in ps:
            items[p["item_id"]].append(p)
        res = {"pooled": {**proportion(sum(p["evaluator"] != p["reference"] for p in ps), len(ps)),
                          "n_papers": len({p["anthology_id"] for p in ps}),
                          "evaluator_uncertain": sum(p["evaluator"] == "uncertain" for p in ps)}}
        for iid, ip in sorted(items.items()):
            res[iid] = proportion(sum(p["evaluator"] != p["reference"] for p in ip), len(ip))
        return res

    by_year = defaultdict(list)
    for p in pairs:
        by_year[str(p["year"])].append(p)
    by_period = {name: [p for p in pairs if p["year"] in yrs] for name, yrs in PERIODS.items()}
    return {"by_year": {y: block(ps) for y, ps in sorted(by_year.items())},
            "by_period": {k: block(v) for k, v in by_period.items() if v},
            "overall": block(pairs)}


def disagreement_direction(pairs: list[dict]) -> dict:
    """Counts of evaluator higher / lower than reference on the ordinal scale, per year and item."""
    def direction(p):
        if p["evaluator"] == p["reference"]:
            return "agree"
        a, b = ORDINAL.get(p["evaluator"]), ORDINAL.get(p["reference"])
        if a is None or b is None:
            return "other_non_ordinal"
        return "evaluator_higher" if a > b else "evaluator_lower"

    by_year, by_item, by_period = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for p in pairs:
        d = direction(p)
        by_year[str(p["year"])][d] += 1
        by_item[p["item_id"]][d] += 1
        for name, yrs in PERIODS.items():
            if p["year"] in yrs:
                by_period[name][d] += 1
    keys = ["agree", "evaluator_higher", "evaluator_lower", "other_non_ordinal"]
    fmt = lambda c: {k: c.get(k, 0) for k in keys}  # noqa: E731
    return {"scale": "not_reported < explicitly_reported_inadequate < adequately_reported",
            "by_year": {k: fmt(v) for k, v in sorted(by_year.items())},
            "by_period": {k: fmt(v) for k, v in by_period.items()},
            "by_item": {k: fmt(v) for k, v in sorted(by_item.items())}}


_PAGE_RE = re.compile(r"(?:page|p\.)\s*(\d+)", re.I)


def _words(text: str) -> list[str]:
    from emnlp_audit.evaluators.llm import _normalize_text
    return re.findall(r"[a-z0-9]+", _normalize_text(text or ""))


def quotes_overlap(q1: str, q2: str, n: int = 5) -> bool:
    """True if the quotes share an n-word sequence (or the shorter one is contained in the longer)."""
    w1, w2 = _words(q1), _words(q2)
    if not w1 or not w2:
        return False
    short, long_ = (w1, w2) if len(w1) <= len(w2) else (w2, w1)
    if len(short) < n:
        return " ".join(short) in " ".join(long_)
    grams = {tuple(long_[i:i + n]) for i in range(len(long_) - n + 1)}
    return any(tuple(short[i:i + n]) in grams for i in range(len(short) - n + 1))


def _pages(loc: str) -> set[str]:
    return set(_PAGE_RE.findall(loc or ""))


def _section_tokens(loc: str) -> set[str]:
    rest = _PAGE_RE.sub(" ", loc or "")
    return {w for w in re.findall(r"[a-z]{3,}", rest.lower()) if w not in {"and", "the", "section", "appendix"}}


def quote_evidence_check(pairs: list[dict], human_rows: dict[tuple[str, str], list[dict]]) -> dict:
    """Proxy for 'does the quote support the label': overlap with human evidence span / same page or section."""
    rows = []
    for p in pairs:
        if not (p["quote"] or "").strip():
            continue
        humans = [h for h in human_rows.get((p["anthology_id"], p["item_id"]), [])
                  if (h.get("quote") or "").strip() or (h.get("location") or "").strip()]
        if not humans:
            continue
        overlap = any(quotes_overlap(p["quote"], h.get("quote", "")) for h in humans)
        same_page = any(_pages(p["location"]) & _pages(h.get("location", "")) for h in humans)
        same_section = any(_section_tokens(p["location"]) & _section_tokens(h.get("location", "")) for h in humans)
        rows.append({"item_id": p["item_id"], "label_agrees": p["evaluator"] == p["reference"],
                     "overlap": overlap, "same_page": same_page, "same_section": same_section,
                     "any_support": overlap or same_page or same_section})

    def summ(rs):
        n = len(rs)
        return {"n": n,
                "span_overlap": proportion(sum(r["overlap"] for r in rs), n),
                "same_page": proportion(sum(r["same_page"] for r in rs), n),
                "same_section": proportion(sum(r["same_section"] for r in rs), n),
                "overlap_or_same_page_or_section": proportion(sum(r["any_support"] for r in rs), n),
                "supported_and_label_agrees": proportion(sum(r["any_support"] and r["label_agrees"] for r in rs), n)}

    by_item = defaultdict(list)
    for r in rows:
        by_item[r["item_id"]].append(r)
    return {"definition": "evaluator quote vs the two human evidence spans: shared 5-word sequence (or "
                          "containment), same page number, or shared section-name word in the location",
            "n_evaluator_quotes_with_human_evidence": len(rows),
            "overall": summ(rows),
            "label_agrees": summ([r for r in rows if r["label_agrees"]]),
            "label_disagrees": summ([r for r in rows if not r["label_agrees"]]),
            "by_item": {k: summ(v) for k, v in sorted(by_item.items())}}


_ID_RE = re.compile(r"20\d\d\.(?:emnlp-main|findings-emnlp)\.\d+")


def prompt_example_units(rubric: dict) -> set[tuple[str, str]]:
    """(anthology_id, item_id) pairs whose paper is cited in that rubric item's text (sent to the LLM)."""
    out = set()
    for item in rubric.get("items", []):
        text = json.dumps(item, ensure_ascii=False)
        out.update((aid, item["item_id"]) for aid in _ID_RE.findall(text))
    return out


def prompt_example_overlap(pairs: list[dict], rubric: dict) -> dict:
    """Agreement on units cited as rubric examples (in-sample for a prompted evaluator) vs the rest."""
    cited = prompt_example_units(rubric)

    def block(ps):
        if not ps:
            return {"n_units": 0}
        g, e = [p["reference"] for p in ps], [p["evaluator"] for p in ps]
        return {"n_units": len(ps), "n_papers": len({p["anthology_id"] for p in ps}),
                "raw_agreement": proportion(sum(a == b for a, b in zip(g, e)), len(ps)),
                "cohens_kappa": cohens_kappa(g, e)}

    inside = [p for p in pairs if (p["anthology_id"], p["item_id"]) in cited]
    outside = [p for p in pairs if (p["anthology_id"], p["item_id"]) not in cited]
    return {"definition": "units whose anthology_id appears in the text of the same rubric item (examples the "
                          "LLM prompt contains with their labels and quotes) vs all other units",
            "rubric_version": rubric.get("rubric_version"),
            "cited_as_example": block(inside), "not_cited": block(outside)}


def full_validation(grouped_human: dict, evaluator_records: list[dict], adjudicated: dict, paper_meta: dict,
                    human_rows: dict | None = None, n_boot: int = 2000, seed: int = 42,
                    rubric: dict | None = None) -> dict:
    gold, pending = reference_labels(grouped_human, adjudicated)
    pairs = _pairs(gold, evaluator_records, paper_meta)
    report = {
        "reference": "consensus of the two annotators, else adjudicated_status",
        "n_units_compared": len(pairs),
        "n_papers": len({p["anthology_id"] for p in pairs}),
        "n_unresolved_disagreements": dict(pending),
        "per_item": iaa_and_validation_report(grouped_human, evaluator_records, adjudicated),
        "bootstrap": bootstrap_cis(pairs, paper_meta, n_boot=n_boot, seed=seed),
        "bootstrap_year_stratified": bootstrap_cis(pairs, paper_meta, n_boot=n_boot, seed=seed, stratified=True),
        "error_rates": error_rates(pairs),
        "disagreement_direction": disagreement_direction(pairs),
    }
    if human_rows is not None:
        report["quote_evidence_check"] = quote_evidence_check(pairs, human_rows)
    if rubric is not None:
        report["prompt_example_overlap"] = prompt_example_overlap(pairs, rubric)
    return report
