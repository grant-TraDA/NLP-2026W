"""Label stability across repeated runs of the same model/prompt/settings (temperature 0).

Per (paper, item) unit, the labels of R repeats are compared:
- `any_disagreement`: not all R labels equal (a "flip");
- per-item flip rate = share of papers with any disagreement for that item;
- mean pairwise disagreement = average over repeat pairs of the share of units that differ;
- Fleiss' kappa with repeats as raters, and mean pairwise Cohen's kappa;
- majority-vote label: the strict plurality label; a tie -> `uncertain` (recorded as tie).
"""

import itertools
from collections import Counter, defaultdict

from emnlp_audit.analysis.iaa import cohens_kappa
from emnlp_audit.evaluators.compliance import derive_compliance


def fleiss_kappa(units: list[list[str]]) -> float | None:
    """Fleiss' kappa for units rated by the same number of raters (>= 2)."""
    units = [u for u in units if len(u) >= 2]
    if not units:
        return None
    n = len(units[0])
    if any(len(u) != n for u in units):
        raise ValueError("every unit needs the same number of ratings")
    cats = sorted({c for u in units for c in u})
    n_units = len(units)
    p_i = []
    totals = Counter()
    for u in units:
        cnt = Counter(u)
        totals.update(cnt)
        p_i.append((sum(v * v for v in cnt.values()) - n) / (n * (n - 1)))
    p_bar = sum(p_i) / n_units
    p_e = sum((totals[c] / (n_units * n)) ** 2 for c in cats)
    if abs(1 - p_e) < 1e-12:
        return 1.0
    return round((p_bar - p_e) / (1 - p_e), 4)


def majority(labels: list[str]) -> tuple[str, bool]:
    cnt = Counter(labels).most_common()
    if len(cnt) > 1 and cnt[0][1] == cnt[1][1]:
        return "uncertain", True
    return cnt[0][0], False


def stability_report(runs: dict[str, list[dict]], field: str = "evidence_status") -> dict:
    """`runs`: {run_id: evaluation records}. Only units present in every run are compared."""
    run_ids = sorted(runs)
    maps = {r: {(e["anthology_id"], e["item_id"]): e for e in runs[r]} for r in run_ids}
    common = sorted(set.intersection(*(set(m) for m in maps.values()))) if maps else []
    by_item = defaultdict(list)
    units = []
    for key in common:
        labels = [str(maps[r][key][field]) for r in run_ids]
        maj, tie = majority(labels)
        base = maps[run_ids[0]][key]
        unit = {"anthology_id": key[0], "item_id": key[1], "year": base.get("year"), "track": base.get("track"),
                "labels": labels, "any_disagreement": len(set(labels)) > 1, "majority": maj, "tie": tie,
                "n_distinct": len(set(labels))}
        units.append(unit)
        by_item[key[1]].append(unit)

    def summarise(us):
        lab = [u["labels"] for u in us]
        pair_dis, pair_kappa = [], []
        for a, b in itertools.combinations(range(len(run_ids)), 2):
            la, lb = [x[a] for x in lab], [x[b] for x in lab]
            pair_dis.append(sum(x != y for x, y in zip(la, lb)) / len(la))
            pair_kappa.append(cohens_kappa(la, lb))
        return {
            "n_units": len(us),
            "n_any_disagreement": sum(u["any_disagreement"] for u in us),
            "flip_rate": round(sum(u["any_disagreement"] for u in us) / len(us), 4) if us else None,
            "mean_pairwise_disagreement": round(sum(pair_dis) / len(pair_dis), 4) if pair_dis else None,
            "fleiss_kappa": fleiss_kappa(lab),
            "mean_pairwise_cohens_kappa": round(sum(pair_kappa) / len(pair_kappa), 4) if pair_kappa else None,
            "n_majority_ties": sum(u["tie"] for u in us),
        }

    by_year = defaultdict(list)
    for u in units:
        by_year[str(u["year"])].append(u)
    return {
        "runs": run_ids,
        "n_repeats": len(run_ids),
        "field": field,
        "overall": summarise(units) if units else {},
        "per_item": {iid: summarise(us) for iid, us in sorted(by_item.items())},
        "per_year": {y: summarise(us) for y, us in sorted(by_year.items())},
        "units": units,
    }


def majority_records(report: dict, runs: dict[str, list[dict]]) -> list[dict]:
    """Evaluation records whose evidence_status is the majority vote (other fields from repeat 1)."""
    first = {(e["anthology_id"], e["item_id"]): e for e in runs[report["runs"][0]]}
    out = []
    for u in report["units"]:
        rec = dict(first[(u["anthology_id"], u["item_id"])])
        rec["evidence_status"] = u["majority"]
        rec["derived_compliance"] = derive_compliance(rec.get("policy_applies"), rec.get("practice_applies"),
                                                      u["majority"])
        rec["evaluator"] = f"majority_vote({len(report['runs'])} repeats)"
        rec["repeat_labels"] = "|".join(u["labels"])
        out.append(rec)
    return out
