"""Select the PoC from the Hugging Face AttackViz test split and export
N questions x (clean + misleading) images.

    pip install datasets pandas numpy
    python hf_select.py --n 100 --out poc_hf            # real HF data
    python hf_select.py --mock --n 100 --out poc_mock   # offline test from the GitHub JSONs

Pool options:
    --pool variant   (default) any misleading version of the question's chart; unlabelled
                     pairs are controls whose image is borrowed from a sibling question's row
    --pool labeled   only the question's own labelled misleading rows (all positives)
    --allow-reduced  also allow variants whose data table differs from the clean one
                     (lossy stacked bars) when the question does not name removed data
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hf_attackviz import applicability, export_subset, from_hf
from selection import balance_report, select, tick_aware_group


def load_real(split):
    from datasets import Image, load_dataset
    ds = load_dataset("INSAIT-Institute/AttackViz", split=split)
    return ds.cast_column("image", Image(decode=False)).to_pandas()   # raw PNG bytes, fast


def load_mock(split="test"):
    """HF-shaped table rebuilt from the GitHub JSONs (no images)."""
    from load_attackviz import DATA, load
    q, c, v, qm = load(split)
    q = q[q.source == "PlotQA"]
    vi = v.set_index(["chart_id", "misleader"])
    rows = []
    for _, r in q.iterrows():
        ca = open(f"{DATA}/correct_annotations/PlotQA/{split}/{r.chart_type}/{r.imgname}.json", encoding="utf-8").read()
        rows.append(dict(image={"bytes": b"", "path": None}, chart_type=r.chart_type, question=r.question,
                         question_class=r.question_class, gold=[r.gold], correct_or_misleading=0,
                         misleader="none", annotations=[ca], misleading_gold=None))
        for m in r.possible_misleading_techniques:
            if (r.chart_id, m) not in vi.index:
                continue
            ma = open(f"{DATA}/misleading_annotations/PlotQA/{split}/{r.chart_type}/{vi.loc[(r.chart_id, m), 'file']}", encoding="utf-8").read()
            rows.append(dict(image={"bytes": b"", "path": None}, chart_type=r.chart_type, question=r.question,
                             question_class=r.question_class, gold=[r.gold], correct_or_misleading=1,
                             misleader=m, annotations=[ma], misleading_gold=[str(r.misleading_answers[m])]))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--pool", choices=["variant", "labeled"], default="variant")
    ap.add_argument("--allow-reduced", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--out", default="poc_hf")
    a = ap.parse_args()

    df = load_mock() if a.mock else load_real(a.split)
    T = from_hf(df)
    q, c, v, qm = T["questions"], T["charts"], T["variants"], T["qm"]
    q["qgroup2"] = tick_aware_group(q)

    # ---- pairing / applicability report --------------------------------------
    app = applicability(q, c, v)
    lab = set(zip(qm.qid, qm.misleader))
    app["labeled"] = [(x, m) in lab for x, m in zip(app.qid, app.misleader)]
    # for labelled pairs use the question's own misleading row
    own = T["rows"][T["rows"].correct_or_misleading == 1].set_index(["qid", "misleader"]).hf_row
    app["hf_row_mis"] = [own.get((x, m), r) for x, m, r in zip(app.qid, app.misleader, app.hf_row)]

    rep = dict(
        rows=len(df), questions=len(q), clean_charts=len(c), variants=len(v), labels=len(qm),
        q_per_chart=q.groupby("chart_id").size().value_counts().sort_index().to_dict(),
        variants_with_inconsistent_specs=int((v.n_distinct_specs > 1).sum()),
        labels_per_misleader=qm.misleader.value_counts().to_dict(),
        labeled_applies=app[app.labeled].applies.value_counts().to_dict(),
        all_pairs_applies=app.applies.value_counts().to_dict(),
        labeled_not_applicable_by_misleader=app[app.labeled & app.applies.str.startswith("no")]
            .groupby(["misleader", "applies"]).size().reset_index(name="n").to_dict("records"),
    )

    # ---- candidate pool + balanced selection ---------------------------------
    ok = app.applies.eq("yes") | (a.allow_reduced & app.applies.eq("data reduced"))
    cand = app[ok].merge(q[["qid", "chart_type"]], on="qid")
    if a.pool == "labeled":
        cand = cand[cand.labeled]
    # same data table under two chart types -> keep one chart
    twins = c.groupby("values_fp").chart_id.apply(lambda s: sorted(s)[1:])
    cand = cand[~cand.chart_id.isin({x for l in twins for x in l})]
    rep["max_charts_k1"] = int(cand.chart_id.nunique())
    rep["max_charts_k2"] = int((cand.groupby(["chart_id", "qid"]).size() >= 2).groupby(level=0).any().sum())

    sel = select(cand, k=a.k, n=a.n, seed=a.seed)
    M = sorted(cand.misleader.unique()); G = sorted(cand.qgroup2.unique())
    rep["selection"] = balance_report(sel, M, G)
    rep["selection_by_misleader"] = sel.misleader.value_counts().to_dict()
    rep["selection_by_group"] = sel.qgroup2.value_counts().to_dict()

    qi = q.set_index("qid")
    ci = cand.set_index(["qid", "misleader"])
    qmi = qm.set_index(["qid", "misleader"]).misleading_answer
    sel["question"] = sel.qid.map(qi.question)
    sel["gold"] = sel.qid.map(qi.gold)
    sel["question_class"] = sel.qid.map(qi.question_class)
    sel["hf_row_clean"] = sel.qid.map(qi.hf_row_clean)
    sel["hf_row_mis"] = [ci.loc[(x, m), "hf_row_mis"] for x, m in zip(sel.qid, sel.misleader)]
    sel["applies"] = [ci.loc[(x, m), "applies"] for x, m in zip(sel.qid, sel.misleader)]
    sel["misleading_answer_ref"] = [qmi.get((x, m)) for x, m in zip(sel.qid, sel.misleader)]

    os.makedirs(a.out, exist_ok=True)
    app.to_csv(f"{a.out}/applicability_all_pairs.csv", index=False)
    sel.to_csv(f"{a.out}/selection.csv", index=False)
    man = export_subset(df, T["rows"], sel, a.out)
    rep["manifest_rows"] = len(man)
    json.dump(rep, open(f"{a.out}/report.json", "w", encoding="utf-8"), indent=1, default=str)
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
