"""AttackViz from Hugging Face (INSAIT-Institute/AttackViz) -> the same tables as
load_attackviz.load(), plus clean<->misleading pairing and applicability flags.

HF layout (one row per representation, no id column):
    image, chart_type, question, question_class, gold (list[str]),
    correct_or_misleading (0 clean / 1 misleading), misleader ("none" for clean),
    annotations (list with ONE JSON string = that row's own chart spec),
    misleading_gold (list[str] | None)
Rows come in blocks: one clean row, then one row per effective misleader of the
same question. Block = question instance (qid). Questions whose clean charts have
the same data table belong to one clean chart (chart_id).

Usage:
    from datasets import load_dataset
    ds = load_dataset("INSAIT-Institute/AttackViz", split="test")
    tabs = from_hf(ds)              # or from_hf(pandas_df)
"""
import hashlib
import json

import numpy as np
import pandas as pd

from load_attackviz import QCLASS_GROUP, normalise, _data_fingerprint, _values_only_fingerprint

def _ann(x):
    if isinstance(x, (list, tuple, np.ndarray)):
        x = x[0] if len(x) else "{}"
    return json.loads(x) if isinstance(x, str) else (x or {})


def _gold(x):
    if isinstance(x, (list, tuple, np.ndarray)):
        return "|".join(map(str, x))
    return "" if x is None else str(x)


def _value_axis(ann):
    """The value axis spec (range/scale/direction) + secondary axis, as a hashable string."""
    ma = ann.get("main_axes", {}) or {}
    key = "x_axis" if ann.get("type") == "h_bar" else "y_axis"
    ax = ma.get(key, {}) or {}
    keep = {k: ax.get(k) for k in ("axis_range", "scale", "direction")}
    keep["secondary"] = ann.get("secondary_axis")
    return json.dumps(keep, sort_keys=True, default=str)


def from_hf(ds):
    df = ds.to_pandas() if hasattr(ds, "to_pandas") else ds.copy()
    df = df.reset_index(drop=True)
    df["hf_row"] = df.index
    df["ann"] = df["annotations"].map(_ann)
    df["gold_s"] = df["gold"].map(_gold)
    df["data_fp"] = df["ann"].map(_data_fingerprint)
    df["values_fp"] = df["ann"].map(_values_only_fingerprint)
    df["axis_fp"] = df["ann"].map(_value_axis)

    # ---- blocks = question instances ---------------------------------------
    df["block"] = (df["correct_or_misleading"] == 0).cumsum() - 1
    if (df["block"] < 0).any():
        raise ValueError("split does not start with a clean row; sort it first")
    chk = df.groupby("block").agg(nq=("question", "nunique"), ng=("gold_s", "nunique"),
                                  nt=("chart_type", "nunique"),
                                  nclean=("correct_or_misleading", lambda s: (s == 0).sum()))
    bad = chk[(chk.nq > 1) | (chk.ng > 1) | (chk.nt > 1) | (chk.nclean != 1)]
    if len(bad):
        raise ValueError(f"{len(bad)} blocks are not clean+misleading runs of one question: {bad.index[:5].tolist()}")

    clean = df[df.correct_or_misleading == 0].copy()
    mis = df[df.correct_or_misleading == 1].copy()

    # ---- clean chart id = data table of the clean row --------------------------
    clean["chart_id"] = clean["chart_type"] + "/" + clean["data_fp"]
    df["chart_id"] = df["block"].map(clean.set_index("block")["chart_id"])
    clean["qid"] = clean["chart_id"] + "#" + clean.groupby("chart_id").cumcount().astype(str)
    qid_of = clean.set_index("block")["qid"]
    df["qid"] = df["block"].map(qid_of)
    mis = df[df.correct_or_misleading == 1].copy()

    # ---- questions table ----------------------------------------------------
    labels = pd.Series({b: (list(d.misleader), {m: _gold(g) for m, g in zip(d.misleader, d.misleading_gold)})
                        for b, d in mis.groupby("block")}, dtype=object)
    q = clean[["qid", "chart_id", "chart_type", "question", "question_class", "gold_s", "block", "hf_row"]] \
        .rename(columns={"gold_s": "gold", "hf_row": "hf_row_clean"}).reset_index(drop=True)
    q["source"] = "PlotQA"
    q["imgname"] = q["chart_id"].str.split("/").str[-1]
    q["possible_misleading_techniques"] = q.block.map(lambda b: labels[b][0] if b in labels.index else [])
    q["misleading_answers"] = q.block.map(lambda b: labels[b][1] if b in labels.index else {})
    q["question_type"] = "template (PlotQA)"
    q["qgroup"] = q.question_class.map(QCLASS_GROUP).fillna(q.question_class)
    q["n_misleaders"] = q.possible_misleading_techniques.map(len)
    q["q_chars"] = q.question.str.len()
    q["q_words"] = q.question.str.split().map(len)
    q["gold_is_numeric"] = pd.to_numeric(q.gold, errors="coerce").notna()

    # ---- charts / variants (one variant per chart x misleader; any row's image will do)
    c = clean.drop_duplicates("chart_id")[["chart_id", "chart_type", "data_fp", "values_fp", "ann"]].copy()
    c["source"] = "PlotQA"; c["imgname"] = c.chart_id.str.split("/").str[-1]
    c["title"] = c.ann.map(lambda a: a.get("title"))
    c["n_series"] = c.ann.map(lambda a: len(normalise(a)[1]))
    c["n_categories"] = c.ann.map(lambda a: len(normalise(a)[0]))
    c["ann_type"] = c.ann.map(lambda a: a.get("type"))

    v = mis.sort_values("hf_row").drop_duplicates(["chart_id", "misleader"])[
        ["chart_id", "chart_type", "misleader", "hf_row", "data_fp", "values_fp", "axis_fp", "ann"]].copy()
    v["source"] = "PlotQA"; v["imgname"] = v.chart_id.str.split("/").str[-1]
    v["file"] = "hf_row:" + v.hf_row.astype(str)
    # do all rows of the same (chart, misleader) carry the same chart spec?
    spec = mis.assign(spec=mis.ann.map(lambda a: hashlib.md5(json.dumps(a, sort_keys=True).encode()).hexdigest()))
    v = v.merge(spec.groupby(["chart_id", "misleader"]).spec.nunique().rename("n_distinct_specs").reset_index(),
                on=["chart_id", "misleader"])

    qm = q[["qid", "chart_id", "source", "chart_type", "question_class", "qgroup",
            "possible_misleading_techniques", "misleading_answers", "gold"]] \
        .explode("possible_misleading_techniques").dropna(subset=["possible_misleading_techniques"]) \
        .rename(columns={"possible_misleading_techniques": "misleader"})
    qm["misleading_answer"] = [ma.get(m) for ma, m in zip(qm.misleading_answers, qm.misleader)]
    qm = qm.drop(columns="misleading_answers").reset_index(drop=True)

    return dict(rows=df, questions=q, charts=c, variants=v, qm=qm)


def applicability(q, c, v):
    """For every (question, variant of its chart): does the clean question + gold
    still apply to the misleading chart?"""
    ci = c.set_index("chart_id")
    pairs = q[["qid", "chart_id", "question", "qgroup2"]].merge(
        v[["chart_id", "misleader", "hf_row", "values_fp", "axis_fp", "ann"]], on="chart_id")
    clean_axis = ci["ann"].map(_value_axis)
    pairs["same_data"] = pairs.values_fp.values == ci.values_fp.loc[pairs.chart_id].values  # transposition-invariant
    pairs["axis_changed"] = pairs.axis_fp.values != clean_axis.loc[pairs.chart_id].values

    def dropped_named(r):
        if r.same_data:
            return False
        clean_series = list(normalise(ci.ann.loc[r.chart_id])[1])
        ql = r.question.lower()
        return any(s.lower() in ql for s in clean_series[1:] if len(s) > 2)

    pairs["q_names_removed_series"] = pairs.apply(dropped_named, axis=1)
    tick = pairs.qgroup2.eq("axis ticks")
    pairs["applies"] = "yes"
    pairs.loc[~pairs.same_data, "applies"] = "data reduced"
    pairs.loc[pairs.q_names_removed_series, "applies"] = "no: asked-about data removed"
    pairs.loc[tick & pairs.axis_changed, "applies"] = "no: tick question, axis redrawn"
    return pairs.drop(columns=["ann", "axis_fp", "values_fp"])


def export_subset(ds_or_df, rows, sel, out_dir):
    """Write the 2 x N images and a manifest (one line per representation)."""
    import os
    os.makedirs(f"{out_dir}/images", exist_ok=True)
    df = ds_or_df.to_pandas() if hasattr(ds_or_df, "to_pandas") else ds_or_df
    recs = []
    for i, r in enumerate(sel.itertuples()):
        pid = f"p{i:03d}"
        for rep, hf_row, mis in (("clean", r.hf_row_clean, "none"), ("misleading", r.hf_row_mis, r.misleader)):
            img = df.at[hf_row, "image"]
            path = f"images/{pid}_{rep}.png"
            data = img.get("bytes") if isinstance(img, dict) else None
            if data is None and hasattr(img, "save"):
                img.save(f"{out_dir}/{path}")
            elif data is not None:
                open(f"{out_dir}/{path}", "wb").write(data)
            recs.append(dict(pair_id=pid, representation=rep, image=path, hf_row=int(hf_row),
                             qid=r.qid, question=r.question, gold=r.gold, question_class=r.question_class,
                             qgroup=r.qgroup2, chart_type=r.chart_type, misleader=mis,
                             labeled_effective=bool(r.labeled) if rep == "misleading" else None,
                             misleading_gold_ref=r.misleading_answer_ref if rep == "misleading" else None,
                             applies=r.applies if rep == "misleading" else "yes"))
    man = pd.DataFrame(recs)
    man.to_json(f"{out_dir}/manifest.jsonl", orient="records", lines=True)
    man.to_csv(f"{out_dir}/manifest.csv", index=False)
    return man
