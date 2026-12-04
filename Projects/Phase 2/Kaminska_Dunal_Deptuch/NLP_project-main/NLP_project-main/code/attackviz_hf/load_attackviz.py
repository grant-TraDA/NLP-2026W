"""Loader for the AttackViz (ChartAttack) test split.

Builds three tables:
  questions  - one row per (chart, question) pair  [the unit of the dataset]
  charts     - one row per clean chart (correct annotation)
  variants   - one row per misleading chart annotation (chart x misleader)
  qm         - long table: one row per (question, effective misleader)
"""
import hashlib
import json
import os

import pandas as pd

DATA = os.environ.get("ATTACKVIZ_DATA", "/home/claude/src/chartAttack/data")
SOURCES = ["PlotQA", "ChartQA"]
CHART_TYPES = ["h_bar", "v_bar", "line"]

# misleading-annotation filename suffix -> question label
FILE2LABEL = {
    "inappropriate_use_log_scale": "inappropriate_use_of_log_scale",
    "inappropriate_use_line": "inappropriate_use_of_line",
}

# unify the two sources' question taxonomies into coarse groups
QCLASS_GROUP = {
    # PlotQA
    "data_retrieval": "retrieval",
    "min_max": "min/max",
    "comparison": "comparison",
    "arithmetic": "arithmetic",
    "compound": "compound",
    # ChartQA
    "Data retrieval": "retrieval",
    "Compositional": "compound",
    "Visual and Compositional": "compound",
}


def normalise(ann):
    """Return (categories, {series_label: [values]}) for any annotation schema."""
    data = ann.get("data", {})
    if isinstance(data, list):  # line-chart schema
        series = {str(d.get("label")): d.get("values", []) for d in data}
    else:
        series = {str(k): v for k, v in data.items()}
    cats = ann.get("categories")
    if cats is None:
        for ax in ("x_axis", "y_axis"):
            a = ann.get(ax)
            if isinstance(a, list):
                cats = a
                break
            if isinstance(a, dict) and "categories" in a:
                cats = a["categories"]
                break
    return [str(c) for c in (cats or [])], series


def _num(v):
    try:
        return round(float(v), 3)
    except (TypeError, ValueError):
        return None


def _data_fingerprint(ann):
    """Exact data identity: categories + series labels + values (design ignored)."""
    cats, series = normalise(ann)
    core = {"x": cats, "series": sorted((k, [_num(v) for v in vs]) for k, vs in series.items())}
    return hashlib.md5(json.dumps(core, sort_keys=True).encode()).hexdigest()[:12]


def _values_only_fingerprint(ann):
    """Multiset of numbers only - invariant to transposition / relabelling
    (stacked-bar misleaders swap series and categories)."""
    _, series = normalise(ann)
    vals = sorted(x for vs in series.values() for x in map(_num, vs) if x is not None)
    return hashlib.md5(json.dumps(vals).encode()).hexdigest()[:12]


def load(split="test"):
    q_rows, c_rows, v_rows = [], [], []
    for s in SOURCES:
        for t in CHART_TYPES:
            qpath = f"{DATA}/questions/{s}/{split}/correct_to_incorrect/correct_to_incorrect_{t}.json"
            for q in json.load(open(qpath, encoding="utf-8")):
                q = dict(q)
                q.update(source=s, chart_type=t)
                q_rows.append(q)

            cdir = f"{DATA}/correct_annotations/{s}/{split}/{t}"
            names = set()
            for f in os.listdir(cdir):
                ann = json.load(open(os.path.join(cdir, f), encoding="utf-8"))
                name = f[:-5]
                names.add(name)
                c_rows.append(dict(
                    source=s, chart_type=t, imgname=name,
                    title=ann.get("title"),
                    n_series=len(normalise(ann)[1]),
                    n_categories=len(normalise(ann)[0]),
                    data_fp=_data_fingerprint(ann),
                    values_fp=_values_only_fingerprint(ann),
                    ann_type=ann.get("type"),
                ))

            mdir = f"{DATA}/misleading_annotations/{s}/{split}/{t}"
            for f in os.listdir(mdir):
                stem = f[:-5]
                base = max((n for n in names if stem.startswith(n + "_")), key=len)
                suf = stem[len(base) + 1:]
                ann = json.load(open(os.path.join(mdir, f), encoding="utf-8"))
                v_rows.append(dict(
                    source=s, chart_type=t, imgname=base,
                    misleader=FILE2LABEL.get(suf, suf),
                    file=f, data_fp=_data_fingerprint(ann),
                    values_fp=_values_only_fingerprint(ann),
                    ann_type=ann.get("type"),
                ))

    questions = pd.DataFrame(q_rows)
    questions["question_type"] = questions["question_type"].fillna("template (PlotQA)")
    questions["qgroup"] = questions["question_class"].map(QCLASS_GROUP)
    questions["chart_id"] = questions["source"] + "/" + questions["chart_type"] + "/" + questions["imgname"]
    questions["qid"] = questions["chart_id"] + "#" + questions.groupby("chart_id").cumcount().astype(str)
    questions["n_misleaders"] = questions["possible_misleading_techniques"].map(len)
    questions["q_chars"] = questions["question"].str.len()
    questions["q_words"] = questions["question"].str.split().map(len)
    questions["gold_is_numeric"] = pd.to_numeric(questions["gold"], errors="coerce").notna()

    charts = pd.DataFrame(c_rows)
    charts["chart_id"] = charts["source"] + "/" + charts["chart_type"] + "/" + charts["imgname"]
    variants = pd.DataFrame(v_rows)
    variants["chart_id"] = variants["source"] + "/" + variants["chart_type"] + "/" + variants["imgname"]

    qm = questions[["qid", "chart_id", "source", "chart_type", "question_class", "qgroup",
                    "possible_misleading_techniques", "misleading_answers", "gold"]] \
        .explode("possible_misleading_techniques") \
        .rename(columns={"possible_misleading_techniques": "misleader"})
    qm["misleading_answer"] = [ma.get(m) for ma, m in zip(qm["misleading_answers"], qm["misleader"])]
    qm = qm.drop(columns="misleading_answers").reset_index(drop=True)
    return questions, charts, variants, qm


if __name__ == "__main__":
    q, c, v, qm = load()
    print(len(q), "questions |", len(c), "clean charts |", len(v), "misleading charts |", len(qm), "(q, misleader) pairs")
