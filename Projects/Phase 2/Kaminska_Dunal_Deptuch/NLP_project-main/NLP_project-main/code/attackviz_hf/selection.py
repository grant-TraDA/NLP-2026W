"""Selection procedure for an AttackViz PoC subset.

Unit of analysis = one *clean chart* (underlying data table).  For each chart we
pick exactly ONE question and K misleading variants of that chart, so that

  * no data table is reused (independent units; cross-chart duplicates removed),
  * every sample is a paired comparison: clean chart vs misleading chart,
    same question, same data -> per-sample effect = answer flip,
  * misleader marginals, question-group marginals and their joint cells are
    filled as evenly as the data allows (greedy least-filled-first),
  * confounded variants (stacked bars that silently drop series) can be excluded.

Two candidate pools:
  "labeled"  - only (question, misleader) pairs AttackViz marks as effective.
               All positives by construction (majority of 3 MLLMs flipped).
  "variant"  - any misleading variant that exists for the question's chart,
               labelled or not. Unlabelled pairs are the natural negatives /
               controls that let you estimate *which* misleader hurts *which*
               question more, rather than re-confirming the labels.
"""
import json
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from load_attackviz import DATA, load, normalise


def tick_aware_group(q):
    g = q["qgroup"].copy()
    g[q["question"].str.contains("tick", case=False)] = "axis ticks"
    return g


def stacked_audit(q, v):
    """For every stacked variant: how much data it keeps, and for each question
    of that chart whether the question names a series the variant dropped."""
    rows = []
    st = v[v.misleader == "inappropriate_use_of_stacked"]
    for _, r in st.iterrows():
        ca = normalise(json.load(open(f"{DATA}/correct_annotations/{r.source}/test/{r.chart_type}/{r.imgname}.json", encoding="utf-8")))
        ma = normalise(json.load(open(f"{DATA}/misleading_annotations/{r.source}/test/{r.chart_type}/{r.file}", encoding="utf-8")))
        n_clean = sum(len(x) for x in ca[1].values())
        n_mis = sum(len(x) for x in ma[1].values())
        clean_series = list(ca[1].keys())
        # the generator keeps the first series and re-labels it by category
        dropped = clean_series[1:] if n_mis < n_clean else []
        for _, qq in q[q.chart_id == r.chart_id].iterrows():
            ql = qq.question.lower()
            rows.append(dict(
                qid=qq.qid, chart_id=r.chart_id, misleader=r.misleader,
                kept_frac=n_mis / n_clean,
                drops_data=n_mis < n_clean,
                q_names_dropped_series=any(s.lower() in ql for s in dropped if len(s) > 2),
            ))
    return pd.DataFrame(rows)


def build_pool(q, v, qm, pool="variant", stacked_policy="drop_lossy", dedupe=True, seed=0):
    """All eligible (question, misleader) candidate pairs, one row each."""
    lab = set(zip(qm.qid, qm.misleader))
    cand = q[["qid", "chart_id", "source", "chart_type", "qgroup2"]].merge(
        v[["chart_id", "misleader", "file"]], on="chart_id")
    cand["labeled"] = [(a, b) in lab for a, b in zip(cand.qid, cand.misleader)]
    if pool == "labeled":
        cand = cand[cand.labeled]

    if stacked_policy != "keep":
        sa = stacked_audit(q, v).set_index(["qid", "misleader"])
        key = list(zip(cand.qid, cand.misleader))
        is_st = cand.misleader.eq("inappropriate_use_of_stacked")
        lossy = np.array([sa.loc[k, "drops_data"] if k in sa.index else False for k in key])
        names = np.array([sa.loc[k, "q_names_dropped_series"] if k in sa.index else False for k in key])
        if stacked_policy == "drop_lossy":          # keep only data-preserving stacked variants
            cand = cand[~(is_st & lossy)]
        elif stacked_policy == "drop_answer_removed":  # drop only if the asked-about series is gone
            cand = cand[~(is_st & names)]
        elif stacked_policy == "drop_all":
            cand = cand[~is_st]

    if dedupe:  # same data table under two chart ids (PlotQA h_bar/v_bar twins): keep one
        c = q.drop_duplicates("chart_id").set_index("chart_id")
        twins = pd.Series({k: sorted(d.index)[1:] for k, d in c.groupby("values_fp")}, dtype=object)
        drop = {x for lst in twins for x in lst}
        cand = cand[~cand.chart_id.isin(drop)]
    return cand.reset_index(drop=True)


def select(cand, k=1, n=None, seed=0, w_joint=1.0, w_label=1.0, init=None):
    """Greedy balanced selection: one question per chart, k misleaders per question.

    Each step picks, among all remaining charts' candidate units, the one whose
    misleader(s) / question group / (misleader, group) cell / (misleader, label)
    cell are currently least filled. Ties are broken at random (seeded)."""
    rng = np.random.default_rng(seed)
    # candidate units: (chart, question, tuple of k misleaders)
    units = []
    for (cid, qid), d in cand.groupby(["chart_id", "qid"]):
        ms = list(d.misleader)
        labs = dict(zip(d.misleader, d.labeled))
        if len(ms) < k:
            continue
        g = d.qgroup2.iat[0]
        if k == 1:
            combos = [(m,) for m in ms]
        else:
            combos = [tuple(sorted(x)) for x in pd.Series(ms).pipe(
                lambda s: [(a, b) for i, a in enumerate(s) for b in s[i + 1:]])]
        for combo in combos:
            units.append((cid, qid, g, d.chart_type.iat[0], combo, tuple(labs[m] for m in combo)))
    if not units:
        return pd.DataFrame()
    by_chart = defaultdict(list)
    for u in units:
        by_chart[u[0]].append(u)
    n_max = len(by_chart)
    n = n_max if n is None else min(n, n_max)

    cm, cg, cmg, cml, ct = Counter(), Counter(), Counter(), Counter(), Counter()
    if init is not None and len(init):  # continue balancing on top of an earlier selection
        for r in init.drop_duplicates("qid").itertuples():
            cg[r.qgroup2] += 1; ct[r.chart_type] += 1
        for r in init.itertuples():
            cm[r.misleader] += 1; cmg[(r.misleader, r.qgroup2)] += 1; cml[(r.misleader, r.labeled)] += 1
    chosen, remaining = [], set(by_chart)
    jitter = {id(u): rng.random() * 1e-3 for u in units}
    while len(chosen) < n and remaining:
        best, best_s = None, None
        for cid in remaining:
            for u in by_chart[cid]:
                _, _, g, t, combo, labs = u
                s = cg[g] + 0.5 * ct[t] + sum(
                    cm[m] + w_joint * cmg[(m, g)] + w_label * cml[(m, lb)]
                    for m, lb in zip(combo, labs)) / len(combo) + jitter[id(u)]
                if best_s is None or s < best_s:
                    best, best_s = u, s
        cid, qid, g, t, combo, labs = best
        chosen.append(best)
        remaining.discard(cid)
        cg[g] += 1; ct[t] += 1
        for m, lb in zip(combo, labs):
            cm[m] += 1; cmg[(m, g)] += 1; cml[(m, lb)] += 1
    rows = []
    for i, (cid, qid, g, t, combo, labs) in enumerate(chosen):
        for m, lb in zip(combo, labs):
            rows.append(dict(order=i, chart_id=cid, qid=qid, qgroup2=g, chart_type=t, misleader=m, labeled=lb))
    return pd.DataFrame(rows)


def extend(sel, cand, need, k=1, seed=0, max_rounds=None, exclude_charts=(), round_offset=0):
    """Add up to `need` questions from `cand`, continuing the balance counters of `sel`.
    Each round adds at most one new question per chart; a question, and a
    (chart, misleader) image, is never used twice."""
    cur, r = sel, 0
    while need > 0 and (max_rounds is None or r < max_rounds):
        r += 1
        used_q = set(cur.qid) if len(cur) else set()
        used_cm = set(zip(cur.chart_id, cur.misleader)) if len(cur) else set()
        cm = pd.Series(list(zip(cand.chart_id, cand.misleader)), index=cand.index)
        c2 = cand[~cand.qid.isin(used_q) & ~cand.chart_id.isin(set(exclude_charts)) & ~cm.isin(used_cm)]
        s2 = select(c2, k=k, n=need, seed=seed + r, init=cur if len(cur) else None)
        if s2.empty:
            break
        s2["order"] += (cur.order.max() + 1) if len(cur) else 0
        s2["round"] = r + round_offset
        cur = pd.concat([cur, s2], ignore_index=True) if len(cur) else s2
        need -= s2.qid.nunique()
    return cur


def select_nested(cand, n_total=1000, n_poc=100, k=1, seed=0, max_rounds=None):
    """Balanced selection of n_total questions whose first n_poc picks form the PoC.

    Round 1 takes one question per clean chart, in greedy order, so every prefix
    is balanced: the first n_poc picks ARE the balanced PoC. If one question per
    chart cannot reach n_total, later rounds add another question from charts
    already used (never a PoC chart, never the same chart x misleader twice),
    continuing the same balance counters. The reserve stays chart-disjoint from
    the PoC. max_rounds caps questions per chart (1 = strictly one per chart)."""
    sel = select(cand, k=k, n=n_total, seed=seed)
    sel["round"] = 1
    need = n_total - sel.qid.nunique()
    if need > 0 and (max_rounds is None or max_rounds > 1):
        poc_charts = set(sel[sel.order < n_poc].chart_id)
        sel = extend(sel, cand, need, k=k, seed=seed + 1, exclude_charts=poc_charts, round_offset=1,
                     max_rounds=None if max_rounds is None else max_rounds - 1)
    sel["split"] = np.where(sel.order < n_poc, "poc", "reserve")
    return sel


def random_baseline(cand, k=1, n=100, seed=0):
    """Naive alternative for comparison: random chart, random question, random k variants."""
    rng = np.random.default_rng(seed)
    charts = cand.chart_id.unique()
    rng.shuffle(charts)
    rows = []
    for cid in charts:
        d = cand[cand.chart_id == cid]
        qs = [qid for qid, dd in d.groupby("qid") if len(dd) >= k]
        if not qs:
            continue
        qid = qs[rng.integers(len(qs))]
        dd = d[d.qid == qid].sample(k, random_state=int(rng.integers(1e9)))
        rows += dd[["chart_id", "qid", "qgroup2", "chart_type", "misleader", "labeled"]].to_dict("records")
        if len({r["chart_id"] for r in rows}) >= n:
            break
    return pd.DataFrame(rows)


def balance_report(sel, all_m, all_g):
    ct = pd.crosstab(sel.misleader, sel.qgroup2).reindex(index=all_m, columns=all_g, fill_value=0)
    m = ct.sum(1)
    feasible = None
    return dict(
        units=sel.qid.nunique(), pairs=len(sel),
        min_per_misleader=int(m.min()), max_per_misleader=int(m.max()),
        nonempty_cells=int((ct > 0).sum().sum()),
        cells_ge3=int((ct >= 3).sum().sum()),
        pct_labeled=round(100 * sel.labeled.mean(), 1),
    )


def prepare():
    q, c, v, qm = load()
    q["qgroup2"] = tick_aware_group(q)
    q = q.merge(c[["chart_id", "values_fp"]], on="chart_id")
    return q, c, v, qm
