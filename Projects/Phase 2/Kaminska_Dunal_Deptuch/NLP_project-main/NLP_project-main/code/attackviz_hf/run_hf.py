"""AttackViz (Hugging Face) test split: full EDA report + nested 1000/100 subset.

    pip install datasets pandas numpy matplotlib
    python run_hf.py --out hf_out                 # real data from INSAIT-Institute/AttackViz
    python run_hf.py --out mock_out --mock        # offline test (GitHub JSONs, no images)

Output (in --out):
    report.html                 self-contained report (open in a browser)
    figures/*.png, tables/*.csv the figures and tables used in it
    subset/selection.csv        1000 questions, column split = poc | reserve
    subset/manifest_{all,poc,reserve}.csv/.jsonl   one row per image (clean + misleading)
    subset/images/              q0000_clean.png, q0000_misleading.png, ...
    summary.json                every number in the report
"""
import argparse
import base64
import html
import io
import itertools
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hf_attackviz import applicability, from_hf
from selection import balance_report, extend, random_baseline, select, select_nested, tick_aware_group

# ---------------------------------------------------------------- style
SER = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TXT2,
    "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlecolor": TXT, "axes.titlelocation": "left",
    "figure.dpi": 130, "savefig.bbox": "tight", "legend.frameon": False})
CMAP = LinearSegmentedColormap.from_list("seq", SEQ)
M_SHORT = {"3d": "3D", "dual_axis": "dual axis", "inappropriate_use_of_line": "line for categorical",
           "inappropriate_use_of_log_scale": "log scale", "inappropriate_use_of_stacked": "stacked",
           "ineffective_color_scheme": "colour scheme", "inverted_axis": "inverted axis",
           "misrepresentation": "misrepresentation", "inappropriate_axis_range": "axis range",
           "truncated_axis": "truncated axis"}
ms = lambda m: M_SHORT.get(m, m)
G_ORDER = ["retrieval", "axis ticks", "min/max", "comparison", "arithmetic", "compound"]
CT_ORDER = ["v_bar", "h_bar", "line"]
APPLY_ORDER = ["yes", "data reduced", "no: asked-about data removed", "no: tick question, axis redrawn"]
APPLY_COL = {"yes": SER[0], "data reduced": SER[3], "no: asked-about data removed": SER[7],
             "no: tick question, axis redrawn": SER[6]}


def hbar(ax, s, title, color=SER[0]):
    s = s[::-1]
    ax.barh([str(i) for i in s.index], s.values, color=color, height=0.62)
    for i, val in enumerate(s.values):
        ax.text(val, i, f" {val:,.0f}", va="center", color=TXT, fontsize=9)
    ax.set_title(title); ax.xaxis.set_visible(False); ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def stacked_h(ax, df, colors, title, legend_cols=3, pct=False):
    left = np.zeros(len(df))
    for i, col in enumerate(df.columns):
        ax.barh([str(x) for x in df.index[::-1]], df[col].values[::-1], left=left[::-1],
                color=colors[i] if isinstance(colors, list) else colors[col], height=0.62,
                label=str(col), edgecolor="white", linewidth=1.5)
        left += df[col].values
    ax.set_title(title); ax.tick_params(axis="y", length=0)
    if pct: ax.set_xlim(0, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=legend_cols, fontsize=8)


def heat(ax, ct, title, fmt="{:.0f}"):
    ax.imshow(ct.values, cmap=CMAP, aspect="auto", vmin=0)
    ax.set_xticks(range(ct.shape[1]), ct.columns, rotation=30, ha="right")
    ax.set_yticks(range(ct.shape[0]), ct.index); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    vmax = np.nanmax(ct.values) if ct.size else 1
    for i, j in itertools.product(range(ct.shape[0]), range(ct.shape[1])):
        val = ct.values[i, j]
        ax.text(j, i, "·" if val == 0 else fmt.format(val), ha="center", va="center", fontsize=9,
                color="white" if val > 0.55 * vmax else TXT)
    ax.set_title(title)


# ---------------------------------------------------------------- data
def load_df(mock, split):
    if mock:
        from hf_select import load_mock
        return load_mock(split)
    from datasets import Image, load_dataset
    ds = load_dataset("INSAIT-Institute/AttackViz", split=split)
    return ds.cast_column("image", Image(decode=False)).to_pandas()


def split_tables(df, prefix=""):
    """from_hf + question groups + applicability for one split; ids get `prefix`."""
    T = from_hf(df)
    R, q, c, v, qm = T["rows"], T["questions"], T["charts"], T["variants"], T["qm"]
    if prefix:
        for t in (R, q, c, v, qm):
            for col in ("qid", "chart_id"):
                if col in t: t[col] = prefix + t[col].astype(str)
    q["qgroup2"] = tick_aware_group(q)
    app = applicability(q, c, v)
    lab = set(zip(qm.qid, qm.misleader))
    app["labeled"] = [(x, m) in lab for x, m in zip(app.qid, app.misleader)]
    own = R[R.correct_or_misleading == 1].set_index(["qid", "misleader"]).hf_row
    app["hf_row_mis"] = [own.get((x, m), r) for x, m, r in zip(app.qid, app.misleader, app.hf_row)]
    return dict(df=df, R=R, q=q, c=c, v=v, qm=qm, app=app)


def make_cand(app, q, c, pool, allow_reduced, exclude_values_fp=()):
    ok = app.applies.eq("yes") | (allow_reduced & app.applies.eq("data reduced"))
    cd = app[ok].merge(q[["qid", "chart_type"]], on="qid")
    if pool == "labeled":
        cd = cd[cd.labeled]
    twins = c.groupby("values_fp").chart_id.apply(lambda s: sorted(s)[1:])
    drop = {x for lst in twins for x in lst} | set(c[c.values_fp.isin(set(exclude_values_fp))].chart_id)
    return cd[~cd.chart_id.isin(drop)].reset_index(drop=True)


def img_bytes(df, row):
    im = df.at[row, "image"]
    return im.get("bytes") if isinstance(im, dict) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="hf_out")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-total", type=int, default=1000)
    ap.add_argument("--n-poc", type=int, default=100)
    ap.add_argument("--pool", choices=["variant", "labeled"], default="variant")
    ap.add_argument("--allow-reduced", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--max-per-chart", type=int, default=0, help="max questions per clean chart (0 = no cap)")
    ap.add_argument("--fill-splits", default="", help="e.g. val,train: top up the reserve if the main split runs out")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    FIG, TAB, SUB = (f"{a.out}/{d}" for d in ("figures", "tables", "subset"))
    for d in (FIG, TAB, SUB): os.makedirs(d, exist_ok=True)
    save = lambda fig, name: (fig.savefig(f"{FIG}/{name}.png"), plt.close(fig))

    df = load_df(a.mock, a.split)
    T = from_hf(df)
    R, q, c, v, qm = T["rows"], T["questions"], T["charts"], T["variants"], T["qm"]
    q["qgroup2"] = tick_aware_group(q)
    qm = qm.merge(q[["qid", "qgroup2"]], on="qid")
    M = list(qm.misleader.value_counts().index)
    S = dict(mock=a.mock, split=a.split, seed=a.seed, max_per_chart=a.max_per_chart, fill_splits=a.fill_splits)

    # ============ 1. linkage ==================================================
    qpc, vpc = q.groupby("chart_id").size(), v.groupby("chart_id").size()
    twins = c.groupby("values_fp").chart_id.apply(list)
    twins = twins[twins.map(len) > 1]
    shared = qm.groupby(["chart_id", "misleader"]).qid.nunique()
    S["link"] = dict(
        rows=len(R), clean_rows=int((R.correct_or_misleading == 0).sum()), mis_rows=int((R.correct_or_misleading == 1).sum()),
        questions=len(q), charts=len(c), variants=len(v), labels=len(qm),
        charts_single_q=int((qpc == 1).sum()), charts_multi_q=int((qpc > 1).sum()),
        q_sharing_chart=int(qpc[qpc > 1].sum()), max_q_per_chart=int(qpc.max()),
        q_per_chart=qpc.value_counts().sort_index().to_dict(), variants_per_chart=vpc.value_counts().sort_index().to_dict(),
        inconsistent_specs=int((v.n_distinct_specs > 1).sum()), twin_groups=len(twins),
        variants_shared=int((shared > 1).sum()), variants_labeled=int(len(shared)),
        chart_types_per_misleader={ms(m): sorted(t) for m, t in qm.groupby("misleader").chart_type.unique().items()})
    fig, ax = plt.subplots(1, 2, figsize=(11, 2.9), gridspec_kw={"wspace": 0.45})
    hbar(ax[0], qpc.value_counts().sort_index(), "Questions per clean chart (n charts)")
    hbar(ax[1], vpc.value_counts().sort_index(), "Misleading versions per clean chart (n charts)", SER[1])
    save(fig, "01_per_chart")

    # ============ 2. applicability ============================================
    app = applicability(q, c, v)
    lab = set(zip(qm.qid, qm.misleader))
    app["labeled"] = [(x, m) in lab for x, m in zip(app.qid, app.misleader)]
    own = R[R.correct_or_misleading == 1].set_index(["qid", "misleader"]).hf_row
    app["hf_row_mis"] = [own.get((x, m), r) for x, m, r in zip(app.qid, app.misleader, app.hf_row)]
    app.to_csv(f"{TAB}/applicability_all_pairs.csv", index=False)
    al = app[app.labeled]
    ct_app = pd.crosstab(al.misleader.map(ms), al.applies).reindex(columns=APPLY_ORDER, fill_value=0)
    ct_app = ct_app.loc[ct_app.sum(axis=1).sort_values(ascending=False).index]
    ct_app.to_csv(f"{TAB}/applicability_labeled_by_misleader.csv")
    S["apply"] = dict(labeled=al.applies.value_counts().reindex(APPLY_ORDER, fill_value=0).to_dict(),
                      all=app.applies.value_counts().reindex(APPLY_ORDER, fill_value=0).to_dict(),
                      n_labeled=len(al), n_all=len(app),
                      by_misleader=ct_app.to_dict("index"),
                      tick_redrawn_by_misleader=al[al.applies.eq("no: tick question, axis redrawn")].misleader.map(ms).value_counts().to_dict())
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(ct_app) + 1.2))
    stacked_h(ax, ct_app, APPLY_COL, "Does the clean question + gold apply to the misleading chart? (labelled pairs)", legend_cols=2)
    ax.set_xlabel("labelled (question, misleader) pairs")
    save(fig, "02_applicability")

    # examples (only when images are present)
    examples = []
    for cat in APPLY_ORDER:
        d = al[al.applies.eq(cat)]
        if d.empty: continue
        r = d.iloc[0]
        cb, mb = img_bytes(df, int(q.set_index("qid").hf_row_clean[r.qid])), img_bytes(df, int(r.hf_row_mis))
        if cb and mb:
            qq = q.set_index("qid").loc[r.qid]
            examples.append(dict(cat=cat, question=qq.question, gold=qq.gold, misleader=ms(r.misleader),
                                 mgold=qq.misleading_answers.get(r.misleader),
                                 clean=base64.b64encode(cb).decode(), mis=base64.b64encode(mb).decode()))

    # ============ 3. distributions ============================================
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.2), gridspec_kw={"width_ratios": [0.8, 1.2, 1.3], "wspace": 0.6})
    hbar(ax[0], q.chart_type.value_counts().reindex(CT_ORDER), "Questions by chart type")
    hbar(ax[1], q.qgroup2.value_counts().reindex(G_ORDER).fillna(0), "Questions by question group")
    hbar(ax[2], qm.misleader.map(ms).value_counts(), "Effective-misleader labels", SER[1])
    save(fig, "03_distributions")
    S["dist"] = dict(chart_type=q.chart_type.value_counts().to_dict(), qgroup=q.qgroup2.value_counts().to_dict(),
                     qclass=q.question_class.value_counts().to_dict(),
                     labels=qm.misleader.map(ms).value_counts().to_dict(),
                     tick_q=int(q.qgroup2.eq("axis ticks").sum()),
                     dr_q=int(q.question_class.eq("data_retrieval").sum()))
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.3), gridspec_kw={"width_ratios": [1, 1.6], "wspace": 0.3})
    heat(ax[0], pd.crosstab(q.chart_type, q.qgroup2).reindex(index=CT_ORDER, columns=G_ORDER, fill_value=0),
         "Chart type × question group (questions)")
    heat(ax[1], pd.crosstab(qm.chart_type, qm.misleader.map(ms)).reindex(index=CT_ORDER, columns=[ms(m) for m in M], fill_value=0),
         "Chart type × misleader (labels)")
    save(fig, "04_heat_chart")

    # ============ 4. question stats ===========================================
    q["answer_type"] = np.where(q.gold.str.lower().isin(["yes", "no"]), "yes/no",
                                np.where(q.gold_is_numeric, "numeric", "text"))
    st = q.groupby("qgroup2").agg(n=("qid", "size"), words_mean=("q_words", "mean"), words_median=("q_words", "median"),
                                  words_min=("q_words", "min"), words_max=("q_words", "max"), chars_mean=("q_chars", "mean"),
                                  labels_per_q=("n_misleaders", "mean"),
                                  pct_multi=("n_misleaders", lambda s: 100 * (s > 1).mean()),
                                  pct_numeric=("answer_type", lambda s: 100 * (s == "numeric").mean()),
                                  pct_yesno=("answer_type", lambda s: 100 * (s == "yes/no").mean())
                                  ).reindex([g for g in G_ORDER if g in set(q.qgroup2)]).round(1)
    st.to_csv(f"{TAB}/question_stats_by_group.csv")
    S["qstats"] = st.reset_index().to_dict("records")
    S["qall"] = dict(words_mean=round(q.q_words.mean(), 1), words_median=float(q.q_words.median()),
                     answer=q.answer_type.value_counts().to_dict(), labels_mean=round(q.n_misleaders.mean(), 2),
                     n_labels=q.n_misleaders.value_counts().sort_index().to_dict(),
                     series_mean=round(c.n_series.mean(), 1), cats_mean=round(c.n_categories.mean(), 1))
    G = list(st.index)
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.4), gridspec_kw={"width_ratios": [1.5, 1, 1], "wspace": 0.4})
    import inspect
    horiz = ({"orientation": "horizontal"} if "orientation" in inspect.signature(ax[0].boxplot).parameters
             else {"vert": False})  # matplotlib >=3.10 vs older
    bp = ax[0].boxplot([q.loc[q.qgroup2 == g, "q_words"].values for g in G], **horiz,
                       widths=0.55, patch_artist=True, medianprops=dict(color=TXT, linewidth=1.5),
                       flierprops=dict(markersize=3, markeredgecolor=TXT2), whiskerprops=dict(color=TXT2), capprops=dict(color=TXT2))
    for b in bp["boxes"]: b.set(facecolor=SEQ[2], edgecolor=SEQ[5])
    ax[0].set_yticks(range(1, len(G) + 1), G)
    ax[0].invert_yaxis(); ax[0].set_xlabel("words per question"); ax[0].set_title("Question length by group"); ax[0].tick_params(axis="y", length=0)
    at = (pd.crosstab(q.qgroup2, q.answer_type, normalize="index") * 100).reindex(index=G, columns=["numeric", "yes/no", "text"], fill_value=0)
    stacked_h(ax[1], at, SER[:3], "Answer type (% of group)", pct=True)
    lc = pd.crosstab(q.qgroup2, q.n_misleaders.clip(upper=4)).reindex(G)
    lc.columns = [str(x) if x < 4 else "4+" for x in lc.columns]
    lcol = {"0": "#d0d0d0", "1": SEQ[2], "2": SEQ[4], "3": SEQ[6], "4+": SEQ[7]}
    stacked_h(ax[2], lc.div(lc.sum(axis=1), axis=0) * 100, {k: lcol[k] for k in lc.columns},
              "Effective misleaders per question (%)", legend_cols=5, pct=True)
    ax[2].set_yticks([])
    save(fig, "05_question_stats")

    # ============ 5. misleader x question group ===============================
    ctg = pd.crosstab(qm.misleader.map(ms), qm.qgroup2).reindex(index=[ms(m) for m in M], columns=G, fill_value=0)
    types_for = qm.groupby("misleader").chart_type.unique()
    denom = pd.DataFrame({ms(m): q[q.chart_type.isin(t)].qgroup2.value_counts() for m, t in types_for.items()}).T \
        .reindex(index=ctg.index, columns=G).fillna(0)
    rate = (ctg / denom.replace(0, np.nan) * 100).fillna(0)
    ctg.to_csv(f"{TAB}/misleader_x_group_counts.csv"); rate.round(1).to_csv(f"{TAB}/misleader_x_group_rate.csv")
    fig, ax = plt.subplots(1, 2, figsize=(13, 0.38 * len(M) + 1.6), gridspec_kw={"wspace": 0.45})
    heat(ax[0], ctg, "Misleader × question group (label counts)")
    heat(ax[1], rate, "…as % of eligible questions (chart type allows it)")
    save(fig, "06_heat_misleader_group")
    top = rate.stack()
    top = top[ctg.stack().reindex(top.index) >= 20].sort_values(ascending=False)  # ignore tiny cells
    S["mxq_top"] = [dict(m=i[0], g=i[1], pct=round(val, 0), n=int(ctg.loc[i])) for i, val in top.head(5).items()]
    S["m_overall_rate"] = (ctg.sum(axis=1) / denom.sum(axis=1) * 100).round(1).sort_values(ascending=False).to_dict()

    # ============ 6. selection ================================================
    def pool(p, allow):
        ok = app.applies.eq("yes") | (allow & app.applies.eq("data reduced"))
        cd = app[ok].merge(q[["qid", "chart_type"]], on="qid")
        if p == "labeled": cd = cd[cd.labeled]
        drop = {x for lst in twins for x in sorted(lst)[1:]}
        return cd[~cd.chart_id.isin(drop)].reset_index(drop=True)

    grid = []
    for p, allow, k in itertools.product(["variant", "labeled"], [False, True], [1, 2]):
        cd = pool(p, allow)
        units = cd.groupby(["chart_id", "qid"]).size()
        nmax = int((units >= k).groupby(level=0).any().sum())
        s100 = select(cd, k=k, n=100, seed=a.seed)
        br = balance_report(s100, sorted(cd.misleader.unique()), G)
        rb = pd.DataFrame([balance_report(random_baseline(cd, k=k, n=100, seed=s), sorted(cd.misleader.unique()), G) for s in range(5)])
        grid.append(dict(pool=p, data_reduced="allowed" if allow else "excluded", k=k, max_charts=nmax,
                         max_questions=int(units.index.get_level_values(1).nunique()) if k == 1 else int((units >= k).sum()),
                         min_per_m=br["min_per_misleader"], cells_ge3=br["cells_ge3"], cells=br["nonempty_cells"],
                         rand_min_per_m=round(rb.min_per_misleader.mean(), 1), rand_cells_ge3=round(rb.cells_ge3.mean(), 1)))
    grid = pd.DataFrame(grid); grid.to_csv(f"{TAB}/selection_size_grid.csv", index=False)
    S["grid"] = grid.to_dict("records")

    cand = pool(a.pool, a.allow_reduced)
    cap = a.max_per_chart or None
    sel = select_nested(cand, n_total=a.n_total, n_poc=a.n_poc, k=1, seed=a.seed, max_rounds=cap)
    sel["source_split"] = a.split
    from_main = int(sel.qid.nunique())
    ctx = {a.split: dict(df=df, R=R, q=q, cand=cand)}
    seen_fp, fill_log = set(c.values_fp), {}
    for sp in [x.strip() for x in a.fill_splits.split(",") if x.strip()]:
        need = a.n_total - sel.qid.nunique()
        if need <= 0:
            break
        X = split_tables(load_df(a.mock, sp), prefix=f"{sp}:")
        cx = make_cand(X["app"], X["q"], X["c"], a.pool, a.allow_reduced, exclude_values_fp=seen_fp)
        seen_fp |= set(X["c"].values_fp)
        before = sel.order.max()
        sel = extend(sel, cx, need, k=1, seed=a.seed + 100, max_rounds=cap)
        new = sel.order > before
        sel.loc[new, "split"] = "reserve"; sel.loc[new, "source_split"] = sp
        ctx[sp] = dict(df=X["df"], R=X["R"], q=X["q"], cand=cx)
        fill_log[sp] = dict(added=int(sel[new].qid.nunique()), eligible_charts=int(cx.chart_id.nunique()),
                            eligible_questions=int(cx.qid.nunique()))
    Mc = sorted(sel.misleader.unique())
    S["subset"] = dict(pool=a.pool, allow_reduced=a.allow_reduced, requested=a.n_total, n_poc=a.n_poc,
                       selected=int(sel.qid.nunique()), charts=int(sel.chart_id.nunique()),
                       by_round=sel.groupby("round").qid.nunique().to_dict(),
                       one_per_chart_max=int(cand.chart_id.nunique()),
                       max_questions_main=int(cand.qid.nunique()), from_main=from_main, fill=fill_log,
                       main_extra_rounds=int(sel[(sel.source_split == a.split) & (sel["round"] > 1)].qid.nunique()),
                       by_source=sel.drop_duplicates("qid").source_split.value_counts().to_dict(),
                       full=balance_report(sel, Mc, G), poc=balance_report(sel[sel.split == "poc"], Mc, G),
                       reserve=balance_report(sel[sel.split == "reserve"], Mc, G),
                       by_m=pd.crosstab(sel.misleader.map(ms), sel.split).to_dict("index"),
                       by_g=pd.crosstab(sel.qgroup2, sel.split).to_dict("index"),
                       by_t=pd.crosstab(sel.chart_type, sel.split).to_dict("index"),
                       overlap_charts=len(set(sel[sel.split == "poc"].chart_id) & set(sel[sel.split == "reserve"].chart_id)))
    fig, ax = plt.subplots(1, 2, figsize=(13, 0.38 * len(Mc) + 1.6), gridspec_kw={"wspace": 0.45})
    for i, (lbl, d) in enumerate([(f"Full subset ({sel.qid.nunique():,} questions)", sel), (f"PoC ({a.n_poc})", sel[sel.split == "poc"])]):
        heat(ax[i], pd.crosstab(d.misleader.map(ms), d.qgroup2).reindex(index=[ms(m) for m in Mc], columns=G, fill_value=0),
             f"{lbl}: misleader × group")
    save(fig, "07_subset_heat")
    bm = pd.crosstab([sel.misleader.map(ms)], [sel.split, sel.labeled]).reindex(index=[ms(m) for m in Mc], fill_value=0)
    fig, ax = plt.subplots(1, 2, figsize=(13, 0.38 * len(Mc) + 1.4), gridspec_kw={"wspace": 0.45})
    for i, sp in enumerate(["poc", "reserve"]):
        d = pd.DataFrame({"labelled effective": bm.get((sp, True), 0), "control": bm.get((sp, False), 0)}, index=bm.index)
        stacked_h(ax[i], d, SER[:2], f"{'PoC' if sp == 'poc' else 'Reserve'}: pairs per misleader", legend_cols=2)
    save(fig, "08_subset_labels")

    # ---- export subset --------------------------------------------------------
    sel = sel.sort_values("order").reset_index(drop=True)
    QI = {sp: x["q"].set_index("qid") for sp, x in ctx.items()}
    CI = {sp: x["cand"].set_index(["qid", "misleader"]) for sp, x in ctx.items()}
    look = lambda sp, x, col: QI[sp].at[x, col]
    sel["question"] = [look(sp, x, "question") for sp, x in zip(sel.source_split, sel.qid)]
    sel["gold"] = [look(sp, x, "gold") for sp, x in zip(sel.source_split, sel.qid)]
    sel["question_class"] = [look(sp, x, "question_class") for sp, x in zip(sel.source_split, sel.qid)]
    sel["hf_row_clean"] = [int(look(sp, x, "hf_row_clean")) for sp, x in zip(sel.source_split, sel.qid)]
    sel["hf_row_mis"] = [int(CI[sp].at[(x, m), "hf_row_mis"]) for sp, x, m in zip(sel.source_split, sel.qid, sel.misleader)]
    sel["applies"] = [CI[sp].at[(x, m), "applies"] for sp, x, m in zip(sel.source_split, sel.qid, sel.misleader)]
    sel["misleading_gold_ref"] = [look(sp, x, "misleading_answers").get(m) for sp, x, m in zip(sel.source_split, sel.qid, sel.misleader)]
    sel["sample_id"] = [f"q{i:04d}" for i in range(len(sel))]
    sel.to_csv(f"{SUB}/selection.csv", index=False)
    os.makedirs(f"{SUB}/images", exist_ok=True)
    recs, n_img = [], 0
    for r in sel.itertuples():
        for rep, row, mis in (("clean", r.hf_row_clean, "none"), ("misleading", r.hf_row_mis, r.misleader)):
            path = f"images/{r.sample_id}_{rep}.png"
            b = img_bytes(ctx[r.source_split]["df"], int(row))
            if b and not a.no_images:
                open(f"{SUB}/{path}", "wb").write(b); n_img += 1
            recs.append(dict(sample_id=r.sample_id, split=r.split, source_split=r.source_split,
                             representation=rep, image=path, hf_row=int(row),
                             qid=r.qid, chart_id=r.chart_id, question=r.question, gold=r.gold,
                             question_class=r.question_class, qgroup=r.qgroup2, chart_type=r.chart_type, misleader=mis,
                             labeled_effective=bool(r.labeled) if rep == "misleading" else None,
                             misleading_gold_ref=r.misleading_gold_ref if rep == "misleading" else None,
                             image_from_own_row=(rep == "clean" or bool(r.labeled)),
                             image_source_qid=ctx[r.source_split]["R"].at[int(row), "qid"]))
    man = pd.DataFrame(recs)
    for name, d in [("all", man), ("poc", man[man.split == "poc"]), ("reserve", man[man.split == "reserve"])]:
        d.to_csv(f"{SUB}/manifest_{name}.csv", index=False)
        d.to_json(f"{SUB}/manifest_{name}.jsonl", orient="records", lines=True)
    S["subset"]["images_written"] = n_img
    S["subset"]["manifest_rows"] = len(man)

    json.dump(S, open(f"{a.out}/summary.json", "w", encoding="utf-8"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    from hf_report_html import build
    build(a.out, S, examples)
    print(json.dumps({k: S[k] for k in ("link", "subset")}, indent=1, default=str))


if __name__ == "__main__":
    main()
