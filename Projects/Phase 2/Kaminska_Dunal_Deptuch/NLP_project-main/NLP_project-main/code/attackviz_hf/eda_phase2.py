"""Phase 2 EDA: every number, table and figure of the report's EDA section and EDA appendix.

    # from code/attackviz_hf, after run_hf.py and annot_merge.py have been run
    python eda_phase2.py --data ../../data --out ../../data/eda_phase2

Reads
    <data>/hf_out_labeled/summary.json, subset/selection.csv     (run_hf.py)
    <data>/annotation_pack/items.jsonl, batch_assignment.csv     (annot_make_pack.py)
    <data>/annotation_results/*.json                             (annotator exports)
    <data>/poc_qa/poc_qa.csv, item_status.csv, summary.json      (annot_merge.py)
    the Hugging Face splits (test + the --fill-splits used by run_hf.py), from the local cache

Writes (upload the whole folder to Overleaf as eda/)
    eda_numbers.tex   \\edadef{key}{value} for every number quoted in the text (used as \\eda{key})
    tab_*.tex         ready-to-\\input tabulars (main text and appendix)
    fig_*.pdf/.png    figures
    eda_numbers.json  the same numbers, machine-readable
    examples.csv      the PoC items used in the examples table

Any part whose inputs are missing is skipped; the report then shows red [TBD] markers there.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib  # noqa: E402
import matplotlib.ticker  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# ------------------------------------------------------------------ constants
M_SHORT = {"3d": "3D", "dual_axis": "dual axis", "inappropriate_use_of_line": "line for categorical",
           "inappropriate_use_of_log_scale": "log scale", "inappropriate_use_of_stacked": "stacked",
           "ineffective_color_scheme": "colour scheme", "inverted_axis": "inverted axis",
           "misrepresentation": "misrepresentation", "inappropriate_axis_range": "axis range",
           "truncated_axis": "truncated axis"}
G_ORDER = ["retrieval", "axis ticks", "min/max", "comparison", "arithmetic", "compound"]
CT_ORDER = ["v_bar", "h_bar", "line"]
CT_NAME = {"v_bar": "vertical bar", "h_bar": "horizontal bar", "line": "line"}
ANS_ORDER = ["numeric", "yes/no", "text"]
APPLY_ORDER = ["yes", "data reduced", "no: asked-about data removed", "no: tick question, axis redrawn"]
QCLASS_GROUP = {"data_retrieval": "retrieval", "min_max": "min/max", "comparison": "comparison",
                "arithmetic": "arithmetic", "compound": "compound"}
REASONS = ["wrong gold answer", "question ambiguous or badly worded", "not really affected by this misleader",
           "can't be answered from the chart", "other"]
REASON_KEY = {"wrong gold answer": "WrongGold", "question ambiguous or badly worded": "Ambiguous",
              "not really affected by this misleader": "NotAffected",
              "can't be answered from the chart": "Unanswerable", "other": "Other"}

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CMAP = LinearSegmentedColormap.from_list("seq", ["#ffffff"] + SEQ)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42})


def ms(m):
    return M_SHORT.get(m, str(m).replace("_", " "))


def split_key(sp):
    sp = str(sp).lower()
    return "val" if sp.startswith("val") else sp


def answer_type(gold):
    g = str(gold).strip()
    if g.lower() in ("yes", "no"):
        return "yes/no"
    try:
        float(g.replace(",", ""))
        return "numeric"
    except ValueError:
        return "text"


def qgroup(question_class, question):
    if isinstance(question, str) and "tick" in question.lower():
        return "axis ticks"
    if question_class is None or (isinstance(question_class, float) and np.isnan(question_class)) or question_class == "":
        return "unknown"
    return QCLASS_GROUP.get(question_class, str(question_class))


def words(s):
    return len(str(s).split())


def tex_escape(s):
    s = str(s)
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(rep.get(ch, ch) for ch in s)


def fmt_int(x):
    return f"{int(x):,}"


def fmt_pct(a, b, d=1):
    return f"{100 * a / b:.{d}f}" if b else "--"


def iqr(x):
    x = np.asarray(list(x), dtype=float)
    if not len(x):
        return "--", "--"
    q1, q3 = np.percentile(x, [25, 75])
    return f"{np.median(x):g}", f"{q1:g}--{q3:g}"


def cohen_kappa(a, b):
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if not len(a):
        return None
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return None if pe == 1 else (po - pe) / (1 - pe)


class Out:
    """Collects numbers (\\edadef) and writes tables / figures."""

    def __init__(self, path):
        self.path, self.num = path, {}
        os.makedirs(path, exist_ok=True)

    def __setitem__(self, k, v):
        if not re.fullmatch(r"[A-Za-z]+", k):
            raise ValueError(f"macro key must be letters only: {k}")
        self.num[k] = v

    def table(self, name, colspec, head, rows, midrules=(), note=None):
        """rows: list of lists (already formatted strings); midrules: row indices before which a \\midrule goes."""
        lines = [rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", " & ".join(head) + r" \\", r"\midrule"]
        for i, r in enumerate(rows):
            if i in midrules:
                lines.append(r"\midrule")
            lines.append(" & ".join(map(str, r)) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        if note:
            lines.append(note)
        open(f"{self.path}/{name}.tex", "w", encoding="utf-8").write("\n".join(lines) + "\n")

    def fig(self, fig, name):
        fig.savefig(f"{self.path}/{name}.pdf")
        fig.savefig(f"{self.path}/{name}.png", dpi=200)
        plt.close(fig)

    def write(self):
        with open(f"{self.path}/eda_numbers.tex", "w", encoding="utf-8") as f:
            f.write("% generated by eda_phase2.py -- do not edit by hand\n")
            for k, v in sorted(self.num.items()):
                f.write(f"\\edadef{{{k}}}{{{v}}}\n")
        json.dump(self.num, open(f"{self.path}/eda_numbers.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def n_pct(n, total):
    return f"{fmt_int(n)} ({fmt_pct(n, total, 0)}\\%)" if total else fmt_int(n)


# ------------------------------------------------------------------ 1. splits
def profile_split(X, O, key):
    R, q, c, v, qm, app = X["R"], X["q"], X["c"], X["v"], X["qm"], X["app"]
    q = q.copy()
    q["answer_type"] = q.gold.map(answer_type)
    qpc = q.groupby("chart_id").size()
    twins = c.groupby("values_fp").chart_id.nunique()
    al = app[app.labeled]
    P = dict(
        rows=len(R), clean_rows=int((R.correct_or_misleading == 0).sum()), mis_rows=int((R.correct_or_misleading == 1).sum()),
        questions=len(q), questions_labelled=int((q.n_misleaders > 0).sum()), charts=len(c), variants=len(v),
        labels=len(qm), misleaders=int(qm.misleader.nunique()),
        charts_single_q=int((qpc == 1).sum()), charts_multi_q=int((qpc > 1).sum()), max_q_per_chart=int(qpc.max()),
        q_per_chart_mean=round(float(qpc.mean()), 2), labels_per_q=round(float(q.n_misleaders.mean()), 2),
        pct_multi_label=round(100 * float((q.n_misleaders > 1).mean()), 1),
        answer={k: int(v_) for k, v_ in q.answer_type.value_counts().items()},
        chart_type={k: int(v_) for k, v_ in q.chart_type.value_counts().items()},
        qgroup={k: int(v_) for k, v_ in q.qgroup2.value_counts().items()},
        labels_by_misleader={k: int(v_) for k, v_ in qm.misleader.value_counts().items()},
        words_median=iqr(q.q_words)[0], words_iqr=iqr(q.q_words)[1],
        twin_groups=int((twins > 1).sum()),
        series_mean=round(float(c.n_series.mean()), 1), cats_mean=round(float(c.n_categories.mean()), 1),
        lab_pairs=len(al), applies={a: int((al.applies == a).sum()) for a in APPLY_ORDER},
        all_pairs=len(app), all_pairs_yes=int((app.applies == "yes").sum()),
    )
    for k, src in [("Rows", "rows"), ("CleanRows", "clean_rows"), ("MisRows", "mis_rows"), ("Questions", "questions"),
                   ("QuestionsLabelled", "questions_labelled"), ("Charts", "charts"), ("Variants", "variants"),
                   ("Labels", "labels"), ("ChartsSingleQ", "charts_single_q"), ("ChartsMultiQ", "charts_multi_q"),
                   ("LabPairs", "lab_pairs")]:
        O[key + k] = fmt_int(P[src])
    O[key + "Misleaders"] = P["misleaders"]
    O[key + "MaxQPerChart"] = P["max_q_per_chart"]
    O[key + "QPerChart"] = f"{P['q_per_chart_mean']:.2f}"
    O[key + "LabelsPerQ"] = f"{P['labels_per_q']:.2f}"
    O[key + "PctMultiLabel"] = f"{P['pct_multi_label']:.0f}\\%"
    O[key + "WordsMedian"], O[key + "WordsIQR"] = P["words_median"], P["words_iqr"]
    O[key + "TwinGroups"] = P["twin_groups"]
    O[key + "SeriesMean"], O[key + "CatsMean"] = P["series_mean"], P["cats_mean"]
    for a in ANS_ORDER:
        n = P["answer"].get(a, 0)
        tag = {"numeric": "Numeric", "yes/no": "Yesno", "text": "Text"}[a]
        O[key + "Ans" + tag] = fmt_int(n)
        O[key + "Ans" + tag + "Pct"] = fmt_pct(n, P["questions"], 0) + "\\%"
    yes = P["applies"]["yes"]
    O[key + "AppliesYes"] = fmt_int(yes)
    O[key + "AppliesYesPct"] = fmt_pct(yes, P["lab_pairs"], 0) + "\\%"
    O[key + "Excluded"] = fmt_int(P["lab_pairs"] - yes)
    O[key + "DataReduced"] = fmt_int(P["applies"]["data reduced"])
    O[key + "NoRemoved"] = fmt_int(P["applies"]["no: asked-about data removed"])
    O[key + "NoTick"] = fmt_int(P["applies"]["no: tick question, axis redrawn"])
    return P


def misleader_group_rates(q, qm):
    """Label rate = labelled (question, misleader) pairs / questions of a chart type on which the misleader occurs."""
    qmg = qm.merge(q[["qid", "qgroup2"]], on="qid")
    M = list(qmg.misleader.value_counts().index)
    G = [g for g in G_ORDER if g in set(q.qgroup2)] + sorted(set(q.qgroup2) - set(G_ORDER))
    cnt = pd.crosstab(qmg.misleader, qmg.qgroup2).reindex(index=M, columns=G, fill_value=0)
    types_for = qmg.groupby("misleader").chart_type.unique()
    den = pd.DataFrame({m: q[q.chart_type.isin(t)].qgroup2.value_counts() for m, t in types_for.items()}).T \
        .reindex(index=M, columns=G).fillna(0)
    rate = cnt / den.replace(0, np.nan) * 100
    overall = cnt.sum(axis=1) / den.sum(axis=1) * 100
    return cnt, den, rate, overall


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../../data")
    ap.add_argument("--run", default="", help="run_hf.py output (default <data>/hf_out_labeled)")
    ap.add_argument("--pack", default="", help="default <data>/annotation_pack")
    ap.add_argument("--exports", default="", help="default <data>/annotation_results")
    ap.add_argument("--qa", default="", help="annot_merge.py output (default <data>/poc_qa)")
    ap.add_argument("--out", default="", help="default <data>/eda_phase2")
    ap.add_argument("--splits", default="", help="HF splits to profile (default: run's split + its --fill-splits)")
    ap.add_argument("--min-cell", type=int, default=20, help="min eligible questions for a rate cell to be quoted")
    ap.add_argument("--no-hf", action="store_true", help="skip the Hugging Face splits (selection + annotation only)")
    ap.add_argument("--load", default="", help=argparse.SUPPRESS)  # testing hook: module:function(split) -> DataFrame
    a = ap.parse_args()
    run = a.run or f"{a.data}/hf_out_labeled"
    pack = a.pack or f"{a.data}/annotation_pack"
    exports = a.exports or f"{a.data}/annotation_results"
    qa = a.qa or f"{a.data}/poc_qa"
    O = Out(a.out or f"{a.data}/eda_phase2")
    J = {}

    S = json.load(open(f"{run}/summary.json", encoding="utf-8")) if os.path.exists(f"{run}/summary.json") else {}
    main_split = S.get("split", "test")
    splits = [x.strip() for x in (a.splits or ",".join([main_split] + [s for s in S.get("fill_splits", "").split(",") if s.strip()])).split(",") if x.strip()]

    # ============ 1. Hugging Face splits ======================================
    X = {}
    if not a.no_hf:
        from run_hf import make_cand, split_tables
        if a.load:
            mod, fn = a.load.split(":")
            loader = getattr(__import__(mod), fn)
        else:
            from run_hf import load_df
            loader = lambda sp: load_df(False, sp)  # noqa: E731
        seen_fp = set()
        for sp in splits:
            print(f"loading {sp} ...")
            X[sp] = split_tables(loader(sp))
            k = split_key(sp)
            J[k] = profile_split(X[sp], O, k)
            # candidate funnel, same rules as run_hf.py (labelled pool, applies == yes, twins removed,
            # charts whose data table appeared in an earlier split excluded)
            q, c, app = X[sp]["q"], X[sp]["c"], X[sp]["app"]
            overlap_prev = int(c.values_fp.isin(seen_fp).sum())
            cand = make_cand(app, q, c, S.get("subset", {}).get("pool", "labeled"),
                             S.get("subset", {}).get("allow_reduced", False), exclude_values_fp=seen_fp)
            seen_fp |= set(c.values_fp)
            J[k]["funnel"] = dict(eligible_pairs=len(cand), eligible_questions=int(cand.qid.nunique()),
                                  eligible_charts=int(cand.chart_id.nunique()), charts_seen_before=overlap_prev)
            O[k + "EligiblePairs"] = fmt_int(len(cand))
            O[k + "EligibleQuestions"] = fmt_int(cand.qid.nunique())
            O[k + "EligibleCharts"] = fmt_int(cand.chart_id.nunique())
            O[k + "ChartsSeenBefore"] = fmt_int(overlap_prev)
            X[sp]["cand"] = cand

        # ---- tables: split overview (appendix) ----------------------------------
        cols = [split_key(s) for s in splits]
        names = {"test": "Test", "val": "Validation", "train": "Train"}
        def row(label, f):
            return [label] + [f(J[k]) for k in cols]
        rows = [
            row("HF rows (clean / misleading)", lambda P: f"{fmt_int(P['rows'])} ({fmt_int(P['clean_rows'])} / {fmt_int(P['mis_rows'])})"),
            row("Questions (= clean rows)", lambda P: fmt_int(P["questions"])),
            row("\\quad with $\\geq$1 effective misleader", lambda P: fmt_int(P["questions_labelled"])),
            row("Clean charts (distinct data tables)", lambda P: fmt_int(P["charts"])),
            row("\\quad with one question / several", lambda P: f"{fmt_int(P['charts_single_q'])} / {fmt_int(P['charts_multi_q'])}"),
            row("\\quad questions per chart (mean, max)", lambda P: f"{P['q_per_chart_mean']:.2f}, {P['max_q_per_chart']}"),
            row("Misleading charts (chart $\\times$ misleader)", lambda P: fmt_int(P["variants"])),
            row("Labels (question $\\times$ effective misleader)", lambda P: fmt_int(P["labels"])),
            row("\\quad per question (mean); $>$1 label", lambda P: f"{P['labels_per_q']:.2f}; {P['pct_multi_label']:.0f}\\%"),
            row("Misleaders", lambda P: str(P["misleaders"])),
            row("Answer type: numeric", lambda P: n_pct(P["answer"].get("numeric", 0), P["questions"])),
            row("\\quad yes/no", lambda P: n_pct(P["answer"].get("yes/no", 0), P["questions"])),
            row("\\quad text", lambda P: n_pct(P["answer"].get("text", 0), P["questions"])),
            row("Chart type: vertical / horizontal bar / line", lambda P: " / ".join(fmt_int(P["chart_type"].get(t, 0)) for t in CT_ORDER)),
            row("Question length, words (median, IQR)", lambda P: f"{P['words_median']} ({P['words_iqr']})"),
            row("Series / categories per chart (mean)", lambda P: f"{P['series_mean']} / {P['cats_mean']}"),
            row("Data tables under two chart types", lambda P: str(P["twin_groups"])),
            row("Labelled pairs: clean answer applies", lambda P: n_pct(P["applies"]["yes"], P["lab_pairs"])),
            row("\\quad data reduced (stacked)", lambda P: n_pct(P["applies"]["data reduced"], P["lab_pairs"])),
            row("\\quad asked-about series removed", lambda P: n_pct(P["applies"]["no: asked-about data removed"], P["lab_pairs"])),
            row("\\quad tick question, axis redrawn", lambda P: n_pct(P["applies"]["no: tick question, axis redrawn"], P["lab_pairs"])),
            row("Charts already seen in an earlier split", lambda P: fmt_int(P["funnel"]["charts_seen_before"])),
            row("Eligible pairs / questions / charts", lambda P: f"{fmt_int(P['funnel']['eligible_pairs'])} / {fmt_int(P['funnel']['eligible_questions'])} / {fmt_int(P['funnel']['eligible_charts'])}"),
        ]
        O.table("tab_splits", "@{}l" + "r" * len(cols) + "@{}", ["\\textbf{Statistic}"] + [f"\\textbf{{{names.get(k, k)}}}" for k in cols],
                rows, midrules=(10, 17, 21))

        # ---- applicability by misleader (test, labelled pairs) ------------------
        T = X[main_split]
        al = T["app"][T["app"].labeled]
        ct = pd.crosstab(al.misleader, al.applies).reindex(columns=APPLY_ORDER, fill_value=0)
        ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).index]
        rows = [[ms(m)] + [fmt_int(x) for x in r] + [fmt_pct(r.iloc[0], r.sum(), 0) + "\\%"] for m, r in ct.iterrows()]
        tot = ct.sum()
        rows.append(["\\textbf{Total}"] + [fmt_int(x) for x in tot] + [fmt_pct(tot.iloc[0], tot.sum(), 0) + "\\%"])
        O.table("tab_applicability", "@{}lrrrrr@{}",
                ["\\textbf{Misleader}", "\\textbf{Applies}", "\\textbf{Data reduced}", "\\textbf{Series removed}",
                 "\\textbf{Tick, axis redrawn}", "\\textbf{Applies (\\%)}"], rows, midrules=(len(rows) - 1,))
        tick_m = al[al.applies.eq("no: tick question, axis redrawn")].misleader.map(ms).value_counts()
        O["testTickMisleaders"] = ", ".join(tick_m.index[:3]) if len(tick_m) else "--"

        # ---- question statistics by group (test) --------------------------------
        q = T["q"].copy()
        q["answer_type"] = q.gold.map(answer_type)
        G = [g for g in G_ORDER if g in set(q.qgroup2)]
        rows = []
        for g in G:
            d = q[q.qgroup2 == g]
            med, rng = iqr(d.q_words)
            rows.append([g, fmt_int(len(d)), f"{med} ({rng})", f"{d.n_misleaders.mean():.2f}",
                         fmt_pct((d.n_misleaders > 1).sum(), len(d), 0) + "\\%"]
                        + [fmt_pct((d.answer_type == t).sum(), len(d), 0) + "\\%" for t in ANS_ORDER])
        O.table("tab_qgroups", "@{}lrrrrrrr@{}",
                ["\\textbf{Group}", "\\textbf{Questions}", "\\textbf{Words, median (IQR)}", "\\textbf{Labels/q}",
                 "\\textbf{$>$1 label}", "\\textbf{Numeric}", "\\textbf{Yes/no}", "\\textbf{Text}"], rows)
        O["testTickQ"] = fmt_int((q.qgroup2 == "axis ticks").sum())
        O["testRetrievalClass"] = fmt_int((q.question_class == "data_retrieval").sum())
        O["testQClasses"] = q.question_class.nunique()

        # ---- misleader x question group: label rates (test) ---------------------
        cnt, den, rate, overall = misleader_group_rates(q, T["qm"])
        J["rates"] = dict(count=cnt.to_dict("index"), denominator=den.to_dict("index"),
                          rate=rate.round(1).to_dict("index"), overall=overall.round(1).to_dict())
        ok = rate.where(den >= a.min_cell)
        st = ok.stack().dropna()
        if len(st):
            (m_hi, g_hi), (m_lo, g_lo) = st.idxmax(), st.idxmin()
            O["rateMax"], O["rateMaxCell"] = f"{st.max():.0f}\\%", f"{ms(m_hi)} $\\times$ {g_hi}"
            O["rateMin"], O["rateMinCell"] = f"{st.min():.0f}\\%", f"{ms(m_lo)} $\\times$ {g_lo}"
            spread = (ok.max(axis=1) - ok.min(axis=1)).dropna()
            ms_ = spread.idxmax()
            O["rateSpreadMis"], O["rateSpreadPP"] = ms(ms_), f"{spread.max():.0f}"
            O["rateSpreadHi"] = f"{ok.loc[ms_].max():.0f}\\%~({ok.loc[ms_].idxmax()})"
            O["rateSpreadLo"] = f"{ok.loc[ms_].min():.0f}\\%~({ok.loc[ms_].idxmin()})"
            O["rateMedianSpread"] = f"{spread.median():.0f}"
            gm = ok.mean(axis=0).dropna()
            O["rateGroupHi"], O["rateGroupLo"] = gm.idxmax(), gm.idxmin()
        ov = overall.sort_values(ascending=False)
        O["rateOverallHi"] = f"{ms(ov.index[0])} ({ov.iloc[0]:.0f}\\%)"
        O["rateOverallLo"] = f"{ms(ov.index[-1])} ({ov.iloc[-1]:.0f}\\%)"
        O["rateMinCellN"] = a.min_cell

        # figure: label rate heatmap
        R_ = rate.copy()
        R_.index = [ms(m) for m in R_.index]
        fig, ax = plt.subplots(figsize=(3.25, 0.215 * len(R_) + 0.9))
        vals = R_.values.astype(float)
        ax.imshow(np.ma.masked_invalid(vals), cmap=CMAP, aspect="auto", vmin=0, vmax=max(1, np.nanmax(vals)))
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                v_, d_ = vals[i, j], den.values[i, j]
                if np.isnan(v_):
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, facecolor="#f2f2f2", edgecolor="white", hatch="////", lw=0))
                    continue
                txt = f"{v_:.0f}" if d_ >= a.min_cell else f"({v_:.0f})"
                ax.text(j, i, txt, ha="center", va="center", fontsize=6.5,
                        color="white" if v_ > 0.55 * np.nanmax(vals) else INK)
        ax.set_xticks(range(len(R_.columns)), R_.columns, rotation=35, ha="right")
        ax.set_yticks(range(len(R_.index)), R_.index)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        O.fig(fig, "fig_label_rate")

        # ---- label counts misleader x group + chart type (appendix) -----------
        ct_abbr = {"v_bar": "V", "h_bar": "H", "line": "L"}
        types_of = T["qm"].groupby("misleader").chart_type.unique()
        rows = [[ms(m)] + [fmt_int(x) for x in r] + [fmt_int(r.sum()), ", ".join(ct_abbr.get(t, t) for t in sorted(types_of[m], key=lambda t: CT_ORDER.index(t) if t in CT_ORDER else 9))]
                for m, r in cnt.iterrows()]
        rows.append(["\\textbf{Total}"] + [fmt_int(x) for x in cnt.sum()] + [fmt_int(cnt.values.sum()), ""])
        O.table("tab_label_counts", "@{}l" + "r" * (cnt.shape[1] + 1) + "l@{}",
                ["\\textbf{Misleader}"] + [f"\\textbf{{{g}}}" for g in cnt.columns] + ["\\textbf{All}", "\\textbf{Charts}"],
                rows, midrules=(len(rows) - 1,))

    # ============ 2. selection (1000 + PoC) ====================================
    sel_path = f"{run}/subset/selection.csv"
    SEL = None
    if os.path.exists(sel_path):
        SEL = pd.read_csv(sel_path, dtype={"gold": str, "question": str})
        SEL["qgroup2"] = [qgroup(c_, q_) if pd.isna(g) else g for g, c_, q_ in zip(SEL.get("qgroup2", [np.nan] * len(SEL)), SEL.question_class, SEL.question)]
        SEL["answer_type"] = SEL.gold.map(answer_type)
        SEL["words"] = SEL.question.map(words)
        poc = SEL[SEL.split == "poc"]
        O["selN"], O["selPoc"], O["selReserve"] = fmt_int(SEL.qid.nunique()), fmt_int(poc.qid.nunique()), fmt_int((SEL.split == "reserve").sum())
        O["selCharts"] = fmt_int(SEL.chart_id.nunique())
        bysrc = SEL.drop_duplicates("qid").source_split.map(split_key).value_counts()
        for k in ("test", "val", "train"):
            O["selFrom" + k.capitalize()] = fmt_int(bysrc.get(k, 0))
        O["selRounds"] = int(SEL["round"].max()) if "round" in SEL else 1
        pm = SEL.misleader.value_counts()
        O["selPerMisMin"], O["selPerMisMax"] = int(pm.min()), int(pm.max())
        pp = poc.misleader.value_counts()
        O["pocPerMisMin"], O["pocPerMisMax"] = int(pp.min()), int(pp.max())
        O["selMisleaders"] = SEL.misleader.nunique()
        O["pocOverlapCharts"] = len(set(poc.chart_id) & set(SEL[SEL.split == "reserve"].chart_id))
        J["selection"] = dict(by_source=bysrc.to_dict(), per_misleader=pm.to_dict(), poc_per_misleader=pp.to_dict())

    # ============ 3. PoC annotation ============================================
    items = {}
    if os.path.exists(f"{pack}/items.jsonl"):
        for line in open(f"{pack}/items.jsonl", encoding="utf-8"):
            it = json.loads(line)
            items[it["sample_id"]] = it
    EX = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(f"{exports}/*.json"))]
    FINAL = pd.read_csv(f"{qa}/poc_qa.csv", dtype={"answer": str, "misleading_answer_ref": str, "question": str},
                        keep_default_na=False) if os.path.exists(f"{qa}/poc_qa.csv") else None
    ST = pd.read_csv(f"{qa}/item_status.csv") if os.path.exists(f"{qa}/item_status.csv") else None
    QS = json.load(open(f"{qa}/summary.json", encoding="utf-8")) if os.path.exists(f"{qa}/summary.json") else {}

    if items and EX:
        O["annItems"] = len(items)
        whos = [ex.get("annotator") or f"export {i + 1}" for i, ex in enumerate(EX)]
        O["annAnnotators"] = len(set(whos))
        O["annBatchSizes"] = " / ".join(str(len(ex["items"])) for ex in EX)
        seen = {}
        for who, ex in zip(whos, EX):
            for sid in ex["items"]:
                seen.setdefault(sid, set()).add(who)
        overlap = sorted(s for s, w in seen.items() if len(w) > 1)
        O["annOverlap"] = len(overlap)
        O["annDone"] = sum(bool(st.get("done")) for ex in EX for st in ex["items"].values())
        # flags per (item, AttackViz question, annotator)
        prim = {(sid, k["qid"]): bool(k.get("primary")) for sid, it in items.items() for k in it["known_affected"]}
        n_aff = len(prim)
        n_other = sum(not p for p in prim.values())
        O["annAffTotal"], O["annAffOther"] = n_aff, n_other
        F = []
        for who, ex in zip(whos, EX):
            for sid, st in ex["items"].items():
                for qid, fl in (st.get("flags") or {}).items():
                    if fl.get("flag") and (sid, qid) in prim:
                        F.append(dict(sample_id=sid, qid=qid, annotator=who, reason=fl.get("reason") or "other",
                                      primary=prim[(sid, qid)], misleader=items[sid]["misleader"]))
        F = pd.DataFrame(F, columns=["sample_id", "qid", "annotator", "reason", "primary", "misleader"])
        fq = F.drop_duplicates(["sample_id", "qid"])
        O["annFlaggedQ"] = len(fq)
        O["annFlaggedMain"] = int(fq.primary.sum())
        O["annFlaggedMainPct"] = fmt_pct(fq.primary.sum(), len(items), 0) + "\\%"
        O["annFlaggedOther"] = int((~fq.primary.astype(bool)).sum())
        O["annFlaggedOtherPct"] = fmt_pct((~fq.primary.astype(bool)).sum(), n_other, 0) + "\\%" if n_other else "--"
        O["annFlaggedAllPct"] = fmt_pct(len(fq), n_aff, 0) + "\\%"
        # reasons: counted per flag (one per annotator and question), as in annot_merge.py's report
        P_ = F.primary.astype(bool)
        O["annFlags"] = len(F)
        for r in REASONS:
            O["annReason" + REASON_KEY[r]] = int((F.reason == r).sum())
            O["annReasonMain" + REASON_KEY[r]] = int(((F.reason == r) & P_).sum())
        top = F.reason.value_counts()
        O["annTopReason"] = tex_escape(top.index[0]) if len(top) else "--"
        O["annTopReasonN"] = int(top.iloc[0]) if len(top) else 0
        rows = [[tex_escape(r), int(((F.reason == r) & P_).sum()), int(((F.reason == r) & ~P_).sum()), int((F.reason == r).sum())]
                for r in REASONS]
        rows.append(["\\textbf{Flags}", int(P_.sum()), int((~P_).sum()), len(F)])
        rows.append(["\\textbf{Flagged questions}", int(fq.primary.astype(bool).sum()), int((~fq.primary.astype(bool)).sum()), len(fq)])
        rows.append(["\\quad of AttackViz questions shown", len(items), n_other, n_aff])
        O.table("tab_flags", "@{}lrrr@{}", ["\\textbf{Reason}", "\\textbf{Main}", "\\textbf{Other}", "\\textbf{All}"],
                rows, midrules=(len(REASONS),))
        # agreement on overlap items: per (item, AttackViz question), flagged or not, per annotator pair
        kap, agree, npairs = [], [], 0
        if overlap:
            flagset = set(zip(F.sample_id, F.qid, F.annotator))
            names_ = sorted(set(whos))
            for i in range(len(names_)):
                for j in range(i + 1, len(names_)):
                    a_, b_ = [], []
                    for sid in overlap:
                        if {names_[i], names_[j]} <= seen[sid]:
                            for k in items[sid]["known_affected"]:
                                a_.append((sid, k["qid"], names_[i]) in flagset)
                                b_.append((sid, k["qid"], names_[j]) in flagset)
                    if a_:
                        npairs += len(a_)
                        agree.append(np.mean(np.array(a_) == np.array(b_)))
                        kk = cohen_kappa(a_, b_)
                        if kk is not None:
                            kap.append(kk)
        O["annFlagAgree"] = f"{100 * np.mean(agree):.0f}\\%" if agree else "--"
        O["annFlagKappa"] = f"{np.mean(kap):.2f}" if kap else "--"
        O["annFlagPairs"] = npairs
        O["annAnswerConflicts"] = QS.get("answer_conflicts", "--")
        # per misleader: main question flagged
        fm = fq[fq.primary.astype(bool)].misleader.value_counts()
        J["flags"] = dict(main_by_misleader=fm.to_dict(), by_reason=F.reason.value_counts().to_dict())

    if ST is not None:
        ST["main_flagged"] = ST.main_flagged.astype(str).str.lower().eq("true")
        reason = ST.reason.fillna("")
        no_irr = reason.str.contains("no accepted irrelevant")
        O["annNoIrr"] = int(no_irr.sum())
        O["annNoIrrUnsure"] = int(reason.str.contains("only 'unsure'").sum())
        O["annMainFlaggedItems"] = int(ST.main_flagged.sum())
        O["annBoth"] = int((ST.main_flagged & no_irr).sum())
        kept = ST.kept.astype(str).str.lower().eq("true")
        O["annFinal"] = int(kept.sum())
        O["annDropped"] = int((~kept).sum())
        nf = int(kept.sum())
        O["annFinalInstances"] = 2 * nf
        O["callsMZero"] = fmt_int(2 * nf)          # one call per chart (misleading + clean), question-independent
        O["callsPerModel"] = fmt_int(4 * nf)       # 2 questions x 2 charts
        O["callsCommittee"] = fmt_int(12 * nf)     # 3 models x 4, = judge calls per committee run

    if FINAL is not None and len(FINAL):
        D = FINAL.copy()
        D["qgroup2"] = [qgroup(c_, q_) for c_, q_ in zip(D.question_class, D.question)]
        D["answer_type"] = D.answer.map(answer_type)
        D["words"] = D.question.map(words)
        rel, irr = D[D.label == "affected"], D[D.label == "unaffected"]
        O["finalItems"] = D.sample_id.nunique()
        for tag, d in (("rel", rel), ("irr", irr)):
            O[tag + "N"] = len(d)
            O[tag + "WordsMedian"], O[tag + "WordsIQR"] = iqr(d.words)
            O[tag + "WordsMean"] = f"{d.words.mean():.1f}"
            for t in ANS_ORDER:
                O[tag + "Ans" + {"numeric": "Numeric", "yes/no": "Yesno", "text": "Text"}[t] + "Pct"] = fmt_pct((d.answer_type == t).sum(), len(d), 0) + "\\%"
        # permutation test on the difference in mean length
        rng = np.random.default_rng(0)
        x, y = rel.words.values.astype(float), irr.words.values.astype(float)
        obs = y.mean() - x.mean()
        pool_ = np.concatenate([x, y])
        perm = np.array([(lambda p: p[len(x):].mean() - p[:len(x)].mean())(rng.permutation(pool_)) for _ in range(10000)])
        pval = (np.abs(perm) >= abs(obs) - 1e-12).mean()
        O["lenDiff"] = f"{obs:+.1f}"
        O["lenP"] = "$p<0.001$" if pval < 0.001 else f"$p={pval:.3f}$"
        O["lenDirection"] = "longer than" if obs > 0.5 else ("shorter than" if obs < -0.5 else "about as long as")
        # class match: irrelevant question in the same group as its item's relevant question
        rg = rel.set_index("sample_id").qgroup2
        match = [rg.get(s) == g for s, g in zip(irr.sample_id, irr.qgroup2)]
        O["classMatchPct"] = fmt_pct(sum(match), len(match), 0) + "\\%"
        O["irrStructural"] = int(irr.question.str.lower().str.contains(r"how many (?:legend|bars|categories|lines)|title|legend").sum())
        orig = irr.origin.value_counts()
        O["irrFromAnnotator"] = int(orig.get("annotator", 0))
        O["irrFromDataset"] = int(orig.get("attackviz-unlabelled+annotator", 0))
        O["irrFromLLM"] = int(orig.get("llm+annotator", 0))
        J["final"] = dict(rel_groups=rel.qgroup2.value_counts().to_dict(), irr_groups=irr.qgroup2.value_counts().to_dict(),
                          irr_origin=orig.to_dict(), length_perm_p=float(pval))

        # table: relevant vs irrelevant (main text)
        Gs = [g for g in G_ORDER if g in set(D.qgroup2)] + sorted(set(D.qgroup2) - set(G_ORDER))
        rows = [["Questions", fmt_int(len(rel)), fmt_int(len(irr))]]
        rows += [[f"\\quad {g}", n_pct((rel.qgroup2 == g).sum(), len(rel)), n_pct((irr.qgroup2 == g).sum(), len(irr))] for g in Gs]
        rows += [[f"Answer: {t}" if i == 0 else f"\\quad {t}", n_pct((rel.answer_type == t).sum(), len(rel)),
                  n_pct((irr.answer_type == t).sum(), len(irr))] for i, t in enumerate(ANS_ORDER)]
        rows += [["Words, median (IQR)", f"{iqr(rel.words)[0]} ({iqr(rel.words)[1]})", f"{iqr(irr.words)[0]} ({iqr(irr.words)[1]})"]]
        O.table("tab_rel_irr", "@{}lrr@{}", ["", "\\textbf{Relevant}", "\\textbf{Irrelevant}"], rows,
                midrules=(1 + len(Gs), 1 + len(Gs) + 3))

        # figure: length distribution relevant vs irrelevant (appendix)
        fig, ax = plt.subplots(figsize=(3.25, 1.6))
        lo, hi = int(min(x.min(), y.min())), int(max(x.max(), y.max()))
        bins = np.arange(lo, hi + 2)
        cx, _ = np.histogram(x, bins=bins)
        cy, _ = np.histogram(y, bins=bins)
        w = 0.4
        ax.bar(bins[:-1] - w / 2, cx, width=w, color=BLUE, label="relevant (AttackViz)")
        ax.bar(bins[:-1] + w / 2, cy, width=w, color=ORANGE, label="irrelevant (annotators)")
        ax.set_xlabel("words per question")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_ylabel("questions")
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.legend(loc="upper right", fontsize=7)
        O.fig(fig, "fig_lengths")

        # crosstab relevant group x irrelevant group (appendix)
        pair = pd.DataFrame(dict(rel=[rg.get(s) for s in irr.sample_id], irr=irr.qgroup2.values))
        xt = pd.crosstab(pair.rel, pair.irr).reindex(index=[g for g in Gs if g in set(pair.rel)], columns=[g for g in Gs if g in set(pair.irr)], fill_value=0)
        O.table("tab_class_pairs", "@{}l" + "r" * xt.shape[1] + "@{}",
                ["\\textbf{Relevant $\\downarrow$ / irrelevant $\\rightarrow$}"] + [f"\\textbf{{{g}}}" for g in xt.columns],
                [[g] + [str(v_) for v_ in r] for g, r in xt.iterrows()])

        # examples: one final item per misleader (first in selection order)
        ex_rows = []
        order = {s: i for i, s in enumerate(sorted(D.sample_id.unique()))}
        for m, d in sorted(D.groupby("misleader"), key=lambda t: ms(t[0])):
            sid = min(d.sample_id, key=order.get)
            r_ = d[(d.sample_id == sid) & (d.label == "affected")].iloc[0]
            i_ = d[(d.sample_id == sid) & (d.label == "unaffected")].iloc[0]
            ex_rows.append(dict(misleader=ms(m), sample_id=sid, relevant=r_.question, relevant_gold=r_.answer,
                                misleading_answer=r_.get("misleading_answer_ref", ""), irrelevant=i_.question, irrelevant_answer=i_.answer))
        E = pd.DataFrame(ex_rows)
        E.to_csv(f"{O.path}/examples.csv", index=False, encoding="utf-8")
        rows = [[tex_escape(e.misleader), f"{tex_escape(e.relevant)} \\emph{{({tex_escape(e.relevant_gold)}"
                 + (f"; {tex_escape(e.misleading_answer)}" if str(e.misleading_answer) not in ("", "nan", "None") else "") + ")}",
                 f"{tex_escape(e.irrelevant)} \\emph{{({tex_escape(e.irrelevant_answer)})}}"] for e in E.itertuples()]
        lines = [r"\setlength{\LTcapwidth}{\linewidth}", r"\begin{longtable}{@{}p{0.13\linewidth}p{0.42\linewidth}p{0.40\linewidth}@{}}",
                 r"\caption{One final PoC item per misleader: the relevant (AttackViz) question with its gold answer and the misleading answer recorded in AttackViz, and the annotators' irrelevant question with its answer.}\label{tab:eda-examples}\\",
                 r"\toprule", r"\textbf{Misleader} & \textbf{Relevant question (gold; misleading answer)} & \textbf{Irrelevant question (answer)} \\", r"\midrule",
                 r"\endfirsthead", r"\toprule", r"\textbf{Misleader} & \textbf{Relevant question (gold; misleading answer)} & \textbf{Irrelevant question (answer)} \\", r"\midrule", r"\endhead",
                 r"\bottomrule", r"\endlastfoot"]
        lines += [" & ".join(r) + r" \\ \addlinespace[2pt]" for r in rows]
        lines.append(r"\end{longtable}")
        open(f"{O.path}/tab_examples.tex", "w", encoding="utf-8").write("\n".join(lines) + "\n")

    # ============ 4. composition across stages (main text) ======================
    stages = []
    if X:
        T = X[main_split]
        al = T["app"][T["app"].labeled].merge(T["q"][["qid", "chart_type", "question", "gold"]], on="qid")
        stages.append(("Test, labelled pairs", al.misleader, al.qgroup2, al.chart_type, al.gold.map(answer_type)))
        cd = T["cand"].merge(T["q"][["qid", "gold"]], on="qid")
        stages.append(("Test, eligible pairs", cd.misleader, cd.qgroup2, cd.chart_type, cd.gold.map(answer_type)))
    if SEL is not None:
        stages.append((f"Selected ({SEL.qid.nunique():,})", SEL.misleader, SEL.qgroup2, SEL.chart_type, SEL.answer_type))
        p = SEL[SEL.split == "poc"]
        stages.append(("PoC", p.misleader, p.qgroup2, p.chart_type, p.answer_type))
    if FINAL is not None and len(FINAL):
        r_ = D[D.label == "affected"]
        stages.append(("PoC final", r_.misleader, r_.qgroup2, r_.chart_type, r_.answer_type))
    if stages:
        Ms = list(pd.concat([s[1] for s in stages]).value_counts().index)
        Gs = [g for g in G_ORDER if any((s[2] == g).any() for s in stages)]
        rows = [["\\textbf{Items}"] + [f"\\textbf{{{fmt_int(len(s[1]))}}}" for s in stages]]
        rows += [[ms(m)] + [n_pct((s[1] == m).sum(), len(s[1])) for s in stages] for m in Ms]
        rows += [[g] + [n_pct((s[2] == g).sum(), len(s[2])) for s in stages] for g in Gs]
        O.table("tab_composition", "@{}l" + "r" * len(stages) + "@{}",
                [""] + [f"\\textbf{{{s[0]}}}" for s in stages], rows,
                midrules=(1, 1 + len(Ms)))
        rows = [[CT_NAME[t]] + [n_pct((s[3] == t).sum(), len(s[3])) for s in stages] for t in CT_ORDER]
        rows += [[f"answer: {t}"] + [n_pct((s[4] == t).sum(), len(s[4])) for s in stages] for t in ANS_ORDER]
        O.table("tab_composition_extra", "@{}l" + "r" * len(stages) + "@{}",
                [""] + [f"\\textbf{{{s[0]}}}" for s in stages], rows, midrules=(3,))
        J["stages"] = [s[0] for s in stages]
        if len(stages) >= 2 and X:
            # how uneven is the natural distribution vs the selection: max/min misleader share
            nat = stages[1][1].value_counts()
            O["natMisMax"] = f"{ms(nat.index[0])} ({fmt_pct(nat.iloc[0], nat.sum(), 0)}\\%)"
            O["natMisMin"] = f"{ms(nat.index[-1])} ({fmt_pct(nat.iloc[-1], nat.sum(), 0)}\\%)"

    O.write()
    json.dump(J, open(f"{O.path}/eda_details.json", "w", encoding="utf-8"), indent=1, default=str, ensure_ascii=False)
    print(f"{len(O.num)} numbers, tables and figures written to {O.path}/")
    for k in sorted(O.num):
        print(f"  {k} = {O.num[k]}")


if __name__ == "__main__":
    main()
