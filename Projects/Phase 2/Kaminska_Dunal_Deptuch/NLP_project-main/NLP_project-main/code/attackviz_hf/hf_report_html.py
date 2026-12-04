"""Builds report.html for run_hf.py. All text is generated from summary.json."""
import base64
import html
import os

CSS = """<style>
/* VOICE: analyst's working report, findings first, calm and exact
   IDEA: a planning-office review sheet: ruled tables carry the argument, verdicts in the margin
   PICTURE: the applicability chart and the misleader x question heatmap
   COLOUR and TYPE: stone ground, white panels, black ink, brick accent for warnings; Schibsted Grotesk
   LAYOUT: one column up to 1100px, sticky section links, figures on white panels in both themes */
:root{color-scheme:light dark;--bg:light-dark(#e7e4df,#171513);--panel:light-dark(#ffffff,#221f1c);--ink:light-dark(#141414,#ece8e2);--ink2:light-dark(#555049,#a8a199);--rule:light-dark(#cfcac2,#3a3530);--brick:light-dark(#c8371e,#ec6a4f);--ok:light-dark(#1f6b3a,#6fcf8f)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "Schibsted Grotesk",system-ui,sans-serif;overflow-x:clip}
.wrap{max-width:1100px;margin:0 auto;padding:0 max(4vw,16px)}
header{padding:clamp(28px,4vw,56px) 0 20px}
h1{font-size:clamp(28px,4vw,44px);line-height:1.08;margin:0 0 14px;text-wrap:balance}
h2{font-size:24px;line-height:1.15;margin:0 0 10px;text-wrap:balance}h3{font-size:17px;margin:22px 0 6px}
p,li{max-width:72ch}.lede{font-size:18px;color:var(--ink2)}
nav.scroll{display:flex;gap:18px;overflow-x:auto;padding:12px 0;border-block:1px solid var(--rule);white-space:nowrap}
nav a{color:var(--ink);text-decoration:none;font-weight:600;font-size:14px;flex:none}nav a:hover{color:var(--brick)}
@media(min-width:900px){nav.scroll{position:sticky;top:0;background:var(--bg);z-index:2}}
section{padding:34px 0 10px;border-bottom:1px solid var(--rule)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:1px;background:var(--rule);border:1px solid var(--rule);margin:18px 0}
.kpis div{background:var(--panel);padding:14px 16px}.kpis b{display:block;font-size:28px;line-height:1.1;font-variant-numeric:tabular-nums}.kpis span{font-size:13px;color:var(--ink2)}
.fig{background:#fff;border:1px solid var(--rule);padding:12px;margin:16px 0;overflow-x:auto}.fig img{display:block;width:100%;min-width:640px;height:auto}
.cap{font-size:13px;color:var(--ink2);margin:-8px 0 16px}
table{border-collapse:collapse;width:100%;background:var(--panel);font-size:14px;font-variant-numeric:tabular-nums;margin:8px 0 16px}
th,td{padding:8px 10px;border-bottom:1px solid var(--rule);text-align:left;vertical-align:top}th{font-weight:600;border-bottom:2px solid var(--ink)}
td.n,th.n{text-align:right;white-space:nowrap}tr.rec td{background:light-dark(#f6efe4,#2c2620);font-weight:600}
.scroll{overflow-x:auto}
.verdict{border-left:4px solid var(--brick);background:var(--panel);padding:12px 16px;margin:16px 0}.verdict.ok{border-color:var(--ok)}.verdict>b:first-child{display:block;margin-bottom:2px}
.warn{background:var(--brick);color:#fff;padding:10px 14px;font-weight:600;margin:12px 0}
.ex{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:16px;margin:16px 0}
.ex figure{margin:0;background:var(--panel);border:1px solid var(--rule);padding:12px}.ex .pair{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.ex img{width:100%;height:auto;background:#fff;border:1px solid var(--rule)}.ex figcaption{font-size:13px;margin-top:8px}
code{font-size:14px;background:light-dark(#efece7,#2a2622);padding:1px 4px;border-radius:3px;overflow-wrap:anywhere}
pre{overflow-x:auto;background:var(--panel);border:1px solid var(--rule);padding:12px;font-size:13px}
footer{padding:28px 0 48px;font-size:13px;color:var(--ink2)}html{scroll-padding-top:60px}
@media(max-width:600px){table{font-size:13px}.stack thead{display:none}.stack tr{display:grid;padding-block:10px}.stack td{display:flow-root;border:0;padding:3px 0;padding-inline-start:8em;text-align:start}.stack td::before{content:attr(data-l);float:inline-start;width:7.5em;margin-inline-start:-8em;white-space:normal;color:var(--ink2)}.stack td:empty{display:none}}
</style><script>new MutationObserver(()=>{for(const c of document.querySelectorAll('.stack td:not([data-l])')){let i=0,p=c;while(p=p.previousElementSibling)i+=p.colSpan;c.dataset.l=c.closest('table').rows[0].cells[i]?.textContent||''}}).observe(document,{childList:true,subtree:true})</script>"""

e = lambda x: html.escape(str(x))
n = lambda x: f"{int(x):,}"
pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "–"


def table(head, rows, num_from=1, rec=None):
    h = "".join(f"<th{' class=n' if i >= num_from else ''}>{e(x)}</th>" for i, x in enumerate(head))
    body = ""
    for j, r in enumerate(rows):
        cls = " class=rec" if rec and rec(j, r) else ""
        body += f"<tr{cls}>" + "".join(f"<td{' class=n' if i >= num_from else ''}>{e(x)}</td>" for i, x in enumerate(r)) + "</tr>"
    return f'<div class="scroll"><table class="stack"><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table></div>'


def build(out, S, examples):
    fig = lambda name, alt: (f'<div class="fig"><img alt="{e(alt)}" src="data:image/png;base64,'
                             + base64.b64encode(open(f"{out}/figures/{name}.png", "rb").read()).decode() + '"></div>')
    L, A, D, Q, SUB = S["link"], S["apply"], S["dist"], S["qall"], S["subset"]
    lab = A["labeled"]; nl = A["n_labeled"]
    not_ok = nl - lab.get("yes", 0)
    no_strict = lab.get("no: asked-about data removed", 0) + lab.get("no: tick question, axis redrawn", 0)

    title = (f"{pct(L['charts_multi_q'], L['charts'])} of clean charts carry several questions, and the clean "
             f"answer doesn't carry over for {pct(not_ok, nl)} of labelled misleading pairs")
    mock = ('<div class="warn">Test run on mock data rebuilt from the GitHub JSONs (no images). '
            'Re-run without --mock for the Hugging Face numbers.</div>') if S["mock"] else ""

    s1 = f"""<section id="linkage"><h2>1 · Clean and misleading rows map back to one question and one clean chart</h2>
<p>The Hugging Face split has one row per representation and no ID column. Rows come in blocks: a clean row
(<code>correct_or_misleading = 0</code>, <code>misleader = "none"</code>), then one row for each misleader that
was effective on that question. The pipeline:</p>
<ul><li><b>Block → question.</b> A new block starts at every clean row. The script checks that each block has one
clean row and a single question text, gold and chart type, and stops if not. All {n(L['questions'])} blocks passed.</li>
<li><b>Question → clean chart.</b> Each row's <code>annotations</code> holds its own chart spec. Questions whose clean
specs contain the same data table share a chart. This gives {n(L['charts'])} clean charts
(<code>chart_id = chart_type/data hash</code>).</li>
<li><b>Misleading version = (chart, misleader).</b> There are {n(L['variants'])} of them. Rows of the same chart and
misleader carry the same spec in every case ({L['inconsistent_specs']} inconsistent). So a misleading image can be
reused for a sibling question on the same chart. {n(L['variants_shared'])} of {n(L['variants_labeled'])} versions are
labelled effective for more than one question.</li>
<li>{L['twin_groups']} data table{'s' if L['twin_groups'] != 1 else ''} appear{'s' if L['twin_groups'] == 1 else ''} under two chart types. The selection keeps one copy.</li></ul>
<div class="verdict"><b>Not one question per clean chart</b>{n(L['charts_single_q'])} of {n(L['charts'])} charts have a single
question. {n(L['charts_multi_q'])} have 2–{L['max_q_per_chart']}, holding {n(L['q_sharing_chart'])} questions between them.
The question and gold in a block are identical on the clean and misleading rows. Misleading rows add
<code>misleading_gold</code>, the wrong answer the reference models gave.</div>
{fig('01_per_chart', 'Questions and misleading versions per clean chart')}</section>"""

    rows = [[m] + [n(d.get(k, 0)) for k in ["yes", "data reduced", "no: asked-about data removed", "no: tick question, axis redrawn"]]
            for m, d in A["by_misleader"].items()]
    ex_html = ""
    if examples:
        ex_html = '<div class="ex">' + "".join(
            f'<figure><div class="pair"><img alt="clean chart" src="data:image/png;base64,{x["clean"]}">'
            f'<img alt="misleading chart" src="data:image/png;base64,{x["mis"]}"></div><figcaption><b>{e(x["cat"])}</b> · '
            f'{e(x["misleader"])}<br>{e(x["question"])}<br>gold {e(x["gold"])} · misleading answer {e(x["mgold"])}</figcaption></figure>'
            for x in examples) + "</div>"
    s2 = f"""<section id="applies"><h2>2 · The clean question applies to the misleading chart, with exceptions</h2>
<p>By design, the misleading chart encodes the same data, so the clean question and gold should hold. The
pipeline checks this for every (question, misleading version) pair and assigns one of four values:</p>
<ul><li><b>yes</b>: same data values, and the question doesn't depend on something the misleader legitimately changed.</li>
<li><b>data reduced</b>: the misleading chart holds fewer values (stacked bars keep only the first series), but the question doesn't name a removed series.</li>
<li><b>no: asked-about data removed</b>: the question names a series that is not in the misleading chart.</li>
<li><b>no: tick question, axis redrawn</b>: a "difference between consecutive major ticks" question on a chart whose
value axis spec changed (range, scale, secondary axis). The misleading chart really has different ticks, so its
answer is not an error.</li></ul>
{fig('02_applicability', 'Applicability of the clean question per misleader, labelled pairs')}
{table(['Misleader', 'yes', 'data reduced', 'no: data removed', 'no: tick, axis redrawn'], rows)}
<div class="verdict"><b>{n(lab.get('yes', 0))} of {n(nl)} labelled pairs ({pct(lab.get('yes', 0), nl)}) are clean comparisons</b>
{n(no_strict)} labelled "effective" pairs ({pct(no_strict, nl)}) measure something other than being misled.
The question is either unanswerable on the misleading chart, or the clean gold is wrong there. Another
{n(lab.get('data reduced', 0))} use a reduced data table. The selection only uses <b>yes</b> pairs by default
(<code>--allow-reduced</code> adds "data reduced"). Across all {n(A['n_all'])} possible pairs, including
unlabelled ones, {n(A['all'].get('yes', 0))} are "yes".</div>
{ex_html}</section>"""

    cm = "; ".join(f"{m}: {', '.join(t)}" for m, t in L["chart_types_per_misleader"].items())
    s3 = f"""<section id="dist"><h2>3 · Distributions</h2>
{fig('03_distributions', 'Questions by chart type and question group; labels per misleader')}
<p class="cap">Axis-tick questions ({n(D['tick_q'])}) are split out of the PlotQA class <code>data_retrieval</code>
({n(D['dr_q'])} questions). They ask about axis ticks, not the data.</p>
{fig('04_heat_chart', 'Chart type by question group and chart type by misleader')}
<p class="cap">Misleaders occur only on some chart types. {e(cm)}. Misleader and chart type are partly confounded, so
the selection also balances chart type.</p></section>"""

    qrows = [[r["qgroup2"], n(r["n"]), r["words_mean"], f"{r['words_median']:.0f}", f"{r['words_min']}–{r['words_max']}",
              f"{r['chars_mean']:.0f}", r["labels_per_q"], f"{r['pct_multi']:.0f}%", f"{r['pct_numeric']:.0f}%", f"{r['pct_yesno']:.0f}%"]
             for r in S["qstats"]]
    longest = max(S["qstats"], key=lambda r: r["words_median"])
    most_lab = max(S["qstats"], key=lambda r: r["labels_per_q"])
    ans = Q["answer"]
    s4 = f"""<section id="questions"><h2>4 · Questions: length and answer type differ sharply by group</h2>
{fig('05_question_stats', 'Question length, answer type and labels per question by group')}
{table(['Group', 'Questions', 'Words mean', 'Median', 'Range', 'Chars mean', 'Labels / q', 'Multi-label', 'Numeric', 'Yes/no'], qrows)}
<p>Questions average {Q['words_mean']} words (median {Q['words_median']:.0f}). The longest group is
<b>{e(longest['qgroup2'])}</b> (median {longest['words_median']:.0f} words), and <b>{e(most_lab['qgroup2'])}</b> carries the
most effective misleaders per question ({most_lab['labels_per_q']}). Answers: {n(ans.get('numeric', 0))} numeric,
{n(ans.get('yes/no', 0))} yes/no, {n(ans.get('text', 0))} text. On average a question has {Q['labels_mean']} effective
misleaders, and charts have {Q['series_mean']} series and {Q['cats_mean']} categories.</p></section>"""

    tops = "".join(f"<li><b>{e(t['m'])} × {e(t['g'])}</b>: {t['pct']:.0f}% of eligible questions ({n(t['n'])} labels)</li>" for t in S["mxq_top"])
    overall = ", ".join(f"{e(m)} {v:.0f}%" for m, v in S["m_overall_rate"].items())
    s5 = f"""<section id="mxq"><h2>5 · Misleader × question group</h2>
{fig('06_heat_misleader_group', 'Misleader by question group: counts and share of eligible questions')}
<p>Highest label rates (share of questions in the group, on chart types where the misleader exists; cells with at least 20 labels):</p><ul>{tops}</ul>
<p>Overall label rate per misleader: {overall}. These rates come from how the dataset was built, using three
reference models and counting only effective pairs. Treat them as hypotheses. The paired clean/misleading
subset below lets you measure the effects on your own model.</p></section>"""

    grows = [[g["pool"], g["data_reduced"], g["k"], n(g["max_charts"]), n(g["max_questions"]), g["min_per_m"],
              f"{g['cells_ge3']} / {g['cells']}", g["rand_min_per_m"], g["rand_cells_ge3"]] for g in S["grid"]]
    rec = lambda j, r: r[0] == SUB["pool"] and (r[1] == "allowed") == SUB["allow_reduced"] and r[2] == 1
    sp0 = S["split"]
    cap = S.get("max_per_chart") or 0
    feas = (f"In <b>{e(sp0)}</b>, {n(SUB['max_questions_main'])} questions have an eligible pair, spread over "
            f"<b>{n(SUB['one_per_chart_max'])}</b> clean charts, so one question per chart gives at most "
            f"{n(SUB['one_per_chart_max'])}. "
            + (f"Questions per chart are capped at {cap}. " if cap else "")
            + f"Selected from {e(sp0)}: {n(SUB['from_main'])}"
            + (f", of which {n(SUB['main_extra_rounds'])} are a second or later question on a chart already used "
               f"(never a PoC chart, never the same chart × misleader twice)." if SUB['main_extra_rounds'] else ".")
            + "".join(f" Filled {n(f['added'])} from <b>{e(k)}</b> ({n(f['eligible_charts'])} eligible charts there; "
                      f"charts whose data table also appears in an earlier split were excluded)." for k, f in SUB.get("fill", {}).items())
            + ("" if SUB["selected"] >= SUB["requested"] else
               f" Only {n(SUB['selected'])} of the requested {n(SUB['requested'])} could be selected."))
    bal = [[name, n(b["units"]), b["min_per_misleader"], b["max_per_misleader"], f"{b['cells_ge3']} / {b['nonempty_cells']}", f"{b['pct_labeled']:.0f}%"]
           for name, b in [("Full subset", SUB["full"]), ("PoC", SUB["poc"]), ("Reserve", SUB["reserve"])]]
    mrows = [[m, d.get("poc", 0), d.get("reserve", 0)] for m, d in SUB["by_m"].items()]
    s6 = f"""<section id="selection"><h2>6 · Selection: {n(SUB['selected'])} questions, the first {SUB['n_poc']} are the PoC</h2>
<h3>Procedure</h3><ol>
<li>Candidates are (question, misleading version of its chart) pairs with <b>applies = yes</b>{' or data reduced' if SUB['allow_reduced'] else ''}.
They include pairs labelled effective and, with pool = variant, unlabelled controls whose image comes from a
sibling question's row.</li>
<li>Greedy balancing. Each pick is the (chart, question, misleader) whose misleader, question group,
misleader × group cell, misleader × labelled cell and chart type are least filled so far. Ties use seed {S.get('seed', 0)}.</li>
<li>Round 1 takes one question per clean chart. Every prefix of the greedy order is balanced, so the
<b>first {SUB['n_poc']} picks are the PoC</b>. They are identical to a standalone {SUB['n_poc']}-question selection.</li>
<li>Later rounds (only if needed) add a second question from charts already used, excluding PoC charts. The PoC and
the reserve share <b>{SUB['overlap_charts']}</b> charts, so later work doesn't see PoC data.</li>
<li>Each sample = clean image + one misleading image, same question, same gold.</li>
<li>If the {e(S['split'])} split runs out, the reserve is topped up from other splits (<code>--fill-splits</code>), with the same
checks and balance counters. The PoC always comes from {e(S['split'])}. Sources: {e(', '.join(f'{k}: {v}' for k, v in SUB.get('by_source', {}).items()))}.</li></ol>
<h3>How big can it get?</h3>
{table(['Pool', 'Data reduced', 'k', 'Max charts', 'Max questions', '@100 min / misleader', '@100 cells ≥3', 'Random min / misleader', 'Random cells ≥3'], grows, num_from=2, rec=rec)}
<p class="cap">k = misleading versions per question. Max questions = questions with ≥k eligible versions. Cells = misleader × question group.
Random = random chart, question and version (mean of 5 seeds). Highlighted = configuration used for the subset.</p>
<div class="verdict ok"><b>{n(SUB['selected'])} questions selected: {SUB['n_poc']} PoC + {n(SUB['selected'] - SUB['n_poc'])} reserve</b>{feas}</div>
{table(['Set', 'Questions', 'Min / misleader', 'Max / misleader', 'Cells ≥3', 'Labelled'], bal)}
{table(['Misleader', 'PoC', 'Reserve'], mrows)}
<p>The balancer spreads the PoC as evenly as possible. In the reserve, rare misleaders run out of eligible
pairs first, so its later picks lean toward common misleaders.</p>
{fig('07_subset_heat', 'Misleader by group in the full subset and in the PoC')}
{fig('08_subset_labels', 'Labelled vs control pairs per misleader, PoC and reserve')}</section>"""

    s7 = f"""<section id="files"><h2>7 · Files</h2><ul>
<li><code>subset/selection.csv</code>: one row per question: sample_id, split (poc / reserve), source_split (HF split it came from), order, round, question, gold, group,
misleader, labelled flag, HF row numbers of the clean and misleading image, reference misleading answer.</li>
<li><code>subset/manifest_all|poc|reserve.csv/.jsonl</code>: one row per image ({n(SUB['manifest_rows'])} rows in all). <code>image_from_own_row = false</code>
marks control images taken from a sibling question's row.</li>
<li><code>subset/images/</code>: {n(SUB['images_written'])} PNGs, <code>q0000_clean.png</code>, <code>q0000_misleading.png</code>, …</li>
<li><code>tables/</code>: applicability of every pair, question stats, misleader × group counts and rates, size grid. <code>summary.json</code> has every number in this report.</li></ul>
<pre>python run_hf.py --out hf_out --n-total {SUB['requested']} --n-poc {SUB['n_poc']} --pool {SUB['pool']}{' --allow-reduced' if SUB['allow_reduced'] else ''}{f' --max-per-chart {cap}' if cap else ''}{f' --fill-splits {S["fill_splits"]}' if S.get("fill_splits") else ''}</pre></section>"""

    kpis = "".join(f"<div><b>{v}</b><span>{e(k)}</span></div>" for k, v in [
        ("questions (clean rows)", n(L["questions"])), ("clean charts", n(L["charts"])),
        ("misleading versions", n(L["variants"])), ("effective-misleader labels", n(L["labels"])),
        ("labelled pairs where the clean answer applies", pct(lab.get("yes", 0), nl)),
        ("selected (PoC + reserve)", f"{SUB['n_poc']} + {n(SUB['selected'] - SUB['n_poc'])}")])
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AttackViz HF EDA</title><link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@400;600;700&display=swap" rel="stylesheet">{CSS}</head><body><div class="wrap">
<header>{mock}<h1>{e(title)}</h1><p class="lede">EDA of the Hugging Face <code>INSAIT-Institute/AttackViz</code> {e(S['split'])} split
({n(L['rows'])} rows: {n(L['clean_rows'])} clean, {n(L['mis_rows'])} misleading) and a nested {n(SUB['selected'])}-question subset with a {SUB['n_poc']}-question PoC.</p>
<div class="kpis">{kpis}</div></header>
<nav class="scroll"><a href="#linkage">1 Linkage</a><a href="#applies">2 Does the question apply?</a><a href="#dist">3 Distributions</a>
<a href="#questions">4 Questions</a><a href="#mxq">5 Misleader × question</a><a href="#selection">6 Selection</a><a href="#files">7 Files</a></nav>
{s1}{s2}{s3}{s4}{s5}{s6}{s7}
<footer>Data: INSAIT-Institute/AttackViz (Hugging Face). Labelling procedure: Ortiz-Barajas et al., ChartAttack (arXiv 2601.12983).</footer>
</div></body></html>"""
    open(f"{out}/report.html", "w", encoding="utf-8").write(doc)
