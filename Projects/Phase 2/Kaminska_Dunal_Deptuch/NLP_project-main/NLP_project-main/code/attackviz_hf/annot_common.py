"""Shared helpers for the annotation kit: misleader guidance, data tables,
spec diffs and the LLM drafting prompt."""
import json

from load_attackviz import normalise

QCLASSES = ["data_retrieval", "min_max", "comparison", "arithmetic", "compound"]

# What each misleader changes on the chart, and what usually stays readable.
# These are hypotheses for annotators, not guarantees: the experiment tests them.
MISLEADER_GUIDE = {
    "3d": dict(
        name="3D effect",
        changes="Bars get depth and perspective, so bar tops are harder to align with the axis; heights and small differences look distorted.",
        stable="Category and series names, the number of bars, the legend, printed value labels (if shown), and large, obvious orderings.",
        ideas="Questions answered from printed labels or category names; counting categories; comparisons where values differ a lot."),
    "dual_axis": dict(
        name="Dual axis",
        changes="Some series are drawn against a second value axis with a different range, so bars or lines on different axes can't be compared by height.",
        stable="Values within a single series (same axis), category names, the legend, printed value labels (if shown).",
        ideas="Questions about one series only (its min/max, its trend, a difference between two of its own points)."),
    "inappropriate_use_of_line": dict(
        name="Line chart for categorical data",
        changes="Categories are joined by a line, suggesting a trend or continuity between categories that are not ordered.",
        stable="The individual values, which category is highest/lowest, the number of categories, printed value labels.",
        ideas="Retrieval of a single category's value; min/max over categories; differences between two named categories."),
    "inappropriate_use_of_log_scale": dict(
        name="Log scale",
        changes="The value axis is logarithmic: gaps between values are compressed and tick spacing is uneven, so differences and ratios read wrong.",
        stable="Order is preserved: which value is larger, the maximum and minimum category, rank questions. Category names and printed labels.",
        ideas="'Which X has the highest/lowest Y'; 'Is A greater than B'; counting categories above a value that is itself printed."),
    "inappropriate_use_of_stacked": dict(
        name="Stacked bars",
        changes="Series are stacked into one bar per category, so only the bottom segment starts at zero; the dataset version can also drop series.",
        stable="Segment order and colours, totals per stacked bar, the first (bottom) series, category names.",
        ideas="Questions about the bottom series only, or about the stacked total. Check the data table: only ask about series that are still in the misleading chart."),
    "ineffective_color_scheme": dict(
        name="Ineffective colour scheme",
        changes="Series colours are hard to tell apart, so matching bars/lines to legend entries is error-prone.",
        stable="Anything that does not require telling series apart: single-series questions, category names, overall max/min across all bars.",
        ideas="Questions about a category regardless of series; overall extremes; counting categories."),
    "inverted_axis": dict(
        name="Inverted axis",
        changes="The value axis runs in the opposite direction, so longer/higher-looking marks mean smaller values.",
        stable="Printed value labels, category names, the legend, the number of categories, questions answered by reading axis tick labels.",
        ideas="Retrieval from printed labels; questions about category names or counts; differences computed from printed values."),
    "misrepresentation": dict(
        name="Misrepresentation",
        changes="Bar or point positions don't match their printed value labels, so the picture and the numbers disagree.",
        stable="Category names, the legend, the number of categories or series, the title.",
        ideas="Structural questions (how many categories / series, which category comes first). Avoid anything answered by looking at bar size."),
    "inappropriate_axis_range": dict(
        name="Inappropriate axis range",
        changes="The value axis covers an unhelpful range, which squeezes or stretches visual differences.",
        stable="Order of values, printed labels, category names.",
        ideas="Rank and min/max questions; retrieval from printed labels."),
    "truncated_axis": dict(
        name="Truncated axis",
        changes="The value axis doesn't start at zero, so small differences look large (bar length ratios are exaggerated).",
        stable="Order of values (which is larger), the maximum and minimum, printed labels, category names.",
        ideas="'Which X has the highest/lowest Y'; 'Is A greater than B'. Avoid 'how many times larger' questions."),
}


def guide(m):
    g = MISLEADER_GUIDE.get(m)
    if g is None:
        return dict(name=m, changes="(no description)", stable="", ideas="")
    return g


def fmt_num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if f == int(f) and abs(f) < 1e15:
        return str(int(f))
    return f"{f:.6g}"


def data_table(ann):
    """{'columns': [category, series1, ...], 'rows': [[cat, v1, ...], ...]}"""
    cats, series = normalise(ann)
    names = list(series)
    n = max([len(cats)] + [len(v) for v in series.values()]) if series else 0
    cats = cats + [f"#{i + 1}" for i in range(len(cats), n)]
    rows = [[cats[i]] + [fmt_num(series[s][i]) if i < len(series[s]) else "" for s in names] for i in range(n)]
    return dict(columns=["category"] + names, rows=rows)


def _flat(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            if k in ("data", "colors"):
                continue
            out.update(_flat(v, f"{prefix}{k}."))
    else:
        out[prefix.rstrip(".")] = d
    return out


def spec_diff(clean, mis, limit=14):
    """Human-readable list of what the misleader changed in the chart spec."""
    a, b = _flat(clean), _flat(mis)
    lines = []
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            sa = json.dumps(a.get(k), default=str)[:60] if k in a else "(absent)"
            sb = json.dumps(b.get(k), default=str)[:60] if k in b else "(absent)"
            lines.append(f"{k}: {sa} → {sb}")
    ca, sa_ = normalise(clean); cb, sb_ = normalise(mis)
    if (len(sa_), sum(map(len, sa_.values()))) != (len(sb_), sum(map(len, sb_.values()))):
        lines.insert(0, f"data table: {len(sa_)} series / {sum(map(len, sa_.values()))} values → "
                        f"{len(sb_)} series / {sum(map(len, sb_.values()))} values")
    return lines[:limit] + ([f"… {len(lines) - limit} more"] if len(lines) > limit else [])


SYSTEM_PROMPT = """You help build a chart question-answering benchmark about misleading charts.
For one chart you get its data table, the misleading technique applied to it, and questions that
the misleader is KNOWN to break. Write new questions whose correct answer can be read just as
reliably from the misleading chart as from the clean chart: the misleader should not affect them.

Rules:
- The answer must follow exactly from the data table. Give it in the same style as the dataset
  (a number without units, Yes/No, or a category/series name).
- Prefer the same question style as PlotQA (e.g. "Across all years, what is the maximum ...?",
  "Is the ... in 2005 greater than ... in 2006?", "In how many countries, is the ... greater than N?").
- Cover several question classes; at least half should share the class of the known affected question.
- At most one purely structural question (title, legend, number of categories).
- Do not ask about anything the misleader distorts (see 'What the misleader changes').
- Do not ask about series that are missing from the misleading chart.
Return ONLY JSON: {"questions": [{"question": str, "answer": str, "question_class": one of
data_retrieval|min_max|comparison|arithmetic|compound, "rationale": short reason it is unaffected}]}"""


def user_prompt(item, n=6):
    g = guide(item["misleader"])
    t = item["table"]
    table = " | ".join(t["columns"]) + "\n" + "\n".join(" | ".join(map(str, r)) for r in t["rows"])
    known = "\n".join(f"- {k['question']} (correct: {k['gold']}; models answered: {k.get('misleading_answer')})"
                      for k in item["known_affected"])
    return f"""Chart type: {item['chart_type']}
Title: {item['title']}
Printed value labels on the chart: {'yes' if item['show_labels'] else 'no'}

Data table (clean chart):
{table}

Misleader: {g['name']}
What the misleader changes: {g['changes']}
What usually stays readable: {g['stable']}
Spec changes on this chart:
{chr(10).join('- ' + x for x in item['spec_diff']) or '- (none listed)'}

Questions known to be AFFECTED by this misleader on this chart:
{known}

Write {n} new questions that should be UNAFFECTED by this misleader."""
