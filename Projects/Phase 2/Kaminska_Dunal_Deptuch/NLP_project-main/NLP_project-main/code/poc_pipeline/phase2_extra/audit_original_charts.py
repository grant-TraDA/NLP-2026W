"""B6: programmatic audit of design features on the PoC charts, from the AttackViz chart specification.

  python phase2_extra/audit_original_charts.py

Reads each chart's own spec (field `annotations` of its AttackViz test row, pinned dataset revision) for the
68 PoC items, original and misleading version, and flags the design features the spec can show:

  log_scale          a value axis with scale "log"
  axis_not_zero      bar chart whose value axis range does not start at 0
  axis_range_wide    linear value axis more than twice the data extent including zero
  inverted_axis      an axis drawn top-to-bottom (y) or right-to-left (x)
  dual_axis          a secondary axis is present
  three_d            "3D effect" is true
  stacked            stacked bar chart
  item_order         year categories not ascending, or other numeric categories not monotonic
  line_categorical   line chart whose categories are not numbers or years
  similar_colours    two series colours closer than 60 in RGB distance (possible colour-scheme issue)
  scaling_factors    the spec scales the drawn values (misrepresentation)
  hidden_axis        the value axis is not shown

These flags are SPEC-BASED AND PENDING HUMAN CONFIRMATION: a flag says the spec has the feature, not that the
chart is misleading (a log axis is not misleading in itself). Writes
  results/phase2_extra/original_chart_audit.csv        one row per item and chart version, flags + evidence
  annotation/original_chart_audit_review.csv           original charts only, blank columns for the authors
"""
import itertools
import json
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import REPO  # noqa: E402

sys.path.insert(0, os.path.join(REPO, "code", "attackviz_hf"))
from load_attackviz import normalise  # noqa: E402

DATASET = "INSAIT-Institute/AttackViz"
REVISION = "b0bd9db9e385c9366233b5a68a70ec1921d86a77"   # same revision as the EDA and subset selection
FEATURES = ["log_scale", "axis_not_zero", "axis_range_wide", "inverted_axis", "dual_axis", "three_d", "stacked", "item_order",
            "line_categorical", "similar_colours", "scaling_factors", "hidden_axis"]
# features that correspond to an AttackViz misleader (used for M0 flag matching and M2-wrong exclusion)
FEATURE_TO_MISLEADER = {
    "log_scale": "inappropriate_use_of_log_scale", "axis_not_zero": "truncated_axis",
    "axis_range_wide": "inappropriate_axis_range",
    "inverted_axis": "inverted_axis", "dual_axis": "dual_axis", "three_d": "3d",
    "stacked": "inappropriate_use_of_stacked", "item_order": "inappropriate_item_order",
    "line_categorical": "inappropriate_use_of_line", "similar_colours": "ineffective_color_scheme",
    "scaling_factors": "misrepresentation",
}


# raw HF misleader spellings -> the names used in the release tables (as in the EDA)
RAW_LABEL = {"inappropriate_use_line": "inappropriate_use_of_line",
             "incorrect_use_of_log_linear_scale": "inappropriate_use_of_log_scale"}


def load_specs():
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(DATASET, "test.json", repo_type="dataset", revision=REVISION)
    with open(p) as f:
        return json.load(f)


def _num(s):
    try:
        return float(str(s).replace(",", ""))
    except ValueError:
        return None


def _rgb(h):
    h = str(h).lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4)) if re.fullmatch(r"[0-9a-fA-F]{6}", h) else None


def categories(a):
    xa = a.get("x_axis")
    if isinstance(xa, dict) and "categories" in xa:
        return [str(c) for c in xa["categories"]]
    if isinstance(xa, list):
        return [str(c) for c in xa]
    ya = a.get("y_axis")
    if isinstance(ya, dict) and "categories" in ya:
        return [str(c) for c in ya["categories"]]
    return [str(c) for c in a.get("categories") or []]


def features(a):
    """Flag dict + evidence string for one chart spec."""
    f, ev = dict.fromkeys(FEATURES, False), []
    typ = a.get("type")
    axes = {f"main.{k}": v for k, v in (a.get("main_axes") or {}).items()}
    axes.update({f"secondary.{k}": v for k, v in (a.get("secondary_axis") or {}).items()})
    value_axis = "main.x_axis" if typ == "h_bar" else "main.y_axis"
    for name, ax in axes.items():
        if not isinstance(ax, dict):
            continue
        if ax.get("scale") == "log":
            f["log_scale"] = True; ev.append(f"{name}.scale=log")
        if ax.get("direction") in ("top-to-bottom", "right-to-left"):
            f["inverted_axis"] = True; ev.append(f"{name}.direction={ax['direction']}")
        if name == value_axis and ax.get("show_axis") is False:
            f["hidden_axis"] = True; ev.append(f"{name}.show_axis=false")
        rng = ax.get("axis_range") or {}
        if typ in ("v_bar", "h_bar") and name == value_axis and rng.get("min_value") not in (None, 0, 0.0):
            f["axis_not_zero"] = True; ev.append(f"{name}.min_value={rng['min_value']}")
        if name == value_axis and ax.get("scale") != "log" and rng.get("max_value") is not None:
            vals = [v for vs in normalise(a)[1].values() for v in (vs or []) if isinstance(v, (int, float))]
            lo, hi = float(rng.get("min_value") or 0), float(rng["max_value"])
            if vals and hi > lo:
                used = (max(max(vals), 0) - min(min(vals), 0)) / (hi - lo)   # data extent incl. zero
                if used < 0.5:
                    f["axis_range_wide"] = True; ev.append(f"{name}: data use {used:.0%} of the axis range")
    if a.get("secondary_axis"):
        f["dual_axis"] = True; ev.append("secondary_axis present")
    if a.get("3D effect") is True:
        f["three_d"] = True; ev.append("3D effect=true")
    if a.get("Stacked vertical bar chart") is True or a.get("Stacked horizontal bar chart") is True:
        f["stacked"] = True; ev.append("stacked=true")
    if a.get("scaling_factors"):
        f["scaling_factors"] = True; ev.append("scaling_factors present")
    cats = categories(a)
    nums = [_num(c) for c in cats]
    if cats and all(n is not None for n in nums):
        years = all(re.fullmatch(r"(1[89]|20)\d\d", c.strip()) for c in cats)
        if len(nums) > 1 and nums != sorted(nums) and (years or nums != sorted(nums, reverse=True)):
            f["item_order"] = True; ev.append("categories out of order: " + ",".join(cats[:8]))
    elif typ == "line" and cats:
        f["line_categorical"] = True; ev.append("line over non-numeric categories")
    cols = a.get("color") or a.get("legend") or a.get("colors") or {}   # "color" = drawn colours (misleading)
    rgb = [c for c in (_rgb(v) for v in (cols.values() if isinstance(cols, dict) else [])) if c]
    close = [(p, q) for p, q in itertools.combinations(rgb, 2) if sum((x - y) ** 2 for x, y in zip(p, q)) ** .5 < 60]
    if close:
        f["similar_colours"] = True; ev.append(f"{len(close)} series colour pair(s) with RGB distance < 60")
    return f, "; ".join(ev)


def main():
    specs = load_specs()
    q = pd.read_csv(os.path.join(REPO, "data/poc_qa/poc_qa.csv"), encoding="utf-8-sig", dtype=str)
    man = pd.read_json(os.path.join(REPO, "data/hf_out_labeled/subset/manifest_poc.jsonl"), lines=True)
    man = man[man.sample_id.isin(set(q.sample_id))]
    rows = []
    for _, r in man.sort_values(["sample_id", "representation"]).iterrows():
        row = specs[int(r.hf_row)]
        a = json.loads(row["annotations"][0])
        assert RAW_LABEL.get(row["misleader"], row["misleader"]) == r.misleader, r.sample_id  # chart type may change
        fl, ev = features(a)
        target = q.loc[q.sample_id == r.sample_id, "misleader"].iloc[0]
        rows.append(dict(sample_id=r.sample_id, version="original" if r.representation == "clean" else "misleading",
                         chart_type=a.get("type") or r.chart_type, target_misleader=target, hf_row=int(r.hf_row),
                         **{k: int(v) for k, v in fl.items()}, n_features=sum(fl.values()), evidence=ev))
    df = pd.DataFrame(rows)
    out = os.path.join(REPO, "results/phase2_extra/original_chart_audit.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    orig = df[df.version == "original"]
    review = orig[["sample_id", "chart_type", "target_misleader"] + FEATURES + ["evidence"]].assign(
        image=lambda d: "data/hf_out_labeled/subset/images/" + d.sample_id + "_clean.png",
        confirmed_by="", confirmed_features="", notes="")
    rp = os.path.join(REPO, "annotation/original_chart_audit_review.csv")
    os.makedirs(os.path.dirname(rp), exist_ok=True)
    review.to_csv(rp, index=False)
    print(f"{len(orig)} original charts; spec-clean (no flagged feature): {(orig.n_features == 0).sum()}")
    print(orig[FEATURES].sum().to_string())
    print("misleading charts:\n" + df[df.version == "misleading"][FEATURES].sum().to_string())


if __name__ == "__main__":
    main()
