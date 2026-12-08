"""Step 9: exploratory data analysis (tables, figures, machine-readable summary).

Inputs: the manifest, frozen samples, parse diagnostics (03_parse.py), the rule-baseline run on
eda_350 (04_run_rules.py), pilot human labels + adjudication, the leakage report (02b_check_leakage.py).

Outputs in results/eda/:
  eda_summary.json                    everything below, machine-readable
  tables/*.csv                        one table per analysis
  figures/*.pdf, figures/*.png        single-column ACL width (3.1 in)

Analyses: corpus size by year x track; manifest page counts by year x track; parsed length
(chars/words/pages) by year on eda_350; parse-flag rates by year and year x track; rule-baseline
evidence-status distribution per item per year on eda_350 with Wilson 95% CIs; Limitations-heading
rate per year with Wilson CIs (plus the design-weighted point estimate); pilot human reference-label
distribution per item; duplicates and split leakage.
"""

import _bootstrap  # noqa: F401  (puts src/ on sys.path)

import argparse
import re
import statistics
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from emnlp_audit import paths  # noqa: E402
from emnlp_audit.analysis.iaa import load_double_annotations  # noqa: E402
from emnlp_audit.analysis.stats import percentile, proportion  # noqa: E402
from emnlp_audit.analysis.validation import load_adjudicated_labels, reference_labels  # noqa: E402
from emnlp_audit.evaluators.compliance import EVIDENCE_STATUSES  # noqa: E402
from emnlp_audit.files import load_sample, read_csv, read_json, write_csv, write_json  # noqa: E402
from emnlp_audit.runtime import measure_stage  # noqa: E402

TRACKS = ("Main", "Findings")
COLW = 3.1  # inches, single ACL column
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "legend.fontsize": 6,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "figure.dpi": 200, "savefig.bbox": "tight",
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
OUT = paths.EDA_DIR
FIG, TAB = OUT / "figures", OUT / "tables"


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def describe(values):
    v = [x for x in values if x is not None]
    if not v:
        return {"n": 0}
    return {"n": len(v), "mean": round(statistics.mean(v), 1), "median": round(statistics.median(v), 1),
            "p10": round(percentile(v, 10), 1), "p25": round(percentile(v, 25), 1),
            "p75": round(percentile(v, 75), 1), "p90": round(percentile(v, 90), 1), "min": min(v), "max": max(v)}


def page_count(pages: str):
    m = re.match(r"^\s*(\d+)\s*[–\-]+\s*(\d+)\s*$", pages or "")
    if not m:
        return None
    a, b = int(m.group(1)), int(m.group(2))
    return b - a + 1 if b >= a else None


def latest_run(split: str, evaluator: str) -> str | None:
    cands = sorted(p.name for p in paths.RUNS_DIR.glob(f"*_{split}_{evaluator}_rubric-v2.0.0*") if p.is_dir())
    return cands[-1] if cands else None


# ------------------------------------------------------------------------------------------------
def corpus_section(manifest):
    counts = defaultdict(Counter)
    for p in manifest:
        counts[p["year"]][p["track"]] += 1
    rows = [{"year": y, "Main": c["Main"], "Findings": c["Findings"], "Total": c["Main"] + c["Findings"],
             "findings_share": round(c["Findings"] / (c["Main"] + c["Findings"]), 3)} for y, c in sorted(counts.items())]
    write_csv(TAB / "corpus_by_year_track.csv", rows)
    fig, ax = plt.subplots(figsize=(COLW, 1.7))
    years = [r["year"] for r in rows]
    x = range(len(years))
    ax.bar([i - 0.2 for i in x], [r["Main"] for r in rows], 0.4, label="Main", color="#3b6ea8")
    ax.bar([i + 0.2 for i in x], [r["Findings"] for r in rows], 0.4, label="Findings", color="#e3923b")
    ax.set_xticks(list(x), years)
    ax.set_ylabel("Eligible papers")
    ax.legend(frameon=False)
    save(fig, "corpus_by_year_track")
    return {"by_year": rows, "total": sum(r["Total"] for r in rows)}


def pages_section(manifest):
    by = defaultdict(list)
    missing = Counter()
    for p in manifest:
        n = page_count(p["pages"])
        if n is None:
            missing[(p["year"], p["track"])] += 1
        else:
            by[(p["year"], p["track"])].append(n)
    rows = [{"year": y, "track": t, **describe(v), "n_missing_pages": missing[(y, t)]}
            for (y, t), v in sorted(by.items(), key=lambda k: (k[0][0], TRACKS.index(k[0][1])))]
    write_csv(TAB / "manifest_page_counts_by_year_track.csv", rows)
    years = sorted({y for y, _ in by})
    fig, ax = plt.subplots(figsize=(COLW, 1.8))
    for j, (t, col) in enumerate(zip(TRACKS, ("#3b6ea8", "#e3923b"))):
        data = [by[(y, t)] for y in years]
        bp = ax.boxplot(data, positions=[i + (j - 0.5) * 0.36 for i in range(len(years))], widths=0.32,
                        showfliers=False, patch_artist=True, medianprops={"color": "black", "linewidth": 0.8})
        for b in bp["boxes"]:
            b.set_facecolor(col)
            b.set_linewidth(0.5)
        ax.plot([], [], color=col, linewidth=4, label=t)
    ax.set_xticks(range(len(years)), years)
    ax.set_ylabel("Pages (Anthology page range)")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "manifest_pages_by_year_track")
    return {"by_year_track": rows, "n_missing_or_unparseable": sum(missing.values()),
            "note": "page count = last - first page of the Anthology `pages` range (includes appendices "
                    "printed in the proceedings PDF)"}


def length_section(diag_rows):
    by = defaultdict(list)
    for r in diag_rows:
        by[r["year"]].append(r)
    rows = []
    for y, rs in sorted(by.items()):
        for metric in ("chars", "words", "pages_pdf"):
            rows.append({"year": y, "metric": metric, **describe([int(r[metric]) for r in rs if r["parse_status"] == "ok"])})
    write_csv(TAB / "eda350_parsed_length_by_year.csv", rows)
    years = sorted(by)
    fig, ax = plt.subplots(figsize=(COLW, 1.8))
    ax.boxplot([[int(r["words"]) / 1000 for r in by[y] if r["parse_status"] == "ok"] for y in years],
               showfliers=False, widths=0.5, medianprops={"color": "black", "linewidth": 0.8})
    ax.set_xticks(range(1, len(years) + 1), years)
    ax.set_ylabel("Words per paper (thousands)")
    save(fig, "eda350_words_by_year")
    all_ok = [r for r in diag_rows if r["parse_status"] == "ok"]
    return {"by_year": rows, "overall": {m: describe([int(r[m]) for r in all_ok]) for m in ("chars", "words", "pages_pdf")}}


def parse_flag_section(diag_by_split):
    out = {}
    rows = []
    for split, drows in diag_by_split.items():
        by_year, by_yt = defaultdict(list), defaultdict(list)
        for r in drows:
            by_year[r["year"]].append(r)
            by_yt[(r["year"], r["track"])].append(r)
        flags = sorted({r["parse_flag"] for r in drows} | {"ok"})
        def block(rs):
            return {"n": len(rs), "flags": {f: sum(r["parse_flag"] == f for r in rs) for f in flags},
                    "suspect": proportion(sum(r["parse_suspect"] == "True" for r in rs), len(rs)),
                    "any_warning": proportion(sum(r["parse_flag"] != "ok" for r in rs), len(rs))}
        out[split] = {"overall": block(drows),
                      "by_year": {y: block(rs) for y, rs in sorted(by_year.items())},
                      "by_year_track": {f"{y}_{t}": block(rs) for (y, t), rs in sorted(by_yt.items())}}
        for key, rs in [("all", drows)] + [(y, rs) for y, rs in sorted(by_year.items())] + \
                       [(f"{y}_{t}", rs) for (y, t), rs in sorted(by_yt.items())]:
            b = block(rs)
            rows.append({"split": split, "group": key, "n": b["n"], **{f"flag_{f}": c for f, c in b["flags"].items()},
                         "suspect_rate": b["suspect"]["rate"], "suspect_ci95_low": b["suspect"]["ci95_low"],
                         "suspect_ci95_high": b["suspect"]["ci95_high"]})
    fields = sorted({k for r in rows for k in r}, key=lambda k: (not k in ("split", "group", "n"), k))
    write_csv(TAB / "parse_flags_by_year_track.csv", rows, fields)
    return out


def rules_distribution_section(evals, papers):
    meta = {p["anthology_id"]: p for p in papers}
    by = defaultdict(lambda: defaultdict(list))
    for e in evals:
        by[e["item_id"]][str(meta[e["anthology_id"]]["year"])].append(e["evidence_status"])
    out, rows = {}, []
    for iid, years in sorted(by.items()):
        out[iid] = {}
        for y, labels in sorted(years.items()):
            n = len(labels)
            out[iid][y] = {s: proportion(labels.count(s), n) for s in EVIDENCE_STATUSES if labels.count(s) or s != "not_applicable"}
            for s in EVIDENCE_STATUSES:
                p = proportion(labels.count(s), n)
                rows.append({"item": iid, "year": y, "status": s, "k": p["k"], "n": n, "rate": p["rate"],
                             "ci95_low": p["ci95_low"], "ci95_high": p["ci95_high"]})
    write_csv(TAB / "eda350_rules_status_by_item_year.csv", rows)

    items = sorted(by)
    # two-column (figure*) width: 2 x 3.1 in + gutter
    fig, axes = plt.subplots(2, 4, figsize=(COLW * 2.1, 3.0), sharex=True, sharey=True,
                             gridspec_kw={"hspace": 0.45, "wspace": 0.15})
    colors = {"adequately_reported": "#2b8a3e", "explicitly_reported_inadequate": "#e3923b",
              "not_reported": "#c92a2a", "uncertain": "#868e96"}
    for ax, iid in zip(axes.flat, items):
        years = sorted(out[iid])
        for s, col in colors.items():
            r = [out[iid][y].get(s, {"rate": 0, "ci95_low": 0, "ci95_high": 0}) for y in years]
            ax.plot(years, [v["rate"] for v in r], color=col, linewidth=0.9, marker="o", markersize=1.8, label=s)
            ax.fill_between(years, [v["ci95_low"] for v in r], [v["ci95_high"] for v in r], color=col, alpha=0.15,
                            linewidth=0)
        ax.set_title(iid.split("_", 1)[0] + " " + iid.split("_", 1)[1].replace("_", " ")[:22])
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=90)
    for ax in axes.flat[len(items):]:
        ax.axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), frameon=False, loc="center", fontsize=5.5)
    fig.supylabel("Share of papers (rule baseline)", fontsize=7)
    save(fig, "eda350_rules_status_by_item_year")
    return out


def limitations_section(diag_rows, papers):
    meta = {p["anthology_id"]: p for p in papers}
    by = defaultdict(list)
    for r in diag_rows:
        by[r["year"]].append(r)
    rows, out = [], {}
    for y, rs in sorted(by.items()):
        ok = [r for r in rs if r["parse_suspect"] == "False"]  # unreadable parses cannot be assessed
        n_excl = len(rs) - len(ok)
        k = sum(r["has_limitations_heading"] == "True" for r in ok)
        p = proportion(k, len(ok))
        w = [1 / float(meta[r["anthology_id"]]["inclusion_probability"]) for r in ok]
        wk = sum(wi for wi, r in zip(w, ok) if r["has_limitations_heading"] == "True")
        weighted = round(wk / sum(w), 4) if w else None
        by_track = {t: proportion(sum(r["has_limitations_heading"] == "True" for r in ok if r["track"] == t),
                                  sum(1 for r in ok if r["track"] == t)) for t in TRACKS}
        out[y] = {**p, "n_suspect_parses_excluded": n_excl, "design_weighted_rate": weighted, "by_track": by_track}
        rows.append({"year": y, "k": k, "n": len(ok), "n_suspect_excluded": n_excl, "rate": p["rate"], "ci95_low": p["ci95_low"],
                     "ci95_high": p["ci95_high"], "design_weighted_rate": weighted,
                     "main_rate": by_track["Main"]["rate"], "findings_rate": by_track["Findings"]["rate"]})
    write_csv(TAB / "eda350_limitations_heading_by_year.csv", rows)
    fig, ax = plt.subplots(figsize=(COLW, 1.7))
    ys = [r["year"] for r in rows]
    ax.errorbar(ys, [r["rate"] for r in rows],
                yerr=[[r["rate"] - r["ci95_low"] for r in rows], [r["ci95_high"] - r["rate"] for r in rows]],
                fmt="o-", color="#3b6ea8", markersize=3, linewidth=0.9, capsize=2)
    ax.axvline(2021.5, color="grey", linestyle=":", linewidth=0.8)
    ax.text(2021.6, 0.05, "Limitations\nmandatory", fontsize=5.5, color="grey")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Papers with a\nLimitations heading")
    save(fig, "eda350_limitations_heading_by_year")
    return {"definition": "parse diagnostics `has_limitations_heading`: a line consisting of 'Limitation(s)' "
                          "(optionally numbered, optionally 'and ...'), anywhere in the parsed text incl. appendix; "
                          "papers with a suspect parse (parse_suspect) are excluded from numerator and denominator",
            "n_sampled_per_year": 50, "ci_method": "Wilson score 95%", "by_year": out,
            "period_2020_2021": proportion(sum(r["k"] for r in rows if r["year"] in (2020, 2021)),
                                           sum(r["n"] for r in rows if r["year"] in (2020, 2021))),
            "period_2022_2026": proportion(sum(r["k"] for r in rows if r["year"] >= 2022),
                                           sum(r["n"] for r in rows if r["year"] >= 2022))}


def pilot_labels_section():
    sheet = paths.ANNOTATIONS_DIR / "pilot_14" / "annotation_sheet.csv"
    grouped = load_double_annotations(sheet)
    gold, pending = reference_labels(grouped, load_adjudicated_labels(paths.ANNOTATIONS_DIR / "pilot_14" / "adjudication.csv"))
    by_item = defaultdict(Counter)
    for (aid, iid), s in gold.items():
        by_item[iid][s] += 1
    rows = [{"item": iid, **{s: c.get(s, 0) for s in EVIDENCE_STATUSES}, "n": sum(c.values())}
            for iid, c in sorted(by_item.items())]
    write_csv(TAB / "pilot14_reference_label_distribution.csv", rows)
    fig, ax = plt.subplots(figsize=(COLW, 1.8))
    colors = {"adequately_reported": "#2b8a3e", "explicitly_reported_inadequate": "#e3923b",
              "not_reported": "#c92a2a", "not_applicable": "#4c6ef5", "uncertain": "#868e96"}
    left = [0] * len(rows)
    for s, col in colors.items():
        vals = [r[s] for r in rows]
        ax.barh([r["item"].split("_")[0] for r in rows], vals, left=left, color=col, label=s.replace("_", " "))
        left = [a + b for a, b in zip(left, vals)]
    ax.invert_yaxis()
    ax.set_xlabel("Pilot papers (n = 14), adjudicated human reference")
    ax.legend(frameon=False, fontsize=5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    save(fig, "pilot14_reference_labels")
    return {"by_item": rows, "n_unresolved": dict(pending)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rules-run", help="rule-baseline run on eda_350 (default: latest)")
    args = parser.parse_args()

    manifest = read_csv(paths.MANIFEST_PATH)
    for p in manifest:
        p["year"] = int(p["year"])
    diag_by_split = {}
    for split in ("eda_350", "dev_70", "pilot_14"):
        f = paths.PARSE_RESULTS_DIR / f"{split}_parse_diagnostics.csv"
        if f.exists():
            rows = read_csv(f)
            for r in rows:
                r["year"] = int(r["year"])
            diag_by_split[split] = rows
    if "eda_350" not in diag_by_split:
        raise SystemExit("Run scripts/03_parse.py --split eda_350 first.")
    eda_papers = load_sample("eda_350")
    rules_run = args.rules_run or latest_run("eda_350", "rule-baseline-v1.1")

    with measure_stage("eda", "eda_350", out_dir=OUT, n_items=len(manifest)) as rec:
        summary = {
            "inputs": {"manifest": paths.to_repo_relative(paths.MANIFEST_PATH), "eda_sample": "data/samples/eda_350.json",
                       "rules_run_eda_350": rules_run},
            "corpus": corpus_section(manifest),
            "manifest_page_counts": pages_section(manifest),
            "eda350_parsed_length": length_section(diag_by_split["eda_350"]),
            "parse_flags": parse_flag_section(diag_by_split),
            "eda350_limitations_heading": limitations_section(diag_by_split["eda_350"], eda_papers),
            "pilot14_reference_labels": pilot_labels_section(),
        }
        if rules_run:
            summary["eda350_rules_status_distribution"] = rules_distribution_section(
                read_json(paths.RUNS_DIR / rules_run / "evaluations.json"), eda_papers)
        leak = paths.LEAKAGE_DIR / "overlap_report.json"
        if leak.exists():
            r = read_json(leak)
            summary["duplicates_and_leakage"] = {
                "manifest": r["manifest"],
                "any_leakage_between_or_within_splits": r["split_overlap"]["any_leakage"],
                "pairwise": {k: {kk: len(vv) for kk, vv in v.items()} for k, v in r["split_overlap"]["pairwise"].items()},
                "manifest_duplicate_title_groups": r["manifest_duplicate_title_groups"],
            }
        rec["n_figures"] = len(list(FIG.glob("*.pdf")))
    write_json(OUT / "eda_summary.json", summary)

    lim = summary["eda350_limitations_heading"]
    print("Limitations-heading rate per year (eda_350, Wilson 95% CI):")
    for y, v in lim["by_year"].items():
        print(f"  {y}: {v['k']}/{v['n']} = {v['rate']:.3f} ({v['ci95_low']:.3f}-{v['ci95_high']:.3f}); "
              f"{v['n_suspect_parses_excluded']} suspect parses excluded")
    print(f"Parse flags eda_350: {summary['parse_flags']['eda_350']['overall']['flags']}")
    print(f"-> {OUT / 'eda_summary.json'}, figures in {FIG}")


if __name__ == "__main__":
    main()
