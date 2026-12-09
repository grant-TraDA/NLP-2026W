"""Exploratory Data Analysis (Phase 2, criterion 2.2).

Covers:
1. Corpus & sample overview (by year, track, volume).
2. Duplicate checks (anthology_id, normalized title on population; SHA-256 on extracted text).
3. Length distribution (pages, chars, words, tokens) & parsing quality audit.
4. Label distribution (0/1/2 counts & %) on rule-based baseline and optional gold annotations.
5. Leakage check between splits (optional: few-shot, train, dev, test).
6. Quantitative comparison with published SOTA datasets.

Standalone usage:
    python -m poc.eda [--papers outputs/papers.csv] [--out outputs/eda]
                      [--extractor pypdf] [--findings]
                      [--gold data/gold.csv]
                      [--few-shot data/few_shot.txt] [--train ...] [--dev ...] [--test ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .anthology import population
from .config import DIMENSIONS, DIM_LABELS, OUT_DIR, TEXT_DIR

INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
ACCENT = "#2a78d6"
ACCENT2 = "#e07a5f"

_NORM_RE = re.compile(r"[^a-z0-9]+")


def _norm_title(title: str) -> str:
    return _NORM_RE.sub(" ", str(title).lower()).strip()


def _get_tokenizer():
    """Return (tokenizer_name, count_fn). Uses tiktoken cl100k_base if installed."""
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return "tiktoken:cl100k_base", lambda text: len(enc.encode(text, disallowed_special=()))
    except ImportError:
        tok_re = re.compile(r"\w+|[^\w\s]")
        return "regex_fallback (install tiktoken for exact BPE tokens)", lambda text: len(tok_re.findall(text))


def _load_cached_text(anthology_id: str, extractor_name: str) -> str | None:
    cache = TEXT_DIR / extractor_name / f"{anthology_id}.json"
    if not cache.exists():
        return None
    try:
        return json.loads(cache.read_text(encoding="utf-8")).get("text", "")
    except Exception:
        return None


# --------------------------------------------------------------------------
# 1. Duplicates
# --------------------------------------------------------------------------
def check_duplicates(pop_df: pd.DataFrame, sample_df: pd.DataFrame, extractor_name: str) -> dict:
    pop_id_dups = int(pop_df["anthology_id"].duplicated().sum())
    pop_norm_titles = pop_df["title"].map(_norm_title)
    pop_title_dups = int(pop_norm_titles.duplicated().sum())

    full_hashes: dict[str, list[str]] = {}
    prefix_hashes: dict[str, list[str]] = {}
    n_hashed = 0
    for aid in sample_df.loc[sample_df["status"] == "ok", "anthology_id"]:
        text = _load_cached_text(aid, extractor_name)
        if text is None:
            continue
        n_hashed += 1
        h_full = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()
        h_pref = hashlib.sha256(text[:500].encode("utf-8", errors="ignore")).hexdigest()
        full_hashes.setdefault(h_full, []).append(aid)
        prefix_hashes.setdefault(h_pref, []).append(aid)

    exact_text_dups = [ids for ids in full_hashes.values() if len(ids) > 1]
    prefix_text_dups = [ids for ids in prefix_hashes.values() if len(ids) > 1]

    return {
        "population_size": len(pop_df),
        "population_exact_id_duplicates": pop_id_dups,
        "population_normalized_title_duplicates": pop_title_dups,
        "sample_texts_hashed": n_hashed,
        "sample_exact_text_duplicate_groups": len(exact_text_dups),
        "sample_prefix500_duplicate_groups": len(prefix_text_dups),
        "duplicate_text_ids": exact_text_dups,
    }


# --------------------------------------------------------------------------
# 2. Length distribution & parsing quality
# --------------------------------------------------------------------------
def compute_lengths(df: pd.DataFrame, extractor_name: str) -> tuple[pd.DataFrame, dict, str]:
    tok_name, count_tokens = _get_tokenizer()
    ok = df[df["status"] == "ok"].copy()

    n_words, n_tokens = [], []
    for aid in ok["anthology_id"]:
        text = _load_cached_text(aid, extractor_name)
        if text is None:
            n_words.append(pd.NA)
            n_tokens.append(pd.NA)
        else:
            n_words.append(len(text.split()))
            n_tokens.append(count_tokens(text))

    ok["n_words"] = pd.to_numeric(n_words, errors="coerce")
    ok["n_tokens"] = pd.to_numeric(n_tokens, errors="coerce")

    n_total = len(df)
    n_failed = int((df["status"] != "ok").sum())
    n_short = int((ok["n_words"] < 500).sum())
    n_no_refs = int((~ok["has_refs_heading"].astype(bool)).sum()) if "has_refs_heading" in ok.columns else 0

    parsing_audit = {
        "sample_total": n_total,
        "extracted_ok": len(ok),
        "extract_or_download_failed": n_failed,
        "failure_rate_pct": round(100 * n_failed / max(n_total, 1), 2),
        "short_papers_lt_500_words": n_short,
        "missing_refs_heading": n_no_refs,
        "tokenizer": tok_name,
    }
    return ok, parsing_audit, tok_name


def summarize_lengths(ok: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in ok.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        rec = dict(zip(by, key))
        rec["n"] = len(g)
        for col in ("n_pages", "n_words", "n_tokens"):
            s = g[col].dropna()
            if len(s) == 0:
                continue
            q25, q75 = s.quantile(0.25), s.quantile(0.75)
            rec[f"{col}_mean"] = round(float(s.mean()), 1)
            rec[f"{col}_std"] = round(float(s.std(ddof=1)), 1) if len(s) > 1 else 0.0
            rec[f"{col}_median"] = round(float(s.median()), 1)
            rec[f"{col}_iqr"] = round(float(q75 - q25), 1)
            rec[f"{col}_min"] = int(s.min())
            rec[f"{col}_max"] = int(s.max())
        rows.append(rec)
    return pd.DataFrame(rows)


def plot_length_distribution(ok: pd.DataFrame, out_path: Path, tok_name: str) -> None:
    years = sorted(ok["year"].unique())
    tracks = sorted(ok["track"].unique()) if "track" in ok.columns else ["main"]

    fig, axes = plt.subplots(1, len(tracks), figsize=(5.5 * len(tracks), 4.2), sharey=True, dpi=200)
    if len(tracks) == 1:
        axes = [axes]
    plt.rcParams["font.family"] = "DejaVu Sans"

    for ax, tr, color in zip(axes, tracks, [ACCENT, ACCENT2]):
        sub = ok[ok["track"] == tr] if "track" in ok.columns else ok
        data = [sub.loc[sub["year"] == y, "n_tokens"].dropna().values for y in years]
        bp = ax.boxplot(
            data,
            tick_labels=[str(y) for y in years],
            patch_artist=True,
            widths=0.5,
            boxprops=dict(facecolor=color, alpha=0.35, edgecolor=color, linewidth=1.2),
            medianprops=dict(color=INK, linewidth=1.6),
            whiskerprops=dict(color=INK2, linewidth=1.0),
            capprops=dict(color=INK2, linewidth=1.0),
            flierprops=dict(marker="o", markersize=3.5, markerfacecolor=INK2, alpha=0.5, linestyle="none"),
        )
        ax.set_title(f"Track: {tr}", fontsize=11, color=INK, fontweight="bold")
        ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
        ax.tick_params(axis="y", labelsize=9, colors=INK2)
        ax.tick_params(axis="x", labelsize=10, colors=INK2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    axes[0].set_ylabel("Tokens per paper", fontsize=10, color=INK2)
    fig.suptitle("NAACL Paper Length Distribution (Tokens)", x=0.02, ha="left",
                 fontsize=13, fontweight="bold", color=INK, y=0.98)
    fig.text(0.02, 0.90, f"Tokenizer: {tok_name} | n = {len(ok)} extracted papers",
             fontsize=8.5, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.savefig(out_path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# 3. Label distribution (0 / 1 / 2)
# --------------------------------------------------------------------------
def label_distribution(df: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Compute counts and percentages for labels 0, 1, 2 per dimension."""
    rows = []
    groups = [((("ALL",), df))] if not by else list(df.groupby(by))
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        prefix = {"group": "ALL"} if not by else dict(zip(by, key))
        for dim in DIMENSIONS:
            col = f"{dim}_score" if f"{dim}_score" in g.columns else dim
            if col not in g.columns:
                continue
            s = pd.to_numeric(g[col], errors="coerce").dropna()
            n = len(s)
            c0, c1, c2 = int((s == 0).sum()), int((s == 1).sum()), int((s == 2).sum())
            rows.append({
                **prefix,
                "dimension": dim,
                "n": n,
                "count_0": c0,
                "pct_0": round(100 * c0 / max(n, 1), 1),
                "count_1": c1,
                "pct_1": round(100 * c1 / max(n, 1), 1),
                "count_2": c2,
                "pct_2": round(100 * c2 / max(n, 1), 1),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 4. Leakage check between splits
# --------------------------------------------------------------------------
def _read_split_ids(path: Path) -> set[str]:
    if path.suffix.lower() == ".csv":
        d = pd.read_csv(path)
        col = "anthology_id" if "anthology_id" in d.columns else d.columns[0]
        return set(d[col].dropna().astype(str).str.strip())
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def check_leakage(
    split_paths: dict[str, Path],
    eval_df: pd.DataFrame | None = None,
    splits_csv: Path | None = None,
) -> dict:
    splits = {name: _read_split_ids(p) for name, p in split_paths.items() if p is not None}

    if splits_csv is not None and splits_csv.exists():
        sp_df = pd.read_csv(splits_csv)
        for split_name, g in sp_df.groupby("split"):
            splits[str(split_name)] = set(g["anthology_id"].dropna().astype(str).str.strip())

    if not splits:
        return {"status": "skipped", "reason": "No split files provided (--splits/--few-shot/...)."}

    if len(splits) == 1 and "few_shot" in splits and eval_df is not None:
        splits["eval_sample"] = set(eval_df["anthology_id"].dropna().astype(str).str.strip())

    sizes = {k: len(v) for k, v in splits.items()}
    overlaps = {}
    has_leakage = False
    for (k1, s1), (k2, s2) in combinations(splits.items(), 2):
        inter = sorted(s1 & s2)
        overlaps[f"{k1}__vs__{k2}"] = {"n_overlap": len(inter), "ids": inter[:20]}
        if inter:
            has_leakage = True

    return {
        "status": "FAIL (leakage detected)" if has_leakage else "PASS (0 overlaps)",
        "split_sizes": sizes,
        "pairwise_overlaps": overlaps,
    }


# --------------------------------------------------------------------------
# 5. Comparison with other datasets
# --------------------------------------------------------------------------
def dataset_comparison_table(pop_df: pd.DataFrame, ok_df: pd.DataFrame) -> pd.DataFrame:
    years = sorted(pop_df["year"].unique())
    year_span = f"{years[0]}-{years[-1]} ({len(years)} editions)"

    pre_lim = ok_df[ok_df["year"] <= 2022]
    lim_pre_pct = (
        f"{100 * (pre_lim['limitations_score'] >= 1).mean():.1f}% (rule baseline)"
        if len(pre_lim) and "limitations_score" in pre_lim.columns else "N/A"
    )
    eth_21_22 = ok_df[ok_df["year"].isin([2021, 2022])]
    eth_pre_pct = (
        f"{100 * (eth_21_22['ethics_score'] >= 1).mean():.1f}% (rule baseline)"
        if len(eth_21_22) and "ethics_score" in eth_21_22.columns else "N/A"
    )

    return pd.DataFrame([
        {
            "Dataset": "Ours (NAACL)",
            "Venues & Years": f"NAACL {year_span}",
            "Corpus Size": f"{len(pop_df)} pop. / {len(ok_df)} PoC sample",
            "Gold Sample": "150 (planned)",
            "Requirements": "4 dimensions (Lim, Eth, Code, Comp)",
            "Pre-mandate Lim / Eth Rate": f"Lim: {lim_pre_pct} | Eth (21-22): {eth_pre_pct}",
        },
        {
            "Dataset": "Thaepprasit et al. (2026)",
            "Venues & Years": "ACL, EMNLP (2020-2025)",
            "Corpus Size": "16,067 Limitations sections",
            "Gold Sample": "150 papers",
            "Requirements": "Limitations only",
            "Pre-mandate Lim / Eth Rate": "Lim: <10% voluntary pre-mandate",
        },
        {
            "Dataset": "Benotti & Blackburn (2022)",
            "Venues & Years": "ACL (2021-2022, long)",
            "Corpus Size": "572 (ACL 2021)",
            "Gold Sample": "90 ECS manually coded",
            "Requirements": "Ethics section only",
            "Pre-mandate Lim / Eth Rate": "Eth: 15.7% (2021), 23.3% (2022)",
        },
        {
            "Dataset": "Karamolegkou et al. (2025) EthiCon",
            "Venues & Years": "ACL Anthology (multi-year)",
            "Corpus Size": "1,580 ethics statements",
            "Gold Sample": "Survey (N=200)",
            "Requirements": "Ethics statements only",
            "Pre-mandate Lim / Eth Rate": "N/A (ethics-only corpus)",
        },
    ])


# --------------------------------------------------------------------------
# Orchestrator
# --------------------------------------------------------------------------
def run_eda(
    papers_csv: Path,
    out_dir: Path,
    extractor_name: str = "pypdf",
    include_findings: bool = False,
    gold_csv: Path | None = None,
    split_paths: dict[str, Path] | None = None,
    splits_csv: Path | None = None
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(papers_csv)

    # Auto-detect findings if present in papers.csv
    has_findings = include_findings or ("track" in df.columns and "findings" in set(df["track"].unique()))
    pop = population(include_findings=has_findings)
    pop_df = pd.DataFrame([p.to_dict() for p in pop])

    # 1. Corpus overview
    pop_overview = pop_df.groupby(["year", "track", "volume"]).size().reset_index(name="n_population")
    samp_overview = df.groupby(["year", "track", "volume"]).size().reset_index(name="n_sample")
    overview = pop_overview.merge(samp_overview, on=["year", "track", "volume"], how="left").fillna({"n_sample": 0})
    overview["n_sample"] = overview["n_sample"].astype(int)
    overview.to_csv(out_dir / "corpus_overview.csv", index=False)

    # 2. Duplicates
    dup_stats = check_duplicates(pop_df, df, extractor_name)

    # 3. Lengths & parsing
    ok, parsing_audit, tok_name = compute_lengths(df, extractor_name)
    group_cols = ["year", "track"] if has_findings else ["year"]
    len_summary = summarize_lengths(ok, by=group_cols)
    len_summary.to_csv(out_dir / "length_distribution.csv", index=False)
    plot_length_distribution(ok, out_dir / "length_distribution.png", tok_name)

    # 4. Label distribution (baseline + optional gold)
    lbl_by_year = label_distribution(ok, by=group_cols)
    lbl_overall = label_distribution(ok, by=None)
    lbl_by_year.to_csv(out_dir / "label_distribution_baseline_by_year.csv", index=False)
    lbl_overall.to_csv(out_dir / "label_distribution_baseline_overall.csv", index=False)

    gold_summary = None
    if gold_csv is not None and gold_csv.exists():
        gold_df = pd.read_csv(gold_csv)
        gold_by = ["year"] if "year" in gold_df.columns else None
        gold_summary = label_distribution(gold_df, by=gold_by)
        gold_summary.to_csv(out_dir / "label_distribution_gold.csv", index=False)

    # 5. Leakage check
    leakage = check_leakage(split_paths or {}, eval_df=ok, splits_csv=splits_csv)

    # 6. Dataset comparison
    comp_df = dataset_comparison_table(pop_df, ok)
    comp_df.to_csv(out_dir / "dataset_comparison.csv", index=False)

    # Save JSON + Markdown summary report
    meta = {"duplicates": dup_stats, "parsing_audit": parsing_audit, "leakage_check": leakage}
    (out_dir / "eda_stats.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    md_lines = [
        "# Exploratory Data Analysis (EDA) Summary",
        "",
        "## 1. Corpus & Sample Overview",
        overview.to_markdown(index=False),
        "",
        "## 2. Duplicate Checks",
        f"- Population checked: **{dup_stats['population_size']}** papers",
        f"- Exact `anthology_id` duplicates: **{dup_stats['population_exact_id_duplicates']}**",
        f"- Normalized title duplicates: **{dup_stats['population_normalized_title_duplicates']}**",
        f"- Sample extracted texts hashed (SHA-256): **{dup_stats['sample_texts_hashed']}**",
        f"- Exact text duplicate groups: **{dup_stats['sample_exact_text_duplicate_groups']}** "
        f"(first-500-char groups: **{dup_stats['sample_prefix500_duplicate_groups']}**)",
        "",
        "## 3. Length Distribution & Parsing Audit",
        f"- Extracted OK: **{parsing_audit['extracted_ok']}/{parsing_audit['sample_total']}** "
        f"(failure rate: **{parsing_audit['failure_rate_pct']}%**)",
        f"- Short papers (< 500 words): **{parsing_audit['short_papers_lt_500_words']}**",
        f"- Missing References heading: **{parsing_audit['missing_refs_heading']}**",
        f"- Tokenizer: `{parsing_audit['tokenizer']}`",
        "",
        len_summary.to_markdown(index=False),
        "",
        "## 4. Label Distribution (Rule-Based Baseline, 0/1/2)",
        lbl_overall.to_markdown(index=False),
        "",
        "## 5. Leakage Check",
        f"- Status: **{leakage['status']}**",
    ]
    if leakage["status"] == "skipped":
        md_lines.append(f"- Note: {leakage['reason']}")
    else:
        md_lines.append(f"- Split sizes: `{leakage['split_sizes']}`")
        for pair, res in leakage["pairwise_overlaps"].items():
            md_lines.append(f"  - `{pair}`: **{res['n_overlap']}** overlapping IDs")

    md_lines += [
        "",
        "## 6. Comparison with Published Datasets",
        comp_df.to_markdown(index=False),
        "",
    ]
    if gold_summary is not None:
        md_lines += ["## Appendix: Gold Manual Annotations Label Distribution", gold_summary.to_markdown(index=False), ""]

    (out_dir / "eda_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[EDA] outputs written to {out_dir}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--papers", type=Path, default=OUT_DIR / "papers.csv")
    ap.add_argument("--out", type=Path, default=OUT_DIR / "eda")
    ap.add_argument("--extractor", default="pypdf")
    ap.add_argument("--findings", action="store_true")
    ap.add_argument("--gold", type=Path, default=None, help="Optional CSV with manual gold annotations")
    ap.add_argument("--few-shot", type=Path, default=None, help="Optional CSV/TXT of few-shot anthology IDs")
    ap.add_argument("--train", type=Path, default=None, help="Optional CSV/TXT of train split IDs")
    ap.add_argument("--dev", type=Path, default=None, help="Optional CSV/TXT of dev split IDs")
    ap.add_argument("--test", type=Path, default=None, help="Optional CSV/TXT of test split IDs")
    ap.add_argument("--splits", type=Path, default=None, help="Single CSV with anthology_id,year,split")
    args = ap.parse_args(argv)

    split_paths = {k: getattr(args, k) for k in ("few_shot", "train", "dev", "test") if getattr(args, k) is not None}
    run_eda(
        papers_csv=args.papers,
        out_dir=args.out,
        extractor_name=args.extractor,
        include_findings=args.findings,
        gold_csv=args.gold,
        split_paths=split_paths,
        splits_csv=args.splits
    )


if __name__ == "__main__":
    main()