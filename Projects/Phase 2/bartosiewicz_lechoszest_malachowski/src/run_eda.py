"""Reproducible Exploratory Data Analysis (EDA) across MALINT, MultiDis, and MIPD."""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


csv.field_size_limit(10_000_000)


def normalise_text(series: pd.Series) -> pd.Series:
    return (
        series.fillna("")
        .astype(str)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def normalise_url(url: str) -> str:
    s = (url or "").strip().lower()
    s = re.sub(r"^https?://(www\.)?", "", s).rstrip("/")
    return s


def extract_domain(url: str) -> str:
    netloc = urlparse((url or "").strip()).netloc.lower()
    return netloc.removeprefix("www.")


def word_shingles(text: str, k: int = 4) -> set[str]:
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    if len(toks) < k:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def length_quantiles(words: list[int], chars: list[int]) -> dict[str, Any]:
    w = sorted(words)
    c = sorted(chars)
    n = len(w)
    if n == 0:
        return {}
    return {
        "count": n,
        "words_mean": round(float(statistics.mean(w)), 1),
        "words_std": round(float(statistics.stdev(w)), 1) if n > 1 else 0.0,
        "words_min": int(w[0]),
        "words_p25": int(w[int(0.25 * (n - 1))]),
        "words_median": round(float(statistics.median(w)), 1),
        "words_p75": int(w[int(0.75 * (n - 1))]),
        "words_p95": int(w[int(0.95 * (n - 1))]),
        "words_max": int(w[-1]),
        "gt_380_words_pct": round(100.0 * sum(1 for x in w if x > 380) / n, 2),
        "gt_512_words_pct": round(100.0 * sum(1 for x in w if x > 512) / n, 2),
        "chars_mean": round(float(statistics.mean(c)), 1),
        "chars_median": round(float(statistics.median(c)), 1),
    }


def audit_malint(malint_dir: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    splits: dict[str, pd.DataFrame] = {}
    for name, fname in [("train", "train.csv"), ("validation", "valid.csv"), ("test", "test.csv")]:
        df = pd.read_csv(malint_dir / fname)
        df["_split"] = name
        splits[name] = df

    all_df = pd.concat(list(splits.values()), ignore_index=True)
    split_stats: dict[str, Any] = {}
    norm_sets: dict[str, set[str]] = {}
    dom_sets: dict[str, set[str]] = {}

    for name, df in splits.items():
        words = df["content"].astype(str).str.split().str.len().tolist()
        chars = df["content"].astype(str).str.len().tolist()
        norm = normalise_text(df["content"])
        norm_sets[name] = set(norm)
        doms = df["article_url"].astype(str).map(extract_domain)
        dom_sets[name] = set(doms) - {""}

        pos_mask = df["label"] == "Disinformation"
        split_stats[name] = {
            "rows": int(len(df)),
            "disinformation": int(pos_mask.sum()),
            "credible": int((~pos_mask).sum()),
            "disinformation_pct": round(100.0 * float(pos_mask.mean()), 2),
            "post_2024_pct": round(100.0 * float((df["prior_2024"] == "No").mean()), 2),
            "unique_domains": len(dom_sets[name]),
            "lorem_ipsum_rows": int(
                df["content"].astype(str).str.lower().str.contains("donec et orci aliquet", regex=False).sum()
            ),
            "exact_dup_texts_within": int(norm.duplicated().sum()),
            "lengths_all": length_quantiles(words, chars),
            "lengths_disinformation": length_quantiles(
                df.loc[pos_mask, "content"].astype(str).str.split().str.len().tolist(),
                df.loc[pos_mask, "content"].astype(str).str.len().tolist(),
            ),
            "lengths_credible": length_quantiles(
                df.loc[~pos_mask, "content"].astype(str).str.split().str.len().tolist(),
                df.loc[~pos_mask, "content"].astype(str).str.len().tolist(),
            ),
            "intent_counts": {
                col: int(df[col].astype(int).sum())
                for col in ("UCPI", "UIOA", "PSSA", "CPV", "PASV")
                if col in df.columns
            },
        }

    # 4-gram Jaccard near-duplicates across all 1,600 MALINT rows
    shingles = [word_shingles(txt, 4) for txt in all_df["content"].astype(str)]
    df_freq: Counter[str] = Counter()
    for sh in shingles:
        df_freq.update(sh)
    inv: dict[str, list[int]] = {}
    for idx, sh in enumerate(shingles):
        for g in sh:
            if 2 <= df_freq[g] <= 20:
                inv.setdefault(g, []).append(idx)
    cand_pairs: set[tuple[int, int]] = set()
    for idxs in inv.values():
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                cand_pairs.add((min(idxs[i], idxs[j]), max(idxs[i], idxs[j])))

    jac_80 = 0
    jac_80_cross = 0
    jac_50 = 0
    jac_50_cross = 0
    jac_50_conflict = 0
    for a, b in cand_pairs:
        union = len(shingles[a] | shingles[b])
        if not union:
            continue
        jac = len(shingles[a] & shingles[b]) / union
        if jac >= 0.50:
            jac_50 += 1
            cross = all_df.loc[a, "_split"] != all_df.loc[b, "_split"]
            if cross:
                jac_50_cross += 1
            if all_df.loc[a, "label"] != all_df.loc[b, "label"]:
                jac_50_conflict += 1
            if jac >= 0.80:
                jac_80 += 1
                if cross:
                    jac_80_cross += 1

    test_doms_in_train = dom_sets["test"] & dom_sets["train"]
    test_articles_from_train_doms = int(
        splits["test"]["article_url"].astype(str).map(extract_domain).isin(dom_sets["train"]).sum()
    )

    overall_words = all_df["content"].astype(str).str.split().str.len().tolist()
    overall_chars = all_df["content"].astype(str).str.len().tolist()
    summary = {
        "total_rows": int(len(all_df)),
        "disinformation": int((all_df["label"] == "Disinformation").sum()),
        "credible": int((all_df["label"] == "Credible information").sum()),
        "disinformation_pct": round(100.0 * float((all_df["label"] == "Disinformation").mean()), 2),
        "missing_values_total": int(all_df.isna().sum().sum()),
        "overall_lengths": length_quantiles(overall_words, overall_chars),
        "splits": split_stats,
        "cross_split_exact_text_overlap": {
            "train__validation": len(norm_sets["train"] & norm_sets["validation"]),
            "train__test": len(norm_sets["train"] & norm_sets["test"]),
            "validation__test": len(norm_sets["validation"] & norm_sets["test"]),
        },
        "domain_overlap": {
            "total_unique_domains": len(dom_sets["train"] | dom_sets["validation"] | dom_sets["test"]),
            "train_domains": len(dom_sets["train"]),
            "test_domains": len(dom_sets["test"]),
            "test_domains_seen_in_train": len(test_doms_in_train),
            "test_articles_from_train_domains": test_articles_from_train_doms,
            "test_articles_from_train_domains_pct": round(100.0 * test_articles_from_train_doms / len(splits["test"]), 2),
        },
        "near_duplicates_4gram_jaccard": {
            "candidate_pairs_checked": len(cand_pairs),
            "jaccard_ge_0_80_pairs": jac_80,
            "jaccard_ge_0_80_cross_split": jac_80_cross,
            "jaccard_ge_0_50_pairs": jac_50,
            "jaccard_ge_0_50_cross_split": jac_50_cross,
            "jaccard_ge_0_50_label_conflicts": jac_50_conflict,
        },
    }
    return summary, all_df


def audit_multidis(multidis_dir: Path, malint_df: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame | None]:
    test_path = multidis_dir / "test.csv"
    full_path = multidis_dir / "full_dataset.csv"
    if not test_path.is_file():
        return {"available": False}, None

    test_df = pd.read_csv(test_path)
    words = test_df["content"].astype(str).str.split().str.len().tolist()
    chars = test_df["content"].astype(str).str.len().tolist()
    norm_test = normalise_text(test_df["content"])
    pos_mask = test_df["label"].astype(str).str.lower() == "fake"

    malint_norm_content = set(normalise_text(malint_df["content"]))
    malint_norm_body = set(normalise_text(malint_df["article_body"])) - {""}
    malint_train_body = set(normalise_text(malint_df.loc[malint_df["_split"] == "train", "article_body"])) - {""}
    text_overlap_content = set(norm_test) & malint_norm_content
    body_overlap_all = set(norm_test) & malint_norm_body
    body_overlap_train = set(norm_test) & malint_train_body

    meta_info: dict[str, Any] = {}
    clean_disjoint_count = int(len(test_df))
    clean_disjoint_pos = int(pos_mask.sum())
    if full_path.is_file():
        full_df = pd.read_csv(full_path)
        app3 = full_df[full_df["Article_Rating_Approach"].astype(str) == "3"]
        id_to_raw_url = dict(zip(app3["Article_ID"].astype(str), app3["Article_URL"].astype(str)))
        id_to_url = {k: normalise_url(v) for k, v in id_to_raw_url.items()}
        test_raw_urls = test_df["Article_ID"].astype(str).map(id_to_raw_url).fillna("")
        test_norm_urls = test_df["Article_ID"].astype(str).map(id_to_url).fillna("")

        malint_urls_all = set(malint_df["article_url"].astype(str).map(normalise_url)) - {""}
        malint_urls_by_split = {
            sp: set(malint_df.loc[malint_df["_split"] == sp, "article_url"].astype(str).map(normalise_url)) - {""}
            for sp in ("train", "validation", "test")
        }
        malint_body_by_split = {
            sp: set(normalise_text(malint_df.loc[malint_df["_split"] == sp, "article_body"])) - {""}
            for sp in ("train", "validation", "test")
        }
        app3_urls = set(app3["Article_URL"].astype(str).map(normalise_url)) - {""}

        clean_mask = (~test_norm_urls.isin(malint_urls_all)) & (~norm_test.isin(malint_norm_body))
        clean_disjoint_count = int(clean_mask.sum())
        clean_disjoint_pos = int(pos_mask[clean_mask].sum())

        test_domains = {extract_domain(u) for u in test_raw_urls if u} - {""}
        clean_domains = {extract_domain(u) for u in test_raw_urls[clean_mask] if u} - {""}
        train_domains = set(
            malint_df.loc[malint_df["_split"] == "train", "article_url"].astype(str).map(extract_domain)
        ) - {""}

        meta_info = {
            "full_metadata_rows": int(len(full_df)),
            "approach_3_unique_articles": int(len(app3)),
            "approach_3_label_counts": {
                str(k): int(v) for k, v in app3["Credibility_Assessment_Type"].value_counts(dropna=False).items()
            },
            "url_overlap_with_malint_all_1922": len(app3_urls & malint_urls_all),
            "test_499_overlap_by_malint_split": {
                sp: {
                    "url_overlap": int(test_norm_urls.isin(malint_urls_by_split[sp]).sum()),
                    "body_text_overlap": int(norm_test.isin(malint_body_by_split[sp]).sum()),
                    "union_overlap": int(
                        (test_norm_urls.isin(malint_urls_by_split[sp]) | norm_test.isin(malint_body_by_split[sp])).sum()
                    ),
                }
                for sp in ("train", "validation", "test")
            },
            "test_499_total_overlapping_malint": int((~clean_mask).sum()),
            "test_499_clean_disjoint_rows": clean_disjoint_count,
            "test_499_clean_disjoint_fake": clean_disjoint_pos,
            "test_499_clean_disjoint_real": clean_disjoint_count - clean_disjoint_pos,
            "test_499_unique_domains": len(test_domains),
            "test_499_domains_in_malint_train": len(test_domains & train_domains),
            "clean_214_unique_domains": len(clean_domains),
            "clean_214_domains_in_malint_train": len(clean_domains & train_domains),
        }

    result = {
        "available": True,
        "evaluated_test_rows": int(len(test_df)),
        "disinformation_fake": int(pos_mask.sum()),
        "credible_real": int((~pos_mask).sum()),
        "disinformation_pct": round(100.0 * float(pos_mask.mean()), 2),
        "exact_dup_texts_within_test": int(norm_test.duplicated().sum()),
        "exact_full_content_overlap_with_malint": len(text_overlap_content),
        "exact_body_text_overlap_with_malint_all": len(body_overlap_all),
        "exact_body_text_overlap_with_malint_train": len(body_overlap_train),
        "lengths_test_499": length_quantiles(words, chars),
        "metadata_reconciliation": meta_info,
    }
    return result, test_df


def audit_mipd(mipd_dir: Path) -> tuple[dict[str, Any], pd.DataFrame | None]:
    disinfo_dir = mipd_dir / "disinformation"
    if not disinfo_dir.is_dir():
        return {"available": False}, None

    splits_info: dict[str, Any] = {}
    norm_sets: dict[str, set[str]] = {}
    frames: list[pd.DataFrame] = []
    for name, fname in [("train", "train.csv"), ("validation", "validation.csv"), ("test", "test.csv")]:
        sp = pd.read_csv(disinfo_dir / fname)
        sp["content"] = sp["article"].fillna("").astype(str)
        sp["_split"] = name
        frames.append(sp)
        words = sp["content"].str.split().str.len().tolist()
        chars = sp["content"].str.len().tolist()
        norm = normalise_text(sp["content"])
        norm_sets[name] = set(norm) - {""}
        pos_mask = sp["disinformation"].astype(int) == 1
        splits_info[name] = {
            "rows": int(len(sp)),
            "disinformation": int(pos_mask.sum()),
            "credible": int((~pos_mask).sum()),
            "disinformation_pct": round(100.0 * float(pos_mask.mean()), 2),
            "empty_texts": int((norm == "").sum()),
            "exact_dup_texts_within": int(norm.duplicated().sum()),
            "lengths": length_quantiles(words, chars),
        }

    all_mipd = pd.concat(frames, ignore_index=True)
    all_words = all_mipd["content"].str.split().str.len().tolist()
    all_chars = all_mipd["content"].str.len().tolist()
    result = {
        "available": True,
        "total_rows": int(len(all_mipd)),
        "disinformation": int((all_mipd["disinformation"].astype(int) == 1).sum()),
        "credible": int((all_mipd["disinformation"].astype(int) == 0).sum()),
        "disinformation_pct": round(100.0 * float((all_mipd["disinformation"].astype(int) == 1).mean()), 2),
        "overall_lengths": length_quantiles(all_words, all_chars),
        "splits": splits_info,
        "cross_split_exact_text_overlap": {
            "train__validation": len(norm_sets["train"] & norm_sets["validation"]),
            "train__test": len(norm_sets["train"] & norm_sets["test"]),
            "validation__test": len(norm_sets["validation"] & norm_sets["test"]),
        },
    }
    return result, all_mipd


def inspect_poc_coefficients(malint_dir: Path, poc_model_path: Path) -> dict[str, Any]:
    from src.run_poc import PocConfig, build_pipeline, LABEL_TO_INT

    train_df = pd.read_csv(malint_dir / "train.csv")
    val_df = pd.read_csv(malint_dir / "valid.csv")
    test_df = pd.read_csv(malint_dir / "test.csv")
    y_train = train_df["label"].map(LABEL_TO_INT).astype(int)
    y_val = val_df["label"].map(LABEL_TO_INT).astype(int)
    y_test = test_df["label"].map(LABEL_TO_INT).astype(int)

    if poc_model_path.is_file():
        pipe = joblib.load(poc_model_path)
    else:
        pipe = build_pipeline(PocConfig(seed=42))
        pipe.fit(train_df["content"].astype(str), y_train)

    tfidf = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["classifier"]
    features = np.array(tfidf.get_feature_names_out())
    coefs = clf.coef_[0]
    top_pos_idx = np.argsort(coefs)[-12:][::-1]
    top_neg_idx = np.argsort(coefs)[:12]

    from sklearn.metrics import f1_score, precision_score, recall_score
    val_probs = pipe.predict_proba(val_df["content"].astype(str))[:, 1]
    test_probs = pipe.predict_proba(test_df["content"].astype(str))[:, 1]
    thresholds = []
    for th in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
        vp = (val_probs >= th).astype(int)
        tp = (test_probs >= th).astype(int)
        thresholds.append({
            "threshold": th,
            "val_pos_f1": round(float(f1_score(y_val, vp, pos_label=1)), 4),
            "test_pos_f1": round(float(f1_score(y_test, tp, pos_label=1)), 4),
            "test_precision": round(float(precision_score(y_test, tp, pos_label=1, zero_division=0)), 4),
            "test_recall": round(float(recall_score(y_test, tp, pos_label=1, zero_division=0)), 4),
        })

    return {
        "top_disinformation_weights": [
            {"feature": str(features[i]), "weight": round(float(coefs[i]), 4)} for i in top_pos_idx
        ],
        "top_credible_weights": [
            {"feature": str(features[i]), "weight": round(float(coefs[i]), 4)} for i in top_neg_idx
        ],
        "threshold_sensitivity": thresholds,
    }


def make_eda_figure(
    malint_df: pd.DataFrame,
    multidis_df: pd.DataFrame | None,
    mipd_df: pd.DataFrame | None,
    coef_info: dict[str, Any],
    out_paths: list[Path],
) -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "figure.dpi": 200,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.8), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel A: Word-count distributions (clipped at 3,500 for readability, log-like or boxplot)
    series_list = []
    labels_list = []
    colors = ["#3973b8", "#2f855a", "#7256b6"]
    series_list.append(np.clip(malint_df["content"].astype(str).str.split().str.len().to_numpy(), 1, 3500))
    labels_list.append("MALINT (EN)\nN=1,600")
    if multidis_df is not None:
        series_list.append(np.clip(multidis_df["content"].astype(str).str.split().str.len().to_numpy(), 1, 3500))
        labels_list.append("MultiDis Test (EN)\nN=499")
    if mipd_df is not None:
        series_list.append(np.clip(mipd_df["content"].astype(str).str.split().str.len().to_numpy(), 1, 3500))
        labels_list.append("MIPD (PL)\nN=15,356")

    bp = ax1.boxplot(
        series_list,
        tick_labels=labels_list,
        patch_artist=True,
        showfliers=False,
        widths=0.48,
        medianprops={"color": "#111827", "linewidth": 1.8},
    )
    for patch, col in zip(bp["boxes"], colors[: len(series_list)]):
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
        patch.set_edgecolor(col)
        patch.set_linewidth(1.4)

    ax1.axhline(380, color="#c53030", linestyle="--", linewidth=1.3, label="~512 subword limit (~380 words)")
    ax1.set_ylabel("Article Length (whitespace words, IQR & whiskers)")
    ax1.set_title("(a) Article Length Distribution vs. Encoder Limit")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", frameon=True, fontsize=8.5)

    # Panel B: Top 8 Credible vs Top 8 Disinformation TF-IDF Logistic Regression weights
    pos_items = coef_info["top_disinformation_weights"][:8][::-1]
    neg_items = coef_info["top_credible_weights"][:8]
    combined = neg_items + pos_items
    feat_names = [x["feature"] for x in combined]
    weights = [x["weight"] for x in combined]
    bar_colors = ["#2b6cb0" if w < 0 else "#c53030" for w in weights]

    y_pos = np.arange(len(combined))
    ax2.barh(y_pos, weights, color=bar_colors, alpha=0.85, height=0.68)
    ax2.axvline(0.0, color="#1f2937", linewidth=1.0)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(feat_names, fontfamily="monospace", fontsize=8.5)
    ax2.set_xlabel("Logistic Regression Weight (<- Credible | Disinformation ->)")
    ax2.set_title("(b) Top Learned TF-IDF Features on MALINT Train")
    ax2.grid(axis="x", linestyle=":", alpha=0.6)

    fig.tight_layout()
    for path in out_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--malint-dir", type=Path, default=Path("data/MALINT/MALINT"))
    p.add_argument("--multidis-dir", type=Path, default=Path("data/MultiDis"))
    p.add_argument("--mipd-dir", type=Path, default=Path("data/MIPD"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/eda"))
    p.add_argument("--figure-dir", type=Path, default=Path("diagrams"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    malint_summary, malint_df = audit_malint(args.malint_dir)
    multidis_summary, multidis_df = audit_multidis(args.multidis_dir, malint_df)
    mipd_summary, mipd_df = audit_mipd(args.mipd_dir)
    coef_info = inspect_poc_coefficients(args.malint_dir, Path("outputs/poc_malint/model.joblib"))

    fig_paths = [
        args.output_dir / "eda_overview.png",
        args.figure_dir / "eda_overview.png",
        args.figure_dir / "eda_overview.pdf",
    ]
    make_eda_figure(malint_df, multidis_df, mipd_df, coef_info, fig_paths)

    comparison_rows = [
        {
            "dataset": "MALINT",
            "language": "English",
            "evaluated_rows": malint_summary["total_rows"],
            "disinformation_pct": malint_summary["disinformation_pct"],
            "median_words": malint_summary["overall_lengths"]["words_median"],
            "iqr_words": f"{malint_summary['overall_lengths']['words_p25']}-{malint_summary['overall_lengths']['words_p75']}",
            "gt_380_words_pct": malint_summary["overall_lengths"]["gt_380_words_pct"],
        }
    ]
    if multidis_summary.get("available"):
        ml = multidis_summary["lengths_test_499"]
        comparison_rows.append({
            "dataset": "MultiDis (test.csv)",
            "language": "English",
            "evaluated_rows": multidis_summary["evaluated_test_rows"],
            "disinformation_pct": multidis_summary["disinformation_pct"],
            "median_words": ml["words_median"],
            "iqr_words": f"{ml['words_p25']}-{ml['words_p75']}",
            "gt_380_words_pct": ml["gt_380_words_pct"],
        })
    if mipd_summary.get("available"):
        pl = mipd_summary["overall_lengths"]
        comparison_rows.append({
            "dataset": "MIPD",
            "language": "Polish",
            "evaluated_rows": mipd_summary["total_rows"],
            "disinformation_pct": mipd_summary["disinformation_pct"],
            "median_words": pl["words_median"],
            "iqr_words": f"{pl['words_p25']}-{pl['words_p75']}",
            "gt_380_words_pct": pl["gt_380_words_pct"],
        })
    pd.DataFrame(comparison_rows).to_csv(args.output_dir / "cross_dataset_comparison.csv", index=False)

    full_eda = {
        "malint": malint_summary,
        "multidis": multidis_summary,
        "mipd": mipd_summary,
        "poc_lexical_and_threshold_diagnostics": coef_info,
    }
    (args.output_dir / "eda_summary.json").write_text(
        json.dumps(full_eda, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"EDA complete -> {args.output_dir / 'eda_summary.json'}")


if __name__ == "__main__":
    main()
