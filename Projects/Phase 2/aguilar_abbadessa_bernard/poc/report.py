"""Outputs: per-paper CSV, summary table, slide-ready chart, suspect list."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .data_preparation.config import DIMENSIONS, DIM_LABELS

FULL = "#2a78d6"     # score 2
PARTIAL = "#a9c8ef"  # score 1 (same hue, lighter step)
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"


def summarize(df: pd.DataFrame, by=("year",), dims=None) -> pd.DataFrame:
    dims = list(dims or DIMENSIONS)
    rows = []
    for key, g in df.groupby(list(by)):
        key = key if isinstance(key, tuple) else (key,)
        for dim in dims:
            s = g[f"{dim}_score"]
            rows.append({**dict(zip(by, key)), "dimension": dim, "n": len(s),
                         "pct_full_2": round(100 * (s == 2).mean(), 1),
                         "pct_partial_1": round(100 * (s == 1).mean(), 1),
                         "pct_any_ge1": round(100 * (s >= 1).mean(), 1),
                         "mean_score": round(s.mean(), 2)})
    return pd.DataFrame(rows)


def summary_markdown(summ: pd.DataFrame, dims=None) -> str:
    dims = list(dims or DIMENSIONS)
    piv = summ.pivot_table(index="dimension", columns="year", values=["pct_full_2", "pct_any_ge1"])
    years = sorted(summ["year"].unique())
    n = summ.groupby("year")["n"].first()
    head = "| Dimension | " + " | ".join(f"{y} (n={n[y]})" for y in years) + " |"
    sep = "|---|" + "---|" * len(years)
    lines = [head, sep]
    for dim in dims:
        cells = [f"{piv.loc[dim, ('pct_full_2', y)]:.0f}% ({piv.loc[dim, ('pct_any_ge1', y)]:.0f}%)" for y in years]
        lines.append(f"| {DIM_LABELS[dim]} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Cell = % of papers scored 2 (full); in brackets % scored >= 1 (full or partial).")
    return "\n".join(lines)


def plot(summ: pd.DataFrame, path, title_suffix: str = "", method: str = "rule-based baseline", dims=None) -> None:
    dims = list(dims or DIMENSIONS)
    years = sorted(summ["year"].unique())
    x = list(range(len(years)))
    fig, axes = plt.subplots(1, len(dims), figsize=(14, 4.6), sharey=True, dpi=200)
    plt.rcParams["font.family"] = "DejaVu Sans"
    for ax, dim in zip(axes, dims):
        d = summ[summ["dimension"] == dim].set_index("year").loc[years]
        full, part = d["pct_full_2"].values, d["pct_partial_1"].values
        ax.bar(x, full, width=0.62, color=FULL, edgecolor="white", linewidth=1.5, zorder=3)
        ax.bar(x, part, bottom=full, width=0.62, color=PARTIAL, edgecolor="white", linewidth=1.5, zorder=3)
        for xi, f, p in zip(x, full, part):
            # the number belongs to the dark segment: write it inside it when it fits
            if f >= 12:
                ax.text(xi, f - 2.5, f"{f:.0f}%", ha="center", va="top", fontsize=9.5,
                        color="white", fontweight="bold", zorder=4)
            else:
                ax.text(xi, f + p + 2.5, f"{f:.0f}%", ha="center", va="bottom", fontsize=10.5,
                        color=INK, fontweight="bold")
        # post-ChatGPT boundary (between 2022 and 2024)
        if 2022 in years and 2024 in years:
            b = years.index(2022) + 0.5
            ax.axvline(b, color=INK2, linestyle=(0, (3, 3)), linewidth=1, zorder=2)
        ax.set_title(DIM_LABELS[dim], fontsize=11.5, color=INK, pad=10)
        ax.set_xticks(x, [str(y) for y in years], fontsize=10, color=INK2)
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
        ax.tick_params(axis="y", labelsize=9, colors=INK2, length=0)
        ax.tick_params(axis="x", length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#9b9a95")
    axes[0].set_ylabel("% of papers", fontsize=10, color=INK2)
    if "checklist" in dims and summ.loc[summ["dimension"] == "checklist", "pct_any_ge1"].max() == 0:
        ax = axes[dims.index("checklist")]
        ax.text(1.5, 50, "Not found in any\npublished NAACL PDF:\nnot measurable\nfrom the paper text",
                ha="center", va="center", fontsize=9.5, color=INK2, style="italic", zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=4))
    n = int(summ.groupby("year")["n"].first().iloc[0])
    fig.suptitle(f"Share of NAACL papers containing each reporting element, {method}{title_suffix}",
                 x=0.01, ha="left", fontsize=13.5, color=INK, fontweight="bold", y=0.995)
    fig.text(0.01, 0.905,
             f"Random sample, n = {n} papers per edition (seed 42; 95% CI about ±17 pp). "
             "No NAACL in 2020, 2023, 2026. Dashed line = ChatGPT release (Nov 2022).",
             fontsize=9.5, color=INK2, ha="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=FULL), plt.Rectangle((0, 0), 1, 1, color=PARTIAL)]
    fig.legend(handles, ["Clearly present (score 2), % written in the bar",
                         "Only partly present (score 1); top of the bar = present at least partly"],
               loc="upper left",
               ncol=2, frameon=False, fontsize=9.5, bbox_to_anchor=(0.003, 0.885),
               handlelength=1.2, columnspacing=1.5)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def suspects(df: pd.DataFrame) -> pd.DataFrame:
    """Heuristic flags for likely rule errors, to be checked by hand."""
    flags = []
    for _, r in df.iterrows():
        f = []
        if r["year"] >= 2024 and r["limitations_score"] < 2:
            f.append("no Limitations heading although mandatory (ARR) -> likely FN")
        if r["year"] <= 2021 and r["limitations_score"] == 2:
            f.append("Limitations heading before any mandate -> check FP")
        if r["code_score"] == 1 and "no release context" in str(r["code_evidence"]):
            f.append("repo link without release context -> own code or cited tool?")
        if r["compute_score"] == 2 and not any(k in str(r["compute_evidence"]) for k in ("GPU", "TPU", "A100", "V100", "H100")):
            f.append("compute=2 without hardware word -> check FP")
        if r["n_chars"] < 15000:
            f.append("short extracted text -> extraction problem?")
        if f:
            flags.append({"anthology_id": r["anthology_id"], "year": r["year"], "flags": " | ".join(f)})
    return pd.DataFrame(flags)
