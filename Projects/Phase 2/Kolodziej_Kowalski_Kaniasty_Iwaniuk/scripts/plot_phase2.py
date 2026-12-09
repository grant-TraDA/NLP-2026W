#!/usr/bin/env python3
"""Render Phase 2 result and EDA figures (strictly Phase 2 scope)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from clickbait.config import load_config, repo_root
from clickbait.cues import CUE_NAMES
from clickbait.models.neural import build_cue_scaler, load_neural_inputs
from clickbait.tuning import fit_lr, make_lr

INK = "#162b38"
TEAL = "#08727e"
SLATE = "#52636e"
AMBER = "#b87314"
GREEN = "#2e7d4f"
CORAL = "#c04b4b"
LIGHT = "#d5e0e5"

CUE_FAMILIES = {
    "initial_unresolved_pointer": ("Referential withholding", TEAL),
    "indefinite_referent_density": ("Referential withholding", TEAL),
    "delayed_revelation_frame": ("Referential withholding", TEAL),
    "direct_address_density": ("Audience involvement", AMBER),
    "action_invitation": ("Audience involvement", AMBER),
    "question_hook": ("Audience involvement", AMBER),
    "surprise_word_density": ("Affective / narrative", CORAL),
    "epistemic_distance_density": ("Affective / narrative", CORAL),
    "narrative_reversal": ("Affective / narrative", CORAL),
    "numbered_payoff_promise": ("Specificity / packaging", GREEN),
    "attention_punctuation": ("Specificity / packaging", GREEN),
    "referent_anchor_imbalance": ("Specificity / packaging", GREEN),
}

C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]


def _style(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(LIGHT)
    ax.spines["bottom"].set_color(LIGHT)
    ax.tick_params(colors=INK, labelsize=9.2)


def _family_handles() -> list:
    seen: dict[str, str] = {}
    for fam, col in CUE_FAMILIES.values():
        seen[fam] = col
    return [plt.Rectangle((0, 0), 1, 1, color=col, label=fam) for fam, col in seen.items()]


def plot_operating_point(test_j: dict, preds: pd.DataFrame, out: Path) -> None:
    """April Macro-F1 across probability cutoffs + comparison across Phase 2 controls."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.2, 1.05]}
    )

    y = preds["y_true"].to_numpy()
    ts = np.linspace(0.10, 0.90, 161)
    curves = {}
    for s in ("A", "B", "C"):
        p = preds[f"p_clickbait_{s}"].to_numpy()
        curves[s] = np.array([f1_score(y, (p >= t).astype(int), average="macro") for t in ts])

    styles = {
        "A": ("A: TF-IDF + LR", SLATE, "--"),
        "B": ("B: MiniLM + LR", AMBER, "-."),
        "C": ("C: MiniLM + 12 features", TEAL, "-"),
    }
    ax1.axvline(0.50, color="#8898a3", linestyle=":", linewidth=1.3, label="Prespecified cutoff (0.50)")
    ax1.fill_between(ts, curves["B"], curves["C"], where=curves["C"] >= curves["B"],
                     color=TEAL, alpha=0.10, interpolate=True)
    for s, (lbl, col, ls) in styles.items():
        ax1.plot(ts, curves[s], label=lbl, color=col, linestyle=ls, linewidth=2.1)

    vt = test_j["supplementary_val_threshold"]["systems"]
    offsets = {"A": (-108, 11), "B": (-48, -28), "C": (6, 10)}
    for s, (_, col, _) in styles.items():
        t_mar = vt[s]["val_threshold"]
        f1_mar = vt[s]["test"]["macro_f1"]
        ax1.scatter([t_mar], [f1_mar], s=70, color=col, marker="D",
                    edgecolors="white", linewidths=0.9, zorder=5)
        dx, dy = offsets[s]
        ax1.annotate(
            f"{s} (t={t_mar:.3g}: {f1_mar:.4f})",
            xy=(t_mar, f1_mar), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.1, fontweight="bold", color=col,
            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.9, "alpha": 0.75},
        )

    ax1.set_xlim(0.10, 0.90)
    ax1.set_ylim(0.58, 0.78)
    ax1.set_xlabel("Decision probability threshold t (diamonds = March-selected cutoffs)", color=INK)
    ax1.set_ylabel("April Test Macro-F1", color=INK)
    ax1.set_title("Operating-Point Sensitivity on April Test (N = 3,579)",
                  color=INK, fontweight="bold", pad=10)
    ax1.grid(linestyle=":", color=LIGHT)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, facecolor="white", edgecolor=LIGHT, fontsize=8.3, loc="lower center")
    _style(ax1)

    # Right: Simple comparison across our 3 Phase 2 settings (Primary, March cutoff, Equalized scaling)
    eq = test_j["supplementary_equalized_scaling"]["systems"]
    deltas = [
        test_j["delta_macro_f1_C_minus_B"] * 100,
        test_j["supplementary_val_threshold"]["delta_macro_f1_C_minus_B"] * 100,
        test_j["supplementary_equalized_scaling"]["delta_macro_f1_C_minus_B"] * 100,
    ]
    regimes = [
        f"Primary\n(cutoff 0.50)\nC−B: +{deltas[0]:.2f} pp",
        f"March-tuned\ncutoff\nC−B: +{deltas[1]:.2f} pp",
        f"Equalized scale\n(all features std)\nC−B: +{deltas[2]:.2f} pp",
    ]
    a_vals = [test_j["systems"]["A"]["test"]["macro_f1"], vt["A"]["test"]["macro_f1"]]
    b_vals = [test_j["systems"]["B"]["test"]["macro_f1"], vt["B"]["test"]["macro_f1"], eq["B"]["test"]["macro_f1"]]
    c_vals = [test_j["systems"]["C"]["test"]["macro_f1"], vt["C"]["test"]["macro_f1"], eq["C"]["test"]["macro_f1"]]

    x = np.arange(len(regimes))
    w = 0.25
    bars_a = ax2.bar(x[:2] - w, a_vals, w, label="A: TF-IDF + LR", color=SLATE)
    bars_b = ax2.bar(x + np.array([0.0, 0.0, -w / 2]), b_vals, w, label="B: MiniLM + LR", color="#8ab9c0")
    bars_c = ax2.bar(x + np.array([w, w, w / 2]), c_vals, w, label="C: MiniLM + 12 features", color=TEAL)

    for bars in (bars_a, bars_b, bars_c):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.0025, f"{h:.4f}",
                     ha="center", va="bottom", fontsize=7.9, color=INK, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(regimes)
    ax2.set_ylim(0.68, 0.785)
    ax2.set_ylabel("April Test Macro-F1", color=INK)
    ax2.set_title("April Macro-F1 Across Phase 2 Controls", color=INK, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle=":", color=LIGHT)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")
    _style(ax2)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out / "phase2_operating_point.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_cue_regularization_path(
    train_df: pd.DataFrame, cache_dir: Path, cfg: dict, out: Path
) -> None:
    """Cue weight stability across C grid + aligned C=100 family bars (train rows only)."""
    y_tr = train_df["label"].to_numpy()
    x_raw = load_neural_inputs(train_df, cache_dir, cfg, "C")
    x_tr = build_cue_scaler().fit_transform(x_raw)

    mat = np.zeros((len(CUE_NAMES), len(C_GRID)), dtype=float)
    for j, c_val in enumerate(C_GRID):
        clf = fit_lr(make_lr(c_val, cfg, int(cfg["random_seed"])), x_tr, y_tr)
        mat[:, j] = clf.coef_[0, -len(CUE_NAMES):]

    order = np.argsort(mat[:, -1])[::-1]
    mat_s = mat[order]
    names_s = [CUE_NAMES[i].replace("_", " ") for i in order]
    colors_s = [CUE_FAMILIES[CUE_NAMES[i]][1] for i in order]
    final_w = mat_s[:, -1]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]}, sharey=True
    )

    norm = TwoSlopeNorm(vmin=-0.12, vcenter=0.0, vmax=0.46)
    ax1.imshow(mat_s, cmap="RdBu", norm=norm, aspect="auto")
    for r in range(mat_s.shape[0]):
        for c in range(mat_s.shape[1]):
            v = mat_s[r, c]
            txt_col = "white" if v > 0.25 or v < -0.08 else INK
            ax1.text(c, r, f"{v:+.2f}", ha="center", va="center",
                     fontsize=8.5, color=txt_col, fontweight="bold")
    ax1.set_xticks(range(len(C_GRID)))
    ax1.set_xticklabels([f"C={g:g}" for g in C_GRID], fontsize=9)
    ax1.set_yticks(range(len(names_s)))
    ax1.set_yticklabels(names_s, fontsize=9.2)
    ax1.set_xlabel("Regularization strength C (Dec–Feb training rows only)", color=INK)
    ax1.set_title("Weight Stability Across C (11/12 Same Sign)",
                  color=INK, fontweight="bold", pad=10)
    ax1.tick_params(colors=INK)

    y_pos = np.arange(len(names_s))
    bars = ax2.barh(y_pos, final_w, color=colors_s, height=0.66, edgecolor="white")
    ax2.axvline(0.0, color=INK, linewidth=1.0)
    for bar, v in zip(bars, final_w, strict=True):
        offset = 0.012 if v >= 0 else -0.012
        ha = "left" if v >= 0 else "right"
        ax2.text(v + offset, bar.get_y() + bar.get_height() / 2, f"{v:+.3f}",
                 va="center", ha=ha, fontsize=8.6, color=INK, fontweight="bold")
    ax2.set_xlim(-0.14, 0.56)
    ax2.set_xlabel("Standardized LR Weight at March-Selected C = 100", color=INK)
    ax2.set_title("Selected System C Weights by Family",
                  color=INK, fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle=":", color=LIGHT)
    ax2.set_axisbelow(True)
    ax2.legend(handles=_family_handles(), frameon=True, facecolor="white",
               edgecolor=LIGHT, fontsize=8.3, loc="lower right")
    _style(ax2)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out / "phase2_feature_regularization_path.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_and_disagreements(test_j: dict, out: Path) -> None:
    """Simple at-a-glance A/B/C April confusion matrices + paired C vs B flips."""
    fig, axes = plt.subplots(
        1, 4, figsize=(12.4, 3.4), gridspec_kw={"width_ratios": [1, 1, 1, 1.25]}
    )
    titles = {"A": "A: TF-IDF", "B": "B: MiniLM", "C": "C: MiniLM + 12 Features"}
    for ax, s in zip(axes[:3], ("A", "B", "C"), strict=True):
        cm = np.array(test_j["systems"][s]["test"]["confusion_matrix"], dtype=int)
        row_pct = cm / cm.sum(axis=1, keepdims=True) * 100
        ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100)
        for r in range(2):
            for c in range(2):
                txt_col = "white" if row_pct[r, c] > 55 else INK
                ax.text(c, r, f"{cm[r, c]:,}\n({row_pct[r, c]:.1f}%)",
                        ha="center", va="center", color=txt_col, fontsize=8.8, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"], fontsize=8.8)
        ax.set_yticklabels(["True 0", "True 1"], fontsize=8.8)
        ax.set_title(f"{titles[s]}\nMacro-F1 = {test_j['systems'][s]['test']['macro_f1']:.4f}",
                     fontsize=9.6, color=INK, fontweight="bold", pad=6)

    ax = axes[3]
    d = test_j["disagreements_C_vs_B"]
    labels = ["C fixes\nB error", "C breaks\nB correct"]
    counts = [d["c_fixes_b"], d["c_breaks_b"]]
    bars = ax.bar(labels, counts, color=[GREEN, CORAL], width=0.52)
    for bar, cnt in zip(bars, counts, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, cnt + 4, f"{cnt}",
                ha="center", va="bottom", fontsize=10, fontweight="bold", color=INK)
    ax.set_ylim(0, max(counts) * 1.25)
    ax.set_ylabel("April test posts", color=INK)
    ax.set_title(f"Paired Disagreements (C vs. B)\nNet +{d['c_fixes_b'] - d['c_breaks_b']} correct posts",
                 fontsize=9.6, color=INK, fontweight="bold", pad=6)
    ax.grid(axis="y", linestyle=":", color=LIGHT)
    ax.set_axisbelow(True)
    _style(ax)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(out / "phase2_confusion_and_disagreements.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_annotator_and_cue_eda(
    audited: pd.DataFrame, train_df: pd.DataFrame, cache_dir: Path, cfg: dict, out: Path
) -> None:
    """EDA: 5-annotator consensus distribution + marginal cue lift on Dec-Feb train."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.0, 4.6), gridspec_kw={"width_ratios": [1.0, 1.25]}
    )

    def pos_votes(raw) -> int:
        arr = json.loads(raw) if isinstance(raw, str) else list(raw)
        return sum(1 for x in arr if float(x) >= 0.5)

    counts = audited["truth_judgments"].map(pos_votes).value_counts().reindex(range(6), fill_value=0)
    pcts = counts / len(audited) * 100
    bar_colors = [SLATE, SLATE, "#9aa8b0", "#68aeb5", TEAL, TEAL]
    bars = ax1.bar([f"{k}/5" for k in range(6)], counts.values, color=bar_colors, width=0.66)
    ax1.axvline(2.5, color=CORAL, linestyle="--", linewidth=1.3)
    ax1.axvspan(1.55, 3.45, color=AMBER, alpha=0.10, label="Borderline 3–2 splits (27.4% of corpus)")
    for bar, cnt, pct in zip(bars, counts.values, pcts.values, strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2, cnt + 110, f"{pct:.1f}%",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=INK)
    ax1.text(2.58, max(counts.values) * 0.92, "Majority\ncutoff →\nClickbait",
             fontsize=8.2, color=CORAL, fontweight="bold", va="top")
    ax1.set_ylim(0, max(counts.values) * 1.18)
    ax1.set_xlabel("Annotators rating post as clickbait (out of 5)", color=INK)
    ax1.set_ylabel("Audited Webis-17 posts", color=INK)
    ax1.set_title("5-Annotator Consensus (N = 18,679)", color=INK, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle=":", color=LIGHT)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, facecolor="white", edgecolor=LIGHT, fontsize=8.2, loc="upper right")
    _style(ax1)

    x_raw = load_neural_inputs(train_df, cache_dir, cfg, "C")
    x_tr = build_cue_scaler().fit_transform(x_raw)
    cues_s = x_tr[:, -len(CUE_NAMES):]
    cb = train_df["label"].to_numpy() == 1
    diffs = cues_s[cb].mean(axis=0) - cues_s[~cb].mean(axis=0)
    order = np.argsort(diffs)
    names_s = [CUE_NAMES[i].replace("_", " ") for i in order]
    vals_s = diffs[order]
    cols_s = [CUE_FAMILIES[CUE_NAMES[i]][1] for i in order]

    y_pos = np.arange(len(names_s))
    bars2 = ax2.barh(y_pos, vals_s, color=cols_s, height=0.66, edgecolor="white")
    ax2.axvline(0.0, color=INK, linewidth=1.0)
    for bar, v in zip(bars2, vals_s, strict=True):
        offset = 0.015 if v >= 0 else -0.015
        ha = "left" if v >= 0 else "right"
        ax2.text(v + offset, bar.get_y() + bar.get_height() / 2, f"{v:+.2f} SD",
                 va="center", ha=ha, fontsize=8.3, color=INK, fontweight="bold")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names_s, fontsize=8.9)
    ax2.set_xlim(-0.16, 0.72)
    ax2.set_xlabel("Clickbait minus Non-clickbait mean (standard deviations, Dec–Feb train)", color=INK)
    ax2.set_title("Marginal Linguistic Feature Separation Before Modeling", color=INK, fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle=":", color=LIGHT)
    ax2.set_axisbelow(True)
    ax2.legend(handles=_family_handles(), frameon=True, facecolor="white",
               edgecolor=LIGHT, fontsize=8.2, loc="lower right")
    _style(ax2)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out / "phase2_annotator_and_feature_eda.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = repo_root()
    cfg = load_config()
    test_j = json.loads((root / "results/test/abc_temporal_main_test.json").read_text(encoding="utf-8"))
    preds = pd.read_parquet(root / "results/test/runs/abc_temporal_main_test_predictions.parquet")
    posts = pd.read_parquet(root / "data/processed_v5/posts.parquet")
    audited = posts[~posts["boundary_excluded"]].copy()
    split = json.loads((root / "data/splits_v5/temporal_main.json").read_text(encoding="utf-8"))
    train_df = posts.set_index("post_id").loc[split["train_ids"]].reset_index()
    cache_dir = root / "cache/embeddings"

    out = root / "results/test/figures"
    out.mkdir(parents=True, exist_ok=True)

    plot_operating_point(test_j, preds, out)
    plot_cue_regularization_path(train_df, cache_dir, cfg, out)
    plot_confusion_and_disagreements(test_j, out)
    plot_annotator_and_cue_eda(audited, train_df, cache_dir, cfg, out)

    for p in sorted(out.glob("*.png")):
        print(f"Wrote {p.relative_to(root)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
