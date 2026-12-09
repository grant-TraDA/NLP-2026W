"""Figures of the corpus and the pipeline (reports/figures/).

Usage: python scripts/make_figures.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from select_headlines import auto_ok, load
from src.periods import ROOT

OUT = ROOT / "reports/figures"
PERIODS = ["interwar", "occupation", "prl", "post1989"]
LABEL = {"interwar": "1918–39\ninterwar market", "occupation": "1939–45\noccupation",
         "prl": "1945–89\nPRL censorship", "post1989": "1989–now\nmarket / feed"}
SHORT = {"interwar": "1918–39", "occupation": "1939–45", "prl": "1945–89", "post1989": "1989–now"}
COLOR = {"interwar": "#2a78d6", "occupation": "#eb6834", "prl": "#1baf7a", "post1989": "#eda100"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def title(ax, text, sub=None):
    ax.set_title(text, loc="left", fontsize=14, fontweight="bold", color=INK, pad=22 if sub else 10)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=10, color=INK2, va="bottom")


def candidates() -> pd.DataFrame:
    meta = pd.read_csv(ROOT / "data/raw/harvest.csv").set_index("object_id")["period"]
    alto = load("alto_candidates.csv", "object_id", "Polona ALTO")
    alto["period"] = alto["object_id"].map(meta)
    parts = [alto, load("pdf_candidates.csv", "edition", "Głos Wielkopolski PDF", "prl"),
             load("rz_candidates.csv", "date", "Rzeczpospolita corpus", "post1989"),
             load("web_candidates.csv", "page_id", "Wayback home pages", "post1989"),
             load("gdelt_candidates.csv", "page_id", "GDELT home pages", "post1989")]
    df = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    df["auto"] = [auto_ok(t, c) for t, c in zip(df["text"].astype(str), df["conf"])]
    return df


def bootstrap(x: np.ndarray, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def fig_coverage(h: pd.DataFrame):
    rows = [("Polona: Robotnik, ABC, Dobry Wieczór", "interwar", h[h.period == "interwar"]),
            ("Polona: Nowy Kurier Warszawski", "occupation", h[h.period == "occupation"]),
            ("WBC: Głos Wielkopolski", "prl", h[h.period == "prl"]),
            ("Rzeczpospolita corpus", "post1989", h[h.extraction == "rzeczpospolita"]),
            ("Wayback: news home pages", "post1989", h[h.extraction == "wayback"]),
            ("GDELT: news home pages", "post1989", h[h.extraction == "gdelt"])]
    fig, ax = plt.subplots(figsize=(12, 4.2))
    rng = np.random.default_rng(1)
    for i, (name, per, d) in enumerate(rows):
        dates = pd.to_datetime(d["date"].str[:10], errors="coerce").dropna()
        years = dates.dt.year + dates.dt.dayofyear / 366
        ax.scatter(years, np.full(len(years), -i) + rng.uniform(-0.18, 0.18, len(years)),
                   s=10, color=COLOR[per], alpha=0.55, linewidths=0)
        ax.text(1916.5, -i, name, ha="right", va="center", fontsize=10)
    ax.axvspan(1985.5, 1993, color=GRID, alpha=0.6, lw=0)
    ax.text(1985.8, 0.75, "no open source 1985–92", ha="left", va="center", fontsize=9, color=INK2,
            bbox=dict(fc=SURFACE, ec="none", pad=1.5))
    for b in [1918.9, 1939.7, 1945.4, 1989.4]:
        ax.axvline(b, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.set_xlim(1917, 2027)
    ax.set_ylim(-len(rows) + 0.4, 1.4)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("publication date of the sampled headlines")
    title(ax, f"Where the {len(h):,} headlines come from",
          "one dot = one selected headline; dashed lines = regime boundaries")
    save(fig, "fig2_coverage.png")


def fig_funnel(c: pd.DataFrame, h: pd.DataFrame):
    stages = {"candidates": c.groupby("period").size(),
              "passed automatic filters": c[c.auto].groupby("period").size(),
              "selected for annotation": h.groupby("period").size()}
    shades = ["#bcd3f2", "#6fa0e3", "#2a78d6"]
    fig, ax = plt.subplots(figsize=(12, 4.2))
    x = np.arange(len(PERIODS))
    bw = 0.26
    for j, ((name, s), col) in enumerate(zip(stages.items(), shades)):
        vals = [int(s.get(p, 0)) for p in PERIODS]
        bars = ax.bar(x + (j - 1) * (bw + 0.02), vals, bw, color=col, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 25, f"{v}", ha="center", fontsize=9, color=INK2)
    ax.set_xticks(x, [LABEL[p] for p in PERIODS])
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel("headlines")
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=10)
    title(ax, "From candidates to the annotation set",
          "automatic filters: text confidence ≥ 0.85, starts with a capital, no page furniture, "
          "no private person + crime")
    save(fig, "fig3_funnel.png")


def fig_length(h: pd.DataFrame):
    words = h["text"].str.split().str.len()
    fig, ax = plt.subplots(figsize=(12, 4.2))
    data = [words[h.period == p].values for p in PERIODS]
    parts = ax.violinplot(data, positions=range(4), widths=0.8, showextrema=False)
    for body, p in zip(parts["bodies"], PERIODS):
        body.set_facecolor(COLOR[p])
        body.set_edgecolor(SURFACE)
        body.set_alpha(0.8)
    for i, d in enumerate(data):
        q1, med, q3 = np.percentile(d, [25, 50, 75])
        ax.vlines(i, q1, q3, color=INK, lw=3)
        ax.scatter(i, med, color=SURFACE, s=30, zorder=3, edgecolors=INK, linewidths=1.2)
        ax.text(i + 0.12, med, f"median {med:.0f}", va="center", fontsize=10)
    ax.set_xticks(range(4), [LABEL[p] for p in PERIODS])
    ax.set_ylabel("words per headline")
    ax.set_ylim(0, min(40, words.max() + 2))
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    title(ax, "Headline length per period (EDA)", "violin = distribution, bar = interquartile range")
    save(fig, "fig4_length.png")


CUES = {
    "question mark": r"\?",
    "exclamation mark": r"!",
    "forward-reference start\n(To, Tak, Oto, Dlaczego, Jak…)": r"^(?:To|Tak|Oto|Dlaczego|Jak|Co|Kto|Czy|Ten|Ta|Te|Taki|Taka|Takie)\b",
    "reader address\n(sprawdź, zobacz, ty, wy…)": r"(?i)\b(?:sprawdź|zobacz|poznaj|dowiedz|przeczytaj|ty|twój|twoja|twoje|wy|wasz|wasza|musisz|możesz|obywatele|towarzysze|rodacy)\b",
}


def cue_table(h: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cue, pat in CUES.items():
        hit = h["text"].str.contains(pat, regex=True).astype(float)
        for p in PERIODS:
            m, lo, hi = bootstrap(hit[h.period == p].values)
            rows.append({"cue": cue, "period": p, "rate": m, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def fig_cues(h: pd.DataFrame):
    t = cue_table(h)
    t.assign(cue=t.cue.str.replace("\n", " ")).to_csv(OUT / "cue_rates.csv", index=False)
    fig, ax = plt.subplots(figsize=(12, 4.6))
    cues = list(CUES)
    x = np.arange(len(cues))
    bw = 0.19
    for j, p in enumerate(PERIODS):
        d = t[t.period == p].set_index("cue").loc[cues]
        xs = x + (j - 1.5) * (bw + 0.015)
        ax.bar(xs, d.rate * 100, bw, color=COLOR[p], label=SHORT[p])
        ax.errorbar(xs, d.rate * 100, yerr=[(d.rate - d.lo) * 100, (d.hi - d.rate) * 100],
                    fmt="none", ecolor=INK, elinewidth=1, capsize=2)
    ax.set_xticks(x, cues)
    ax.set_ylabel("% of headlines")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=4, loc="upper right", fontsize=10)
    title(ax, "Preliminary: surface clickbait cues per period (n = 500 each)",
          "keyword heuristics, not annotations; error bars = 95% bootstrap CI")
    save(fig, "fig5_cues.png")


def fig_quality(c: pd.DataFrame):
    by = c.groupby("extraction").agg(share=("conf", lambda s: (s >= 0.85).mean()), n=("conf", "size"))
    by = by.sort_values("share")
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.barh(by.index, by.share * 100, color="#2a78d6", height=0.55)
    for i, (share, n) in enumerate(zip(by.share, by.n)):
        ax.text(share * 100 + 1, i, f"{share * 100:.0f}%  (n = {n})", va="center", fontsize=10)
    ax.set_xlim(0, 110)
    ax.set_xlabel("% of candidates with text confidence ≥ 0.85")
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    title(ax, "Text quality by source", "confidence = share of known words × share of normal characters")
    save(fig, "fig6_quality.png")


def fig_detection():
    pages = [("1cd2b7cc-5523-4421-9814-79952b4b155d_p0.jpg", "Nowy Kurier Warszawski, 7.12.1940"),
             ("b0314ad2-1c0a-427b-8f61-d59453b1c44b_p0.jpg", "Dobry Wieczór!, 7.03.1933")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 7.2))
    for ax, (f, cap) in zip(axes, pages):
        path = ROOT / "data/interim/viz/alto_line" / f
        img = Image.open(path)
        w, hgt = img.size
        ax.imshow(img.crop((0, 0, w, int(hgt * 0.62))))
        ax.set_title(cap, fontsize=11, color=INK2)
        ax.axis("off")
    fig.suptitle("Headline detection from the library OCR layout (red boxes)", x=0.02, ha="left",
                 fontsize=14, fontweight="bold")
    save(fig, "fig7_detection.png")


def main():
    h = pd.read_csv(ROOT / "data/processed/headlines.csv")
    c = candidates()
    fig_coverage(h)
    fig_funnel(c, h)
    fig_length(h)
    fig_cues(h)
    fig_quality(c)
    fig_detection()


if __name__ == "__main__":
    main()
