"""RQ1 with issues as the resampling unit, from the released labels (no private data needed).

Reads data/labels/labels_per_headline.csv (yes / no / unreadable labels per headline) and
prints three tables:

1. per annotation round and period: the share of headlines with a clickbait majority (a tie
   counts half) with a 95% bootstrap CI over issues (the resampling unit of the report) and
   over headlines, the soft share of "yes" labels, and Krippendorff's alpha;
2. the period contrasts within one annotator group (difference in majority share, 95% CI
   over issues, and the difference in soft share, which must have the same sign);
3. robustness of the 1918-39 vs 1939-45 contrast: only headlines with at least five labels,
   and leaving out one interwar newspaper at a time.

Headlines need at least two yes/no labels. Tables 1-2 are also written to reports/annotation/
(rq1_rates_by_issue.csv, rq1_contrasts_by_issue.csv). scripts/clickbait_rates.py gives the same
rates with CIs over headlines.

Usage: python scripts/rq1_contrasts.py [--seed 2026] [--n-boot 2000]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.annotation.agreement import krippendorff_alpha
from src.annotation.rates import boot_means, ci, issue_key, majority
from src.periods import ROOT

PERIODS = {"interwar": "1918-39", "occupation": "1939-45", "prl": "1945-89", "post1989": "1989-now"}
MEDIUM = {"rzeczpospolita": "print", "gdelt": "web", "wayback": "web"}


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["yes"] + df["no"] >= 2].copy()
    df["majority"], df["soft"] = majority(df["yes"], df["no"])
    df["issue"] = [issue_key(s, d, n) for s, d, n in zip(df["source"], df["date"], df["newspaper"])]
    kind = df["source"].astype(str).str.extract(r"^(rzeczpospolita|gdelt)", expand=False)
    kind = kind.fillna(df["source"].astype(str).str.contains("web.archive.org").map({True: "wayback"}))
    df["medium"] = kind.map(MEDIUM)
    return df


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def rate_rows(df: pd.DataFrame, rng, n_boot: int) -> pd.DataFrame:
    groups = [((r, PERIODS[p]), g) for (r, p), g in df.groupby(["round", "period"], sort=False)]
    post = df[(df["round"] == "team") & (df["period"] == "post1989")]
    groups += [(("team", f"1989-now ({m})"), g) for m, g in post.groupby("medium")]
    rows = []
    for (rnd, period), g in groups:
        m = g["majority"].to_numpy()
        lo, hi = ci(boot_means(m, g["issue"], rng, n_boot))
        hlo, hhi = ci(boot_means(m, None, rng, n_boot))
        units = {i: [1] * y + [0] * n for i, (y, n) in enumerate(zip(g["yes"], g["no"]))}
        rows.append({"round": rnd, "period": period, "headlines": len(g), "issues": g["issue"].nunique(),
                     "majority": m.mean(), "ci_issues_lo": lo, "ci_issues_hi": hi,
                     "ci_headlines_lo": hlo, "ci_headlines_hi": hhi, "soft": g["soft"].mean(),
                     "alpha": krippendorff_alpha(units)})
    return pd.DataFrame(rows)


def contrast(a: pd.DataFrame, b: pd.DataFrame, rng, n_boot: int) -> dict:
    da = boot_means(a["majority"], a["issue"], rng, n_boot)
    db = boot_means(b["majority"], b["issue"], rng, n_boot)
    lo, hi = ci(da - db)
    return {"diff": a["majority"].mean() - b["majority"].mean(), "ci_issues_lo": lo, "ci_issues_hi": hi,
            "soft_diff": a["soft"].mean() - b["soft"].mean()}


def contrast_rows(df: pd.DataFrame, rng, n_boot: int) -> pd.DataFrame:
    cls, team = df[df["round"] == "class"], df[df["round"] == "team"]
    inter, occ = cls[cls["period"] == "interwar"], cls[cls["period"] == "occupation"]
    prl, post = team[team["period"] == "prl"], team[team["period"] == "post1989"]
    pairs = [("class", "1918-39 minus 1939-45", inter, occ),
             ("team", "1989-now minus 1945-89", post, prl),
             ("team", "1989-now print minus 1945-89", post[post["medium"] == "print"], prl),
             ("team", "1989-now web minus 1945-89", post[post["medium"] == "web"], prl)]
    return pd.DataFrame([{"round": r, "contrast": name, **contrast(a, b, rng, n_boot)}
                         for r, name, a, b in pairs])


def robustness_rows(df: pd.DataFrame, rng, n_boot: int) -> pd.DataFrame:
    cls = df[df["round"] == "class"]
    occ = cls[cls["period"] == "occupation"]
    inter = cls[cls["period"] == "interwar"]
    five = cls[cls["yes"] + cls["no"] >= 5]
    rows = [{"check": "headlines with >= 5 labels",
             **contrast(five[five["period"] == "interwar"], five[five["period"] == "occupation"], rng, n_boot)}]
    for paper in sorted(inter["newspaper"].unique()):
        rows.append({"check": f"1918-39 without {paper}",
                     **contrast(inter[inter["newspaper"] != paper], occ, rng, n_boot)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, default=ROOT / "data/labels/labels_per_headline.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/annotation")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    df = load(args.labels)

    rates = rate_rows(df, rng, args.n_boot)
    print("| round | period | headlines | issues | clickbait by majority, % (95% CI over issues) "
          "| 95% CI over headlines | soft share, % | alpha |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rates.itertuples():
        print(f"| {r.round} | {r.period} | {r.headlines} | {r.issues} | {pct(r.majority)} "
              f"({pct(r.ci_issues_lo)}-{pct(r.ci_issues_hi)}) | {pct(r.ci_headlines_lo)}-{pct(r.ci_headlines_hi)} "
              f"| {pct(r.soft)} | {r.alpha:.3f} |")

    contrasts = contrast_rows(df, rng, args.n_boot)
    print("\n| round | contrast | difference, points (95% CI over issues) | soft-share difference |")
    print("|---|---|---|---|")
    for c in contrasts.itertuples():
        print(f"| {c.round} | {c.contrast} | {100 * c.diff:+.1f} ({100 * c.ci_issues_lo:+.1f} to "
              f"{100 * c.ci_issues_hi:+.1f}) | {100 * c.soft_diff:+.1f} |")

    robust = robustness_rows(df, rng, args.n_boot)
    print("\n| robustness of 1918-39 minus 1939-45 (class) | difference, points (95% CI over issues) |")
    print("|---|---|")
    for c in robust.itertuples():
        print(f"| {c.check} | {100 * c.diff:+.1f} ({100 * c.ci_issues_lo:+.1f} to {100 * c.ci_issues_hi:+.1f}) |")

    args.out.mkdir(parents=True, exist_ok=True)
    rates.round(4).to_csv(args.out / "rq1_rates_by_issue.csv", index=False)
    pd.concat([contrasts, robust.rename(columns={"check": "contrast"}).assign(round="class")]) \
        .round(4).to_csv(args.out / "rq1_contrasts_by_issue.csv", index=False)


if __name__ == "__main__":
    main()
