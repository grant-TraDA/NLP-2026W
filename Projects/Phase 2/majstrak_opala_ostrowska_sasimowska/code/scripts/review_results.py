"""How good was the automatic headline (detection + OCR), judged by the manual review.

Writes reports/review/: summary.csv (per period), error_types.csv (rejected or replaced
automatic texts by type) and error_examples.csv (public-domain periods only).

Usage: python scripts/review_results.py REVIEW.xlsx [--examples 4]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.ocr.cer import cer, edit_distance, normalize
from src.periods import ROOT

VERSIONS = list("BCDEFGH")
ERROR_TYPES = {
    "junk": "not a headline (notice, advert, masthead, article text)",
    "subtitle": "title needed its subtitle (B)",
    "cut": "headline cut short; smaller lines below belong to it (C, F)",
    "block": "only the whole OCR block was right (D)",
    "kicker": "kicker line above the title was missing (E)",
    "split": "headline split into separate OCR blocks (G)",
    "ocr": "right boundaries, OCR errors fixed by hand (typed, CER < 0.3)",
    "retyped": "typed by hand, boundaries and text wrong (typed, CER >= 0.3)",
    "web_title": "link text cut or with labels; article title used (B-D, web)",
}
PUBLIC = {"1918-39", "1939-45"}  # only public-domain text is quoted
OUT = ROOT / "reports/review"


def read_review(path: Path) -> pd.DataFrame:
    rows = []
    for name, d in pd.read_excel(path, sheet_name=None, dtype=str).items():
        if "choice" not in d:
            continue
        d = d.fillna("").assign(period=name)
        d["ch"] = d["choice"].str.strip().str.upper()
        d["cor"] = d["corrected_text"].str.strip()
        rows.append(d)
    df = pd.concat(rows, ignore_index=True)
    df["final"] = [r["cor"] or ("" if r["ch"] == "NO" else r[r["ch"]] if r["ch"] in VERSIONS and r[r["ch"]]
                                else r["A"]) for _, r in df.iterrows()]
    df["type"] = df.apply(error_type, axis=1)
    return df


def error_type(r) -> str | None:
    if r["cor"]:
        return "ocr" if cer(r["cor"], r["A"]) < 0.3 else "retyped"
    if r["ch"] == "NO":
        return "junk"
    if r["cand_file"] in ("gdelt_candidates.csv", "web_candidates.csv") and r["ch"] in {"B", "C", "D", "E"}:
        return "web_title"
    return {"B": "subtitle", "C": "cut", "F": "cut", "D": "block", "E": "kicker", "G": "split"}.get(r["ch"])


def period_summary(d: pd.DataFrame, rng) -> dict:
    """Shares of review decisions and the character error of the automatic text (A)
    against the final text, for kept headlines."""
    typed = d["cor"] != ""
    junk = (d["ch"] == "NO") & ~typed
    other = ~typed & d["ch"].isin(VERSIONS)
    kept = d[~junk]
    errors = np.array([edit_distance(normalize(f), normalize(a)) for f, a in zip(kept["final"], kept["A"])])
    lengths = np.array([max(len(normalize(f)), 1) for f in kept["final"]])
    boot = [errors[i].sum() / lengths[i].sum() for i in rng.integers(0, len(errors), (1000, len(errors)))]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"rows": len(d), "not_headline": junk.mean(), "a_correct": (~typed & ~junk & ~other).mean(),
            "other_version": other.mean(), "typed": typed.mean(), "kept_identical": (errors == 0).mean(),
            "char_error": errors.sum() / lengths.sum(), "char_error_lo": lo, "char_error_hi": hi}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sheet", type=Path)
    ap.add_argument("--examples", type=int, default=4, help="examples per error type")
    args = ap.parse_args()
    rng = np.random.default_rng(2026)
    df = read_review(args.sheet)
    periods = list(dict.fromkeys(df["period"]))

    summary = pd.DataFrame([{"period": p, **period_summary(df[df["period"] == p], rng)} for p in periods])
    types = df.assign(type=df["type"].fillna("none")).pivot_table(
        index="type", columns="period", values="A", aggfunc="size", fill_value=0)
    types = types.reindex([t for t in [*ERROR_TYPES, "none"] if t in types.index])[periods]
    types.insert(0, "description", [ERROR_TYPES.get(t, "automatic text kept as it is") for t in types.index])
    examples = pd.concat([g.sample(min(args.examples, len(g)), random_state=1)
                          for _, g in df[df["type"].notna() & df["period"].isin(PUBLIC)].groupby("type")])
    examples = examples.sort_values("type", key=lambda t: t.map(list(ERROR_TYPES).index), kind="stable")
    examples = examples[["type", "period", "A", "final"]].rename(columns={"A": "automatic"})

    OUT.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(OUT / "summary.csv", index=False)
    types.to_csv(OUT / "error_types.csv")
    examples.to_csv(OUT / "error_examples.csv", index=False, encoding="utf-8")
    print(summary.round(3).to_string(index=False), "\n")
    print(types.drop(columns="description").to_string())
    print("->", OUT)


if __name__ == "__main__":
    main()
