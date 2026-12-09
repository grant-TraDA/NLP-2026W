"""Copy review decisions from review sheets back to the candidate files.

Usage: python scripts/apply_review.py [--sheet data/interim/review.xlsx ...]
"""
import argparse

import pandas as pd

from src.periods import ROOT

OTHER = ["B", "C", "D", "E", "F", "G", "H"]  # versions besides A
YES, NO = {"A", "YES", "Y", "TAK", "T", "1"}, {"NO", "N", "NIE", "0"}


def decisions(path) -> pd.DataFrame:
    sheets = pd.read_excel(path, sheet_name=None, dtype=str)
    df = pd.concat([d for d in sheets.values() if "cand_file" in d], ignore_index=True)
    if "choice" not in df and "keep" in df:  # older sheets
        df["choice"] = df["keep"]
    for c in ("choice", "corrected_text", *OTHER):
        df[c] = df.get(c, pd.Series("", index=df.index)).fillna("").astype(str).str.strip()
    df["choice"] = df["choice"].str.upper()
    return df[(df["choice"] != "") | (df["corrected_text"] != "")]


def apply(dec: pd.DataFrame) -> dict:
    counts = {}
    for name, g in dec.groupby("cand_file"):
        path = ROOT / "data/interim" / name
        cand = pd.read_csv(path, dtype={"keep": str})
        for r in g.itertuples():
            row = int(float(r.cand_row))
            text = r.corrected_text or (getattr(r, r.choice) if r.choice in OTHER else "")
            if text:
                cand.at[row, "text"] = text
                cand.at[row, "keep"] = "1"
                if "main_title" in cand:
                    cand.at[row, "main_title"] = ""  # use the chosen text as it is
            elif r.choice in YES | NO:
                cand.at[row, "keep"] = "1" if r.choice in YES else "0"
        cand.to_csv(path, index=False, encoding="utf-8-sig")
        counts[name] = len(g)
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", nargs="+", default=[ROOT / "data/interim/review.xlsx"])
    args = ap.parse_args()
    dec = pd.concat([decisions(p) for p in args.sheet], ignore_index=True)
    print(f"{len(dec)} decisions:", dec["choice"].value_counts().to_dict(),
          f"corrected texts: {(dec['corrected_text'] != '').sum()}")
    for name, n in apply(dec).items():
        print(f"  {name}: {n} rows updated")
    print("next: python scripts/select_headlines.py && python scripts/make_batches.py --allow-review")


if __name__ == "__main__":
    main()
