"""Make annotation batches (xlsx), the sign-up sheet and the team key.

Usage: python scripts/make_batches.py --allow-review
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd

from src.annotation.batches import BatchPlan, annotation_sheet, make_batches
from src.annotation.documents import write_docx, write_txt
from src.annotation.sheet import write_sheet
from src.periods import ROOT, load_config

KEY_COLUMNS = ["item_id", "text", "period", "newspaper", "date", "source", "license",
               "extraction", "group", "annotators", "id"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headlines", default=ROOT / "data/processed/headlines.csv")
    ap.add_argument("--out", default=ROOT / "data/batches")
    ap.add_argument("--config", default="annotation.yaml",
                    help="file in config/ (e.g. annotation_pilot.yaml)")
    ap.add_argument("--allow-review", action="store_true",
                    help="keep headlines flagged needs_review (default: drop them)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    plan = BatchPlan.from_config(cfg)
    print(f"{plan.n_students} batches x {plan.per_hour} headlines, k={plan.k} "
          f"-> {plan.n_required} distinct headlines needed")

    df = pd.read_csv(args.headlines)
    if "needs_review" in df and not args.allow_review:
        df = df[~df["needs_review"].astype(bool)]
    print("available per period:", df["period"].value_counts().to_dict())

    batches, key = make_batches(df, plan, seed=cfg["seed"])
    out = Path(args.out)
    send = out / "do_rozeslania"
    send.mkdir(parents=True, exist_ok=True)
    width = max(3, len(str(plan.n_students)))
    for a, batch in batches.items():
        sheet = annotation_sheet(batch, cfg["labels"], cfg["flags"])
        name = f"paczka_{a:0{width}d}"
        write_sheet(send / f"{name}.xlsx", a, sheet, cfg["labels"], cfg["flags"])
        write_docx(send / f"{name}.docx", a, batch)
        write_txt(send / f"{name}.txt", a, batch)

    guide = ROOT / "annotation/instrukcja.pdf"
    if guide.exists():
        shutil.copy(guide, send / "instrukcja.pdf")
    pd.DataFrame({"paczka": [f"paczka_{a:0{width}d}" for a in batches],
                  "zajęta (wpisz X)": "", "format (xlsx/docx/txt)": "", "oddana (X)": ""}) \
        .to_excel(send / "zapisy.xlsx", index=False)

    key = key[[c for c in KEY_COLUMNS if c in key.columns]].rename(columns={"item_id": "id_naglowka",
                                                                           "id": "id_korpusu"})
    key.to_csv(out / "klucz.csv", index=False, encoding="utf-8-sig")
    key.to_excel(out / "klucz.xlsx", index=False)
    print(f"wrote {len(batches)} batches to {send} and the key to {out / 'klucz.xlsx'}")
    print("selected per period:", key["period"].value_counts().to_dict())


if __name__ == "__main__":
    main()
