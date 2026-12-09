"""Single entry point:  python -m poc.run [--n 30] [--seed 42] [--findings]

Pipeline: Anthology XML -> stratified sample -> PDF cache -> text -> rules -> outputs/
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from .anthology import population, stratified_sample
from .data_preparation.config import DEFAULT_N_PER_EDITION, DEFAULT_SEED, OUT_DIR, DIMENSIONS
from .data_preparation.download import fetch_all
from .data_preparation.extract import EXTRACTORS, extract_cached
from .report import plot, summarize, summary_markdown, suspects
from .rules import score_document
from .eda import run_eda


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=DEFAULT_N_PER_EDITION, help="papers per edition (and track)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--findings", action="store_true", help="also sample Findings of NAACL")
    ap.add_argument("--extractor", choices=list(EXTRACTORS), default="pypdf")
    ap.add_argument("--workers", type=int, default=4, help="parallel downloads")
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--eda", action="store_true", help="run EDA module after scoring")
    ap.add_argument("--gold", default=None, help="optional gold annotations CSV for EDA")
    args = ap.parse_args(argv)

    t0 = time.time()
    from pathlib import Path
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pop = population(include_findings=args.findings)
    sample = stratified_sample(pop, args.n, args.seed)
    print(f"[1/4] population={len(pop)} papers, sample={len(sample)} (n={args.n}/edition, seed={args.seed})")

    pdfs = fetch_all(sample, workers=args.workers)
    missing = [k for k, v in pdfs.items() if v is None]
    print(f"[2/4] PDFs cached: {len(sample) - len(missing)}/{len(sample)}" + (f" missing={missing}" if missing else ""))

    extractor = EXTRACTORS[args.extractor]()
    rows = []
    for p in sample:
        path = pdfs.get(p.anthology_id)
        base = p.to_dict()
        if path is None:
            rows.append({**base, "status": "download_failed"})
            continue
        try:
            doc = extract_cached(extractor, p.anthology_id, path)
            rows.append({**base, "status": "ok", **score_document(doc)})
        except Exception as e:  # keep going; report the failure in the CSV
            rows.append({**base, "status": f"extract_failed: {e}"})
    df = pd.DataFrame(rows)
    ok = df[df["status"] == "ok"].copy()
    print(f"[3/4] scored {len(ok)}/{len(df)} papers with extractor={extractor.name}")

    df.to_csv(out / "papers.csv", index=False, encoding="utf-8")
    summ = summarize(ok, by=("year",))
    summ.to_csv(out / "summary_by_year.csv", index=False)
    if args.findings:
        summarize(ok, by=("year", "track")).to_csv(out / "summary_by_year_track.csv", index=False)
    md = summary_markdown(summ)
    (out / "summary.md").write_text(md + "\n", encoding="utf-8")
    plot(summarize(ok[ok["track"] == "main"], by=("year",)), out / "compliance_by_year.png",
         title_suffix=" (main conference)")
    sus = suspects(ok)
    sus.to_csv(out / "suspects.csv", index=False)
    (out / "run_meta.json").write_text(json.dumps(
        {"n_per_edition": args.n, "seed": args.seed, "findings": args.findings,
         "extractor": extractor.name, "n_population": len(pop), "n_sample": len(sample),
         "n_scored": len(ok), "dimensions": DIMENSIONS}, indent=2), encoding="utf-8")

    if args.eda:
        run_eda(
            papers_csv=out / "papers.csv",
            out_dir=out / "eda",
            extractor_name=extractor.name,
            include_findings=args.findings,
            gold_csv=Path(args.gold) if args.gold else None,
        )

    print("[4/4] outputs written to", out)
    print(md)
    print(f"suspect papers flagged: {len(sus)}  |  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
