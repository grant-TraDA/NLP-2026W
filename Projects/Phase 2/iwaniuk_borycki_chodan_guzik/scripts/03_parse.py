"""Step 3: parse the PDFs of a sample into data/interim/parsed/ (cached, gitignored) and write
per-paper parse-quality diagnostics.

Outputs: results/parse/<split>_parse_diagnostics.csv (one row per paper: pages, chars, words,
chars/page, replacement/non-alphanumeric shares, Abstract/References/Limitations/appendix detection,
section-heading count, checklist removal, parse_flag) and results/parse/<split>_parse_summary.json.
"""

import _bootstrap  # noqa: F401  (puts src/ on sys.path)

import argparse
from collections import Counter

from emnlp_audit import paths
from emnlp_audit.files import load_sample, write_csv, write_json
from emnlp_audit.parsing import diagnostics as dg
from emnlp_audit.parsing.pdf_parser import PARSER_VERSION, parse_paper
from emnlp_audit.runtime import measure_stage

FIELDS = ["anthology_id", "year", "track", "parse_flag", "parse_suspect", "parse_warnings", "parse_status", "parser",
          "pages_pdf", "pages_kept", "chars", "words", "chars_per_page", "n_near_empty_pages", "frac_replacement_char", "frac_non_alnum",
          "frac_wordlike_tokens", "frac_stopword_tokens", "has_abstract", "has_references", "n_section_headings", "has_limitations_heading",
          "has_appendix", "checklist_stripped", "checklist_start_page", "checklist_chars_removed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="pilot_14")
    parser.add_argument("--no-cache", action="store_true", help="re-parse even if a cached parse exists")
    args = parser.parse_args()

    papers = load_sample(args.split)
    rows, n_fresh = [], 0
    with measure_stage("parse", args.split, out_dir=None, n_items=len(papers), parser=PARSER_VERSION) as rec:
        for paper in papers:
            parsed = parse_paper(paper, use_cache=not args.no_cache)
            n_fresh += not parsed.pop("_from_cache", False)
            d = parsed.get("diagnostics") or dg.compute_diagnostics(parsed)
            rows.append({"anthology_id": paper["anthology_id"], "year": paper["year"], "track": paper["track"],
                         **{k: d.get(k, "") for k in FIELDS if k not in ("anthology_id", "year", "track")}})
            if d["parse_flag"] != "ok":
                print(f"[{d['parse_flag']}] {paper['anthology_id']}: {d['parse_warnings']}")
        flags = Counter(r["parse_flag"] for r in rows)
        rec["parse_flag_counts"] = dict(flags)
        rec["total_pages"] = sum(int(r["pages_pdf"] or 0) for r in rows)
        rec["work_items"] = n_fresh  # papers actually parsed (not served from the cache)

    out_csv = paths.PARSE_RESULTS_DIR / f"{args.split}_parse_diagnostics.csv"
    write_csv(out_csv, rows, FIELDS)
    write_json(paths.PARSE_RESULTS_DIR / f"{args.split}_parse_summary.json", {
        "split": args.split,
        "parser": PARSER_VERSION,
        "n_papers": len(rows),
        "parse_flag_counts": dict(flags),
        "n_suspect": sum(1 for r in rows if r["parse_suspect"]),
        "thresholds": {"MIN_CHARS": dg.MIN_CHARS, "MIN_CHARS_PER_PAGE": dg.MIN_CHARS_PER_PAGE,
                       "MAX_REPLACEMENT_FRAC": dg.MAX_REPLACEMENT_FRAC, "MAX_NON_ALNUM_FRAC": dg.MAX_NON_ALNUM_FRAC,
                       "MIN_WORDLIKE_FRAC": dg.MIN_WORDLIKE_FRAC,
                       "MIN_STOPWORD_FRAC": dg.MIN_STOPWORD_FRAC,
                       "NEAR_EMPTY_PAGE_CHARS": dg.NEAR_EMPTY_PAGE_CHARS, "MIN_NEAR_EMPTY_PAGES": dg.MIN_NEAR_EMPTY_PAGES,
                       "MIN_NEAR_EMPTY_SHARE": dg.MIN_NEAR_EMPTY_SHARE},
        "suspect_flags_propagated_as_uncertain": sorted(dg.PARSE_SUSPECT_FLAGS),
        "runtime": {k: rec[k] for k in ("wall_time_sec", "cpu_time_sec", "peak_rss_mb", "wall_time_per_item_sec")},
    })
    print(f"Parse flags for {args.split}: {dict(flags)} -> {out_csv}")


if __name__ == "__main__":
    main()
