"""Download a fixed list of NAACL papers from the ACL Anthology as PDFs.

    py -m poc.fetch_papers                          # download the built-in list into data/pdfs
    py -m poc.fetch_papers --merge outputs/all_papers.pdf   # ... and also merge them into ONE pdf
    py -m poc.fetch_papers --ids-file my_ids.txt    # use your own list (one anthology id per line)
    py -m poc.fetch_papers --out some_folder        # save PDFs somewhere else

Already downloaded files are skipped, so it is safe to run again after a failure.
Uses the repo's own downloader (poc.download.fetch_pdf: retries, polite user-agent).
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # lets you run this file directly too
from poc import download
from poc.config import ANTHOLOGY_PDF_URL, PDF_DIR

DEFAULT_IDS = """
2021.naacl-main.16 2021.naacl-main.82 2021.naacl-main.92 2021.naacl-main.97 2021.naacl-main.124
2021.naacl-main.172 2021.naacl-main.177 2021.naacl-main.194 2021.naacl-main.271 2021.naacl-main.285
2021.naacl-main.317 2021.naacl-main.348 2021.naacl-main.354 2021.naacl-main.370 2021.naacl-main.392
2021.naacl-main.435 2021.naacl-main.465
2022.naacl-main.52 2022.naacl-main.94 2022.naacl-main.118 2022.naacl-main.125 2022.naacl-main.129
2022.naacl-main.147 2022.naacl-main.160 2022.naacl-main.181 2022.naacl-main.201 2022.naacl-main.211
2022.naacl-main.217 2022.naacl-main.254 2022.naacl-main.295 2022.naacl-main.321 2022.naacl-main.332
2022.naacl-main.393 2022.naacl-main.412 2022.naacl-main.420 2022.naacl-main.428
2024.naacl-short.13 2024.naacl-short.24 2024.naacl-long.31 2024.naacl-long.36 2024.naacl-short.49
2024.naacl-long.124 2024.naacl-long.154 2024.naacl-long.195 2024.naacl-long.221 2024.naacl-long.231
2024.naacl-long.285 2024.naacl-long.337 2024.naacl-long.349 2024.naacl-long.355 2024.naacl-long.378
2024.naacl-long.449 2024.naacl-long.468
2025.naacl-long.1 2025.naacl-long.6 2025.naacl-long.149 2025.naacl-long.187 2025.naacl-long.293
2025.naacl-long.310 2025.naacl-long.320 2025.naacl-long.325 2025.naacl-long.334 2025.naacl-long.351
2025.naacl-long.417 2025.naacl-long.422 2025.naacl-long.440 2025.naacl-long.455 2025.naacl-long.470
2025.naacl-long.494 2025.naacl-long.534 2025.naacl-long.550 2025.naacl-long.561 2025.naacl-long.573
2025.naacl-long.601 2025.naacl-long.608
"""
ID_PATTERN = re.compile(r"^\d{4}\.[a-z0-9\-]+\.\d+$")


def parse_ids(text: str) -> list[str]:
    """Whitespace/comma separated ids; '#' starts a comment; duplicates dropped, order kept."""
    ids = []
    for line in text.splitlines():
        for token in re.split(r"[\s,;]+", line.split("#")[0].strip()):
            if not token:
                continue
            if not ID_PATTERN.match(token):
                print(f"  skipping '{token}' (does not look like an anthology id)")
            elif token not in ids:
                ids.append(token)
    return ids


def merge_pdfs(paths: list[Path], target: Path) -> None:
    """One combined PDF, in list order, with a bookmark per paper (the anthology id)."""
    from pypdf import PdfWriter
    writer = PdfWriter()
    for p in paths:
        try:
            writer.append(str(p), outline_item=p.stem)
        except Exception as e:  # corrupt file: keep going
            print(f"  could not merge {p.name}: {e}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "wb") as f:
        writer.write(f)
    print(f"merged {len(writer.pages)} pages from {len(paths)} papers -> {target}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids-file", default=None, help="text file with anthology ids (default: built-in list)")
    ap.add_argument("--out", default=str(PDF_DIR), help="folder for the PDFs (default: data/pdfs, the repo's cache)")
    ap.add_argument("--merge", default=None, metavar="FILE.pdf", help="also merge all PDFs into one file")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    ids = parse_ids(Path(args.ids_file).read_text(encoding="utf-8") if args.ids_file else DEFAULT_IDS)
    if not ids:
        sys.exit("no valid anthology ids found")
    out = Path(args.out)
    download.PDF_DIR = out  # the repo downloader saves into download.PDF_DIR / <id>.pdf
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(ids)} papers -> {out}")

    t0 = time.perf_counter()
    had = {i for i in ids if (out / f"{i}.pdf").exists() and (out / f"{i}.pdf").stat().st_size > 1000}

    def get(pid: str) -> Path | None:
        path = download.fetch_pdf(pid, ANTHOLOGY_PDF_URL.format(anthology_id=pid))
        print(f"  {'cached' if pid in had else ('ok    ' if path else 'FAILED')} {pid}", flush=True)
        return path

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        paths = list(ex.map(get, ids))
    ok = [p for p in paths if p]
    failed = [i for i, p in zip(ids, paths) if not p]
    print(f"\ndone in {time.perf_counter() - t0:.0f}s: {len(ok)} available "
          f"({len(had)} were already there, {len(ok) - len(had & set(ids))} newly downloaded), {len(failed)} failed")
    if failed:
        print("failed (run again to retry; check the id on aclanthology.org):", ", ".join(failed))
    if args.merge and ok:
        merge_pdfs(ok, Path(args.merge))


if __name__ == "__main__":
    main()
