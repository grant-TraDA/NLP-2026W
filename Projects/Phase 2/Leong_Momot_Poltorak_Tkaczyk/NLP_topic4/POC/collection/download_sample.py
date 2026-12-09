"""Download the PDFs of the sampled papers listed in the manifests and verify their checksums.

For teammates who cloned the repository: PDFs are not in git (data/originals/ is ignored).
This script does NOT sample anything; it only fetches the papers already listed in
  data/manifest.csv       development (10)
  data/manifest_eval.csv  main (40) + supplement (10), held out
from the official ACL Anthology and checks each file against the SHA-256 in the manifest.

Run from the project root:
  python POC/collection/download_sample.py                          # all 60 papers
  python POC/collection/download_sample.py --roles development development_H
Standard library only. Existing files with the right checksum are skipped.

Held-out originals are UNMASKED (ACL 2023 papers print the authors' checklist).
Raters must not open main/supplement originals before rating; use masked copies when they exist.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]          # .../POC
DATA = ROOT / 'data'
MANIFESTS = [DATA / 'manifest.csv', DATA / 'manifest_eval.csv']
ROLES = ['development', 'development_H', 'main', 'supplement']
HELD_OUT = {'main', 'supplement'}
USER_AGENT = 'NLP-course-pilot/1.0'
PAUSE_SECONDS = 1.0


def read_manifests() -> list[dict]:
    rows = []
    for path in MANIFESTS:
        if not path.exists():
            sys.exit(f'Missing {path.relative_to(ROOT.parent)}; run `git pull` first.')
        with path.open(encoding='utf-8-sig', newline='') as handle:
            rows += list(csv.DictReader(handle))
    return rows


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description='Download the sampled papers and verify SHA-256.')
    parser.add_argument('--roles', nargs='+', choices=ROLES, default=ROLES,
                        help='which sample roles to download (default: all four)')
    parser.add_argument('--out', type=Path, default=DATA / 'originals',
                        help='target folder (default: POC/data/originals)')
    args = parser.parse_args()

    papers = [r for r in read_manifests() if r['sample_role'] in args.roles]
    args.out.mkdir(parents=True, exist_ok=True)
    print(f'{len(papers)} papers ({", ".join(args.roles)}) -> {args.out}')
    if HELD_OUT & set(args.roles):
        print('NOTE: held-out originals are unmasked; do not open them before rating.\n')

    counts = {'present': 0, 'downloaded': 0, 'failed': 0}
    for row in papers:
        pid, expected = row['paper_id'], row['sha256']
        target = args.out / f'{pid}.pdf'
        if target.exists() and sha256(target.read_bytes()) == expected:
            counts['present'] += 1
            continue
        url = f'https://aclanthology.org/{pid}.pdf'
        try:
            time.sleep(PAUSE_SECONDS)
            with urlopen(Request(url, headers={'User-Agent': USER_AGENT}), timeout=90) as response:
                content = response.read()
        except OSError as exc:
            print(f'  FAILED   {pid}: {exc}')
            counts['failed'] += 1
            continue
        if sha256(content) != expected:
            # The Anthology may have replaced the PDF (erratum/new version): keep ours untouched.
            print(f'  MISMATCH {pid}: downloaded file differs from the manifest; not saved. Tell the team.')
            counts['failed'] += 1
            continue
        partial = target.with_suffix('.pdf.part')
        partial.write_bytes(content)
        partial.replace(target)
        counts['downloaded'] += 1
        print(f'  ok       {pid}  {len(content):>10,d} B')

    print(f"\nalready present {counts['present']}, downloaded {counts['downloaded']}, failed {counts['failed']}")
    sys.exit(1 if counts['failed'] else 0)


if __name__ == '__main__':
    main()
