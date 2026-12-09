"""Draw the main (40) and supplement (10) samples without touching development data.

Implements the sampling plan (project_plan.tex Sec. 3.2, phase2.tex Sec. 3.2):
  Step 0  load the pinned frame snapshot and verify its checksums
  Step 1  eligibility rules (fixed, identical in report and code)
  Step 2  DEV        - first eligible per stratum            (already collected; reproduced as a check)
  Step 3  DEV_H      - first 3 of the D1-Yes frame            (already collected; reproduced as a check)
  Step 4  MAIN       - next eligible per stratum, skipping assigned IDs
  Step 5  SUPPLEMENT - next 10 of the D1-Yes frame, skipping assigned IDs
  Step 6  write data/manifest_eval.csv and data/frames/eval_selection_log.csv
  Step 7  disjointness, duplicate and checksum checks -> EDA.ipynb section 2 (EDA_utils.py)

Held-out papers go to a SEPARATE manifest (manifest_eval.csv), so run_poc.py and
prepare_documents.py, which read manifest.csv, never process them.

Run from the project root:  python POC/collection/collect_main.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]          # .../POC
if not __package__:
    sys.path.insert(0, str(ROOT.parent))
DATA = ROOT / 'data'
FRAMES = DATA / 'frames'

# Seven venue-edition strata, in the order used by collect.py.
STRATA = ['2023.acl-long', '2024.acl-long', '2025.acl-long', '2026.acl-long',
          '2023.eacl-main', '2024.eacl-long', '2026.eacl-long']
D1_FRAME = '2023.acl-long'                           # the D1-Yes frame is a subset of this stratum

# Fixed allocation (project_plan.tex l.171, l.173).
MAIN_QUOTA = {'2023.acl-long': 5, '2024.acl-long': 5, '2025.acl-long': 5, '2026.acl-long': 5,
              '2023.eacl-main': 7, '2024.eacl-long': 7, '2026.eacl-long': 6}
DEV_H_COUNT = 3
SUPPLEMENT_COUNT = 10


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_text_crlf(path: Path) -> str:
    """Hash a text file as written on Windows (CRLF), where the checksums were recorded.

    The repository copy lost its CRLF line endings on upload; content is otherwise identical.
    """
    data = path.read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
    return hashlib.sha256(data).hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


# --------------------------------------------------------------------------- Step 0
def load_pinned_checksums() -> dict[str, str]:
    """Checksums recorded by collect.py at acquisition time (paths were saved on Windows)."""
    rows = read_csv(DATA / 'acquisition_checksums.csv')
    return {row['path'].replace('\\', '/'): row['sha256'] for row in rows}


def verify_snapshot(pinned: dict[str, str]) -> None:
    """Refuse to sample if any frame file differs from the acquisition snapshot."""
    files = [f'data/frames/{name}.csv' for name in STRATA]
    files += ['data/frames/acl2023_D1_yes_supplement_frame.csv']
    for rel in files:
        actual = sha256_text_crlf(ROOT / rel)
        if pinned.get(rel) != actual:
            raise SystemExit(f'Snapshot mismatch for {rel}: frame changed since acquisition.')
        print(f'  OK  {rel}  {actual[:12]}')


def load_frames() -> tuple[dict[str, list[dict]], list[dict]]:
    """Frames are already sorted by SHA-256("42|ID"); selection_rank is the position."""
    frames = {name: read_csv(FRAMES / f'{name}.csv') for name in STRATA}
    d1_frame = read_csv(FRAMES / 'acl2023_D1_yes_supplement_frame.csv')
    for name, rows in list(frames.items()) + [('D1-Yes', d1_frame)]:
        ranks = [int(r['selection_rank']) for r in rows]
        assert ranks == list(range(1, len(rows) + 1)), f'{name}: ranks are not 1..N'
    return frames, d1_frame


def load_assigned() -> dict[str, str]:
    """Registry of IDs that already have a role. Starts with the collected development papers."""
    return {row['paper_id']: row['sample_role'] for row in read_csv(DATA / 'manifest.csv')}


# --------------------------------------------------------------------------- Step 1
# Rule (a) volume: frames contain only acl-long / eacl-main / eacl-long, so Findings, short,
#     workshop, demo and tutorial papers are outside the frame by construction.
# Rule (b) non-research items: chair reports and front matter. collect.py removed them BEFORE
#     ranking (data/frames/metadata_exclusions.csv); we re-check with the same pattern as a guard.
# Rule (c) EACL 2023 only (mixed long/short volume): body before References > 5 pages.
NON_RESEARCH = re.compile(r'(?i)(?:program|programme|general)\s+chairs?.{0,12}report'
                          r'|report on peer review|^front matter$|^preface$')
MIXED_VOLUME = '2023.eacl-main'
MIN_BODY_PAGES = 5

ELIGIBLE, INELIGIBLE, NEEDS_PDF = 'ELIGIBLE', 'INELIGIBLE', 'NEEDS_PDF'


def check_frames_clean(frames: dict[str, list[dict]]) -> None:
    """Rule (b) guard: no ranked paper may look like a chair report or front matter."""
    for name, rows in frames.items():
        hits = [r['paper_id'] for r in rows if NON_RESEARCH.search(r['title'])]
        if hits:
            raise SystemExit(f'{name}: non-research items left in the ranked frame: {hits}')


def body_pages_before_references(pdf_path: Path) -> int | None:
    """Number of complete PDF pages before the page where the 'References' heading starts.

    Same rule as collect.py inspect_eacl_2023: the References page itself is not counted.
    Returns None when no References heading is found (manual review needed).
    """
    from POC.experiments.docling_pdf import pages_before_references

    return pages_before_references(pdf_path)


def eligibility(row: dict, stratum: str) -> tuple[str, str]:
    """Return (status, note). Only EACL 2023 needs the PDF; other strata are eligible by volume."""
    if stratum != MIXED_VOLUME:
        return ELIGIBLE, 'Long-paper volume (acl-long / eacl-long).'
    pdf = DATA / 'originals' / f"{row['paper_id']}.pdf"
    if not pdf.exists():
        return NEEDS_PDF, 'EACL 2023 mixed volume: body length needs the PDF.'
    pages = body_pages_before_references(pdf)
    if pages is None:
        return INELIGIBLE, 'References heading not found automatically; manual review required.'
    if pages > MIN_BODY_PAGES:
        return ELIGIBLE, f'{pages} complete pages before References (> {MIN_BODY_PAGES}).'
    return INELIGIBLE, f'{pages} complete pages before References (<= {MIN_BODY_PAGES}); short paper.'


# --------------------------------------------------------------------------- Steps 2-5: one draw rule
CONFIRMED, MISMATCH = 'CONFIRMED', 'MISMATCH'


def d1_printed_check(row: dict) -> tuple[str, str]:
    """D1-Yes frame only: the printed ACL 2023 checklist must show a ticked D1 box.

    Uses the verification file written at acquisition (data/declarations/ for development papers,
    data/declarations_eval/ for held-out candidates). If there is none but the PDF is present,
    the printed checklist is inspected now and the verification file is written.
    """
    pid = row['paper_id']
    path = next((d / f'{pid}.D1_verification.csv' for d in (DECLARATIONS_DEV, DECLARATIONS_EVAL)
                 if (d / f'{pid}.D1_verification.csv').exists()), None)
    if path is None:
        pdf = DATA / 'originals' / f'{pid}.pdf'
        if not pdf.exists():
            return NEEDS_PDF, 'Printed D1 checkbox not yet inspected.'
        path = write_d1_verification(pid, pdf)
    rows = read_csv(path)
    ticked = [r for r in rows if r['checked_glyph_detected'] == 'True']
    if ticked:
        return CONFIRMED, f"Ticked D1 glyph on PDF page {ticked[0]['pdf_page']} (visual check pending)."
    return MISMATCH, 'Printed D1 box not found ticked; E1 says Yes.'


# --------------------------------------------------------------------------- fetch (network)
# Only PDFs needed for a DECISION are fetched here: EACL 2023 candidates (body length) and
# D1-Yes candidates (printed checkbox). Held-out declarations go to declarations_eval/,
# away from development material and from raters.
DECLARATIONS_DEV = DATA / 'declarations'
DECLARATIONS_EVAL = DATA / 'declarations_eval'
USER_AGENT = 'NLP-course-pilot/1.0'                 # same generic client name as collect.py
PAUSE_SECONDS = 1.0


def write_d1_verification(pid: str, pdf: Path) -> Path:
    """Find the printed D1 item in the ACL 2023 checklist and record whether its box is ticked.

    Same extraction as collect.py (l.207-225): after the 'Responsible ... Checklist' heading,
    the characters before 'D1.' are the checkbox; '\\x13' or a check glyph means ticked.
    """
    from POC.collection.collect import glyph_pages

    evidence, started = [], False
    for index, text in enumerate(glyph_pages(pdf)):
        if 'Responsible' in text and 'Checklist' in text:
            started = True
        if not started:
            continue
        match = re.search(r'(?m)^(?P<marker>[^\n]{0,12})\s*D1\.[\s\S]{0,550}', text)
        if match:
            marker = match.group('marker').strip()
            evidence.append(dict(paper_id=pid, pdf_page=index + 1, question='D1',
                                 extracted_marker_repr=repr(marker),
                                 checked_glyph_detected='\x13' in marker or any(c in marker for c in '✓✔☑'),
                                 context=match.group(0),
                                 verification='AUTOMATED_PRINTED_GLYPH_CHECK; HUMAN_VISUAL_CHECK_PENDING'))
    DECLARATIONS_EVAL.mkdir(parents=True, exist_ok=True)
    out = DECLARATIONS_EVAL / f'{pid}.D1_verification.csv'
    fields = ['paper_id', 'pdf_page', 'question', 'extracted_marker_repr',
              'checked_glyph_detected', 'context', 'verification']
    with out.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(evidence)
    return out


class Fetcher:
    """Downloads one official Anthology PDF when draw() cannot decide without it.

    dry_run=True (default): nothing is downloaded; the first missing PDF per draw is reported
    and that draw stops there.
    """

    def __init__(self, dry_run: bool, max_fetch: int):
        self.dry_run, self.max_fetch = dry_run, max_fetch
        self.fetched: list[dict] = []
        self.would_fetch: list[str] = []

    def __call__(self, row: dict) -> bool:
        pid = row['paper_id']
        url = f'https://aclanthology.org/{pid}.pdf'
        if self.dry_run:
            self.would_fetch.append(url)
            return False
        if len(self.fetched) >= self.max_fetch:
            print(f'  fetch limit {self.max_fetch} reached; stopping before {pid}')
            return False
        target = DATA / 'originals' / f'{pid}.pdf'
        target.parent.mkdir(parents=True, exist_ok=True)
        time.sleep(PAUSE_SECONDS)
        with urlopen(Request(url, headers={'User-Agent': USER_AGENT}), timeout=90) as response:
            content = response.read()
        if not content.startswith(b'%PDF'):
            raise SystemExit(f'{url} did not return a PDF; stopping.')
        partial = target.with_suffix('.pdf.part')            # never leave a half-written PDF
        partial.write_bytes(content)
        partial.replace(target)
        sha = hashlib.sha256(content).hexdigest()
        self.fetched.append(dict(paper_id=pid, url=url, bytes=len(content), sha256=sha))
        print(f'  fetched {pid}  {len(content):>9,d} B  sha256 {sha[:12]}')
        return True


def draw(frame: list[dict], n: int, role: str, stratum: str, assigned: dict[str, str],
         log: list[dict], need_d1: bool = False, fetch=None) -> list[dict]:
    """Walk the frame in rank order and take the first n papers that are
    (1) not assigned to any role yet, (2) eligible, (3) for D1 draws, confirmed on the printed checklist.

    Every rank looked at is logged with its decision, so each skip can be checked later.
    When a paper needs its PDF, `fetch(row)` may download it and the SAME paper is judged again;
    without a fetch (or in a dry run) the draw stops there and returns fewer than n.
    """
    taken = []
    for row in frame:
        if len(taken) == n:
            break
        pid, rank = row['paper_id'], int(row['selection_rank'])
        entry = dict(role=role, frame=stratum if not need_d1 else 'D1-Yes', rank=rank, paper_id=pid)
        if pid in assigned:
            log.append(entry | dict(decision='SKIP_ALREADY_ASSIGNED', note=f'already {assigned[pid]}'))
            continue
        while True:
            status, note = eligibility(row, stratum)
            if status == ELIGIBLE and need_d1:
                status, note = d1_printed_check(row)
                status = ELIGIBLE if status == CONFIRMED else status
            if status != NEEDS_PDF or fetch is None or not fetch(row):
                break
        if status == NEEDS_PDF:
            log.append(entry | dict(decision='STOP_NEEDS_PDF', note=note))
            break
        if status != ELIGIBLE:
            log.append(entry | dict(decision=f'SKIP_{status}', note=note))
            continue
        assigned[pid] = role
        taken.append(row | dict(sample_role=role, eligibility_notes=note))
        log.append(entry | dict(decision='TAKE', note=note))
    return taken


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or '').split('\n')[0])
    parser.add_argument('--fetch', action='store_true',
                        help='download the PDFs needed for decisions (default: dry run, no network)')
    parser.add_argument('--max-fetch', type=int, default=40,
                        help='safety cap on the number of PDFs downloaded in one run')
    parser.add_argument('--download', action='store_true',
                        help='download the PDFs of all selected held-out papers that are still missing')
    parser.add_argument('--write', action='store_true',
                        help='save data/manifest_eval.csv and data/frames/eval_selection_log.csv')
    args = parser.parse_args()
    network = args.fetch or args.download
    fetcher = Fetcher(dry_run=not network, max_fetch=args.max_fetch)
    print(f"Mode: {'NETWORK' if network else 'DRY RUN (no network)'}"
          f"{', WRITE' if args.write else ''}\n")

    print('Step 0: snapshot and frames')
    verify_snapshot(load_pinned_checksums())
    frames, d1_frame = load_frames()
    for name in STRATA:
        print(f'  {name:16s} N={len(frames[name]):5d}  main quota={MAIN_QUOTA[name]}')
    print(f'  D1-Yes frame     N={len(d1_frame):5d}  dev_H={DEV_H_COUNT}  supplement={SUPPLEMENT_COUNT}')
    assigned = load_assigned()
    print(f'  assigned so far: {len(assigned)} ->', dict(sorted(
        {role: sum(1 for r in assigned.values() if r == role) for role in set(assigned.values())}.items())))

    print('\nStep 1: eligibility')
    check_frames_clean(frames)
    print('  OK  no chair reports / front matter in ranked frames')
    # Sanity check on known data: the EACL 2023 development paper must come out eligible.
    dev_eacl23 = frames[MIXED_VOLUME][0]
    status, note = eligibility(dev_eacl23, MIXED_VOLUME)
    print(f"  dev check {dev_eacl23['paper_id']}: {status} - {note}")
    # How many EACL 2023 candidates (next ranks) still need their PDF before they can be judged.
    window = frames[MIXED_VOLUME][1:1 + MAIN_QUOTA[MIXED_VOLUME] + 5]
    pending = [r['paper_id'] for r in window if eligibility(r, MIXED_VOLUME)[0] == NEEDS_PDF]
    print(f'  EACL 2023 ranks 2-{len(window) + 1}: {len(pending)} need the PDF (quota {MAIN_QUOTA[MIXED_VOLUME]} + 5 spare)')

    # Steps 2-3 start from an EMPTY registry and must reproduce the collected development set.
    print('\nSteps 2-3: reproduce development sample from an empty registry')
    registry: dict[str, str] = {}
    log: list[dict] = []
    for name in STRATA:                                            # Step 2: DEV
        draw(frames[name], 1, 'development', name, registry, log)
    draw(d1_frame, DEV_H_COUNT, 'development_H', D1_FRAME, registry, log, need_d1=True)  # Step 3: DEV_H
    for e in log:
        print(f"  {e['role']:14s} {e['frame']:15s} rank {e['rank']:3d}  {e['paper_id']:20s} {e['decision']:22s} {e['note']}")
    if registry != assigned:
        diff = set(registry.items()) ^ set(assigned.items())
        raise SystemExit(f'  MISMATCH with manifest.csv: {sorted(diff)}')
    print(f'  OK  reproduced exactly the {len(registry)} papers in manifest.csv (IDs and roles)')

    # Step 4: MAIN continues with the SAME registry, so development papers are skipped.
    print('\nStep 4: main sample')
    main_log: list[dict] = []
    main_sample: dict[str, list[dict]] = {}
    for name in STRATA:
        main_sample[name] = draw(frames[name], MAIN_QUOTA[name], 'main', name, registry, main_log,
                                 fetch=fetcher)
    for e in main_log:
        print(f"  {e['frame']:15s} rank {e['rank']:3d}  {e['paper_id']:20s} {e['decision']:22s} {e['note']}")
    print('  summary:')
    for name in STRATA:
        got, want = len(main_sample[name]), MAIN_QUOTA[name]
        flag = 'OK ' if got == want else 'PENDING'
        print(f'    {flag} {name:16s} {got}/{want}')
    log.extend(main_log)

    # Step 5: SUPPLEMENT after main, same registry: skips dev, dev_H and main papers.
    print('\nStep 5: supplement (D1-Yes frame)')
    supp_log: list[dict] = []
    supplement = draw(d1_frame, SUPPLEMENT_COUNT, 'supplement', D1_FRAME, registry, supp_log,
                      need_d1=True, fetch=fetcher)
    for e in supp_log:
        print(f"  {e['frame']:15s} rank {e['rank']:3d}  {e['paper_id']:20s} {e['decision']:22s} {e['note']}")
    print(f"  summary: {'OK ' if len(supplement) == SUPPLEMENT_COUNT else 'PENDING'} "
          f'{len(supplement)}/{SUPPLEMENT_COUNT}')
    log.extend(supp_log)

    print('\nFetch report')
    if fetcher.dry_run:
        print(f'  dry run: next PDFs a --fetch run would download first ({len(fetcher.would_fetch)}):')
        for url in fetcher.would_fetch:
            print(f'    {url}')
        print('  each draw stops at its first missing PDF, so the real run fetches more:')
        missing_main = MAIN_QUOTA[MIXED_VOLUME] - len(main_sample[MIXED_VOLUME])
        print(f'    EACL 2023 main: at least {missing_main} PDFs (+1 per short paper met)')
        print(f'    supplement:     at least {SUPPLEMENT_COUNT - len(supplement)} PDFs (+1 per unticked D1 met)')
    else:
        print(f'  downloaded {len(fetcher.fetched)} PDFs, '
              f"{sum(f['bytes'] for f in fetcher.fetched):,d} B in total")

    rows = [r for name in STRATA for r in main_sample[name]] + supplement
    missing = [r for r in rows if not (DATA / 'originals' / f"{r['paper_id']}.pdf").exists()]
    print(f'\nStep 6a: PDFs of selected papers: {len(rows) - len(missing)} present, {len(missing)} missing')
    if args.download:
        for row in missing:
            if not fetcher(row):
                break
        print(f"  downloaded {len(fetcher.fetched)} PDFs in this run, "
              f"{sum(f['bytes'] for f in fetcher.fetched):,d} B in total")
    elif missing:
        print('  add --download to fetch them')

    print('\nStep 6b: manifest_eval.csv and selection log')
    write_outputs(rows, log, write=args.write)


# --------------------------------------------------------------------------- Step 6
MANIFEST_EVAL = DATA / 'manifest_eval.csv'
SELECTION_LOG = FRAMES / 'eval_selection_log.csv'
MANIFEST_FIELDS = ['paper_id', 'venue', 'year', 'stratum', 'sample_role', 'frame', 'selection_rank',
                   'selection_hash', 'title', 'landing_url', 'pdf_url', 'source_pdf', 'download_status',
                   'sha256', 'bytes', 'eligibility_notes', 'd1_verification_path']
LOG_FIELDS = ['role', 'frame', 'rank', 'paper_id', 'decision', 'note']


def manifest_row(row: dict) -> dict:
    """One held-out paper. Paths are POSIX (manifest.csv used Windows backslashes, see F8)."""
    pid = row['paper_id']
    pdf = DATA / 'originals' / f'{pid}.pdf'
    d1 = DECLARATIONS_EVAL / f'{pid}.D1_verification.csv'
    is_supp = row['sample_role'] == 'supplement'
    return dict(paper_id=pid, venue=row['venue'], year=row['year'], stratum=row['stratum'],
                sample_role=row['sample_role'], frame='D1-Yes' if is_supp else f"{row['year']}.{pid.split('.')[1]}",
                selection_rank=row['selection_rank'], selection_hash=row['selection_hash'], title=row['title'],
                landing_url=f'https://aclanthology.org/{pid}/', pdf_url=f'https://aclanthology.org/{pid}.pdf',
                source_pdf=pdf.relative_to(ROOT).as_posix(),
                download_status='DOWNLOADED' if pdf.exists() else 'PENDING',
                sha256=sha256_file(pdf) if pdf.exists() else '',
                bytes=pdf.stat().st_size if pdf.exists() else '',
                eligibility_notes=row['eligibility_notes'],
                d1_verification_path=d1.relative_to(ROOT).as_posix() if is_supp and d1.exists() else '')


def write_outputs(rows: list[dict], log: list[dict], write: bool) -> None:
    """Freeze the held-out sample. Refuses an incomplete sample and refuses to change a frozen one."""
    expected = sum(MAIN_QUOTA.values()) + SUPPLEMENT_COUNT
    if len(rows) != expected:
        print(f'  sample incomplete ({len(rows)}/{expected}); nothing written. Run with --fetch first.')
        return
    manifest = [manifest_row(r) for r in rows]
    roles = {role: sum(1 for m in manifest if m['sample_role'] == role) for role in ('main', 'supplement')}
    status = {s: sum(1 for m in manifest if m['download_status'] == s) for s in ('DOWNLOADED', 'PENDING')}
    print(f'  {len(manifest)} papers {roles}; PDFs {status}; log {len(log)} decisions')
    if MANIFEST_EVAL.exists():
        frozen = [(r['paper_id'], r['sample_role']) for r in read_csv(MANIFEST_EVAL)]
        if frozen != [(m['paper_id'], m['sample_role']) for m in manifest]:
            raise SystemExit(f'  {MANIFEST_EVAL.name} exists with a DIFFERENT sample; refusing to overwrite '
                             'a frozen sample. Inspect it by hand.')
        print(f'  {MANIFEST_EVAL.name} exists with the same 50 papers; refreshing download columns only')
    if not write:
        print('  dry run: add --write to save', MANIFEST_EVAL.relative_to(ROOT).as_posix(),
              'and', SELECTION_LOG.relative_to(ROOT).as_posix())
        return
    for path, fields, data in ((MANIFEST_EVAL, MANIFEST_FIELDS, manifest), (SELECTION_LOG, LOG_FIELDS, log)):
        with path.open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)
        print(f'  wrote {path.relative_to(ROOT).as_posix()} ({len(data)} rows)')


if __name__ == '__main__':
    main()
