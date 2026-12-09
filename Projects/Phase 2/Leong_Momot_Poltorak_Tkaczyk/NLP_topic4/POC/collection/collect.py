"""Collect the development sample specified by Phase 1/test6.tex.

Network retrieval is limited to official Anthology metadata/PDFs and the pinned
ConfReady workbook. Original documents are not masked assessment copies.
"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from urllib.parse import urlparse
import xml.etree.ElementTree as ET
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
STRATA = [('ACL', 2023, 'long'), ('ACL', 2024, 'long'),
          ('ACL', 2025, 'long'), ('ACL', 2026, 'long'),
          ('EACL', 2023, 'main'), ('EACL', 2024, 'long'),
          ('EACL', 2026, 'long')]


def fetch(url, path, optional=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return True
    try:
        with urlopen(Request(url, headers={'User-Agent': 'NLP-course-pilot/1.0'}), timeout=90) as response:
            content = response.read()
        path.write_bytes(content)
        return True
    except HTTPError as exc:
        if optional and exc.code == 404:
            return False
        raise


def digest(paper_id):
    return hashlib.sha256(f'42|{paper_id}'.encode('utf-8')).hexdigest()


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect_frames():
    frames = {}
    exclusions = []
    for venue, year, volume in STRATA:
        collection = f'{year}.{venue.lower()}'
        xml_url = f'https://raw.githubusercontent.com/acl-org/acl-anthology/master/data/xml/{collection}.xml'
        xml_path = DATA / 'metadata' / f'{collection}.xml'
        fetch(xml_url, xml_path)
        tree = ET.parse(xml_path)
        vol = next(v for v in tree.getroot().findall('volume') if v.attrib.get('id') == volume)
        rows = []
        for paper in vol.findall('paper'):
            if paper.attrib.get('id') in ('0', None):
                continue
            paper_id = f'{collection}-{volume}.{paper.attrib["id"]}'
            title = ''.join(paper.find('title').itertext())
            if re.search(r'(?i)(?:program|programme|general)\s+chairs?.{0,12}report|report on peer review|^front matter$|^preface$', title):
                exclusions.append(dict(paper_id=paper_id, title=title, reason='NON_RESEARCH_CHAIR_REPORT_OR_FRONT_MATTER'))
                continue
            first = paper.findtext('pages/first') or ''
            last = paper.findtext('pages/last') or ''
            row = dict(paper_id=paper_id, venue=venue, year=year,
                       stratum=f'{venue}-{year}', title=title,
                       selection_hash=digest(paper_id), first_page=first, last_page=last,
                       metadata_url=xml_url)
            rows.append(row)
        rows.sort(key=lambda r: (r['selection_hash'], r['paper_id']))
        for rank, row in enumerate(rows, 1):
            row['selection_rank'] = rank
        write_csv(DATA / 'frames' / f'{collection}-{volume}.csv', rows)
        frames[(venue, year)] = rows
    write_csv(DATA / 'frames' / 'metadata_exclusions.csv', exclusions,
              ['paper_id', 'title', 'reason'])
    return frames


def download_paper(row, role='development'):
    paper_id = row['paper_id']
    pdf_url = f'https://aclanthology.org/{paper_id}.pdf'
    source_pdf = DATA / 'originals' / f'{paper_id}.pdf'
    fetch(pdf_url, source_pdf)
    landing_url = f'https://aclanthology.org/{paper_id}/'
    landing_path = DATA / 'metadata' / f'{paper_id}.html'
    fetch(landing_url, landing_path)
    html = landing_path.read_text(encoding='utf-8')
    from html.parser import HTMLParser
    class LinkParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.links = []
        def handle_starttag(self, tag, attrs):
            if tag == 'a':
                self.links.extend(value for name, value in attrs if name == 'href' and value)
    parser = LinkParser()
    parser.feed(html)
    attachment_urls = sorted(set(url for url in parser.links
                                 if urlparse(url).path.startswith('/attachments/')
                                 and not urlparse(url).path.endswith('/')))
    attachments = []
    checklist_path = ''
    for attachment_url in attachment_urls:
        if attachment_url.startswith('/'):
            attachment_url = 'https://aclanthology.org' + attachment_url
        if '/attachments/' not in attachment_url:
            continue
        filename = attachment_url.rsplit('/', 1)[-1]
        is_checklist = 'checklist' in filename.lower()
        target = DATA / ('declarations' if is_checklist else 'supplements') / filename
        fetch(attachment_url, target)
        attachments.append({'url': attachment_url, 'path': str(target.relative_to(ROOT))})
        if is_checklist:
            checklist_path = str(target.relative_to(ROOT))
    return dict(paper_id=paper_id, venue=row['venue'], year=row['year'],
                stratum=row['stratum'], sample_role=role,
                selection_rank=row['selection_rank'], selection_hash=row['selection_hash'],
                title=row['title'], landing_url=landing_url, pdf_url=pdf_url,
                source_pdf=str(source_pdf.relative_to(ROOT)),
                sha256=hashlib.sha256(source_pdf.read_bytes()).hexdigest(),
                eligibility_status='MAIN_LONG_METADATA' if not (row['venue']=='EACL' and row['year']==2023) else 'BODY_LENGTH_REVIEW_PENDING',
                checklist_status='SEPARATE_ATTACHMENT' if checklist_path else 'EMBEDDED_OR_UNAVAILABLE_REVIEW_PENDING',
                checklist_path=checklist_path, attachments_json=json.dumps(attachments),
                retrieved_utc=datetime.now(timezone.utc).isoformat(),
                masking_status='ORIGINAL_UNMASKED')


def glyph_pages(path):
    """Keep the original checkbox glyphs for D1 sampling checks."""
    import pymupdf

    with pymupdf.open(path) as pdf:
        for page in pdf:
            yield page.get_text()


def inspect_eacl_2023(result):
    sys.path.insert(0, str(ROOT.parent))
    from POC.experiments.docling_pdf import pages_before_references

    index = pages_before_references(ROOT / result['source_pdf'])
    if index is None:
        result['eligibility_notes'] = 'References heading not located automatically; manual eligibility review required.'
        return
    result['eligibility_status'] = ('ELIGIBLE_BODY_OVER_5_PAGES' if index > 5
                                    else 'BODY_LENGTH_REVIEW_PENDING')
    result['eligibility_notes'] = f'References heading first occurs on PDF page {index+1}; {index} preceding complete pages.'


def human_development_candidates(frames, conf_path):
    import openpyxl
    workbook = openpyxl.load_workbook(conf_path, read_only=True, data_only=True)
    rows = workbook['ACL Main Long'].iter_rows(values_only=True)
    header = next(rows)
    frame_by_id = {r['paper_id']: r for r in frames[('ACL', 2023)]}
    candidates = []
    for values in rows:
        source = dict(zip(header, values))
        if not re.match(r'^\s*\[?Yes\b', str(source['acl_question_d1']), re.I):
            continue
        match = re.search(r'2023\.acl-long\.\d+', str(source['acl_link']))
        if match and match.group() in frame_by_id:
            candidates.append(dict(frame_by_id[match.group()]))
    candidates.sort(key=lambda r: (r['selection_hash'], r['paper_id']))
    for rank, row in enumerate(candidates, 1):
        row['selection_rank'] = rank
    # Contains only IDs/metadata, not declaration text; selection rationale is explicit.
    write_csv(DATA / 'frames' / 'acl2023_D1_yes_supplement_frame.csv', candidates)
    return candidates


def main():
    frames = collect_frames()
    selected = []
    # Trial papers first, then the other strata. EACL 2023 requires inspection.
    order = [('ACL', 2023), ('EACL', 2026), ('ACL', 2024), ('ACL', 2025),
             ('ACL', 2026), ('EACL', 2024), ('EACL', 2023)]
    for key in order:
        result = download_paper(frames[key][0])
        result['eligibility_notes'] = 'Official main-long volume metadata.'
        if key == ('EACL', 2023):
            inspect_eacl_2023(result)
        selected.append(result)
        write_csv(DATA / 'manifest.csv', selected)
        print(json.dumps(result, ensure_ascii=True), flush=True)
    conf_url = 'https://raw.githubusercontent.com/gtfintechlab/ConfReady/5cd6bee270c736b7a9d496c0a42c3ea5109426cc/dataset/all_datasets.xlsx'
    conf_path = DATA / 'external_internal_only' / 'ConfReady_all_datasets.xlsx'
    fetch(conf_url, conf_path)
    print('ConfReady workbook downloaded for internal frame inspection only.', flush=True)
    candidates = human_development_candidates(frames, conf_path)
    selected_ids = {r['paper_id'] for r in selected}
    selection_log = []
    for row in candidates:
        if row['paper_id'] in selected_ids:
            selection_log.append(dict(paper_id=row['paper_id'], rank=row['selection_rank'], decision='SKIP_ALREADY_DEVELOPMENT'))
            continue
        result = download_paper(row, role='development_H')
        declaration_evidence = []
        checklist_started = False
        for page_index, page_text in enumerate(glyph_pages(ROOT / result['source_pdf'])):
            if 'Responsible' in page_text and 'Checklist' in page_text:
                checklist_started = True
            if not checklist_started:
                continue
            match = re.search(r'(?m)^(?P<marker>[^\n]{0,12})\s*D1\.[\s\S]{0,550}', page_text)
            if match:
                marker = match.group('marker').strip()
                checked = '\x13' in marker or any(c in marker for c in ['✓', '✔', '☑'])
                declaration_evidence.append(dict(paper_id=row['paper_id'], pdf_page=page_index+1,
                    question='D1', extracted_marker_repr=repr(marker),
                    checked_glyph_detected=checked, context=match.group(0),
                    verification='AUTOMATED_PRINTED_GLYPH_CHECK; HUMAN_VISUAL_CHECK_PENDING'))
        write_csv(DATA / 'declarations' / f'{row["paper_id"]}.D1_verification.csv', declaration_evidence,
                  ['paper_id','pdf_page','question','extracted_marker_repr','checked_glyph_detected','context','verification'])
        detected = any(e['checked_glyph_detected'] for e in declaration_evidence)
        result['eligibility_notes'] = 'ACL2023 Main-long; ConfReady D1-Yes frame; extracted printed D1 checkbox checked; visual confirmation pending.' if detected else 'ACL2023 Main-long; ConfReady D1-Yes frame; printed D1 verification unresolved.'
        result['supplement_verification_status'] = 'PRINTED_CHECKED_GLYPH_DETECTED_VISUAL_CONFIRMATION_PENDING' if detected else 'PRINTED_D1_REVIEW_PENDING'
        selected.append(result)
        selected_ids.add(row['paper_id'])
        selection_log.append(dict(paper_id=row['paper_id'], rank=row['selection_rank'], decision='DEVELOPMENT_PRINTED_D1_REVIEW_PENDING'))
        write_csv(DATA / 'manifest.csv', selected, list(dict.fromkeys(key for item in selected for key in item)))
        print(json.dumps(result, ensure_ascii=True), flush=True)
        if len(selected) == 10:
            break
    write_csv(DATA / 'frames' / 'supplement_selection_log.csv', selection_log)
    files = []
    for path in sorted(DATA.rglob('*')):
        if path.is_file() and path.name != 'acquisition_checksums.csv':
            files.append(dict(path=str(path.relative_to(ROOT)), bytes=path.stat().st_size,
                              sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    write_csv(DATA / 'acquisition_checksums.csv', files)


if __name__ == '__main__':
    main()
