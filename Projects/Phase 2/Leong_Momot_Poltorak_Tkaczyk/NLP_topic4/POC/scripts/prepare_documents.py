"""Create page-preserving assessment copies and heuristic evidence suggestions.

Suggestions are retrieval results, not human judgments or compliance labels.
Run from any directory: python POC/scripts/prepare_documents.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import time
from tempfile import TemporaryDirectory
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT.parent))

QUERIES = {
    "L": "limitations limited limitation generalizability scope constraints failure",
    "D": "dataset corpus pretrained pre-trained model source benchmark citation data",
    "E": "hyperparameter learning rate batch epochs decoding temperature search experimental setup training inference split",
    "H": "human annotators participants instructions annotation guidelines crowdworkers survey questionnaire appendix",
}
CHECKLIST_HEADING = re.compile(
    r"(?:responsible\s+(?:NLP\s+)?(?:research\s+)?checklist|"
    r"(?:ACL|EACL|EMNLP)\s*20\d\d\s+(?:responsible\s+(?:NLP\s+)?)?checklist)", re.I
)


def resolve_path(value: str) -> Path:
    path = Path(value.replace("\\", "/"))
    if path.is_absolute():
        return path
    for base in (ROOT.parent, ROOT):
        if (base / path).exists():
            return base / path
    return ROOT.parent / path


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z][a-z-]+", text.lower())


def checklist_page(text: str) -> bool:
    """Conservatively detect standalone checklist pages, including continuations."""
    return bool(CHECKLIST_HEADING.search(text[:1400])) or (
        len(re.findall(r"\b[A-E][1-6][.\s]", text)) >= 3
        and len(re.findall(r"\bDid you\b", text, re.I)) >= 3
    )


def candidates(pages: list[dict]) -> dict[str, list[dict]]:
    chunks = []
    in_references = False
    for page in pages:
        if page["checklist_masked"]:
            continue
        text = page["text"]
        if page["pdf_page"] == 1 and re.search(r"\bAbstract\b", text):
            text = re.split(r"\bAbstract\b", text, maxsplit=1)[1]
        if in_references:
            appendix = re.search(r"(?m)^(?:#{1,6}\s+)?[A-J]\s+(?:[A-Z][^\n]{3,80})$", text)
            if not appendix:
                continue
            text = text[appendix.start():]
            in_references = False
        references = re.search(r"(?mi)^(?:#{1,6}\s+)?References\s*$", text)
        if references:
            text = text[:references.start()]
            in_references = True
        text = re.split(r"(?mi)^(?:#{1,6}\s+)?(?:Acknowledg[e]?ments|Aknowledgements)\s*$", text, maxsplit=1)[0]
        text = re.sub(r"\S+@\S+", "[contact omitted]", text)
        text = re.sub(r"([a-z])-\s*\n\s*([a-z])", r"\1\2", text)
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", " ".join(text.split()))
        # At most two sentences per suggestion; these are navigation aids.
        for start in range(len(sentences)):
            passage = " ".join(sentences[start:start + 2])
            passage = " ".join(passage.split()[:110])
            if len(passage) > 70:
                chunks.append({"pdf_page": page["pdf_page"], "text": passage})
    counts = [Counter(tokens(c["text"])) for c in chunks]
    n = len(counts)
    docfreq = Counter(t for count in counts for t in count)
    avglen = sum(sum(c.values()) for c in counts) / max(n, 1)
    output = {}
    for criterion, query in QUERIES.items():
        ranked = []
        for chunk, count in zip(chunks, counts):
            score = 0.0
            for term in set(tokens(query)):
                freq = count[term]
                if freq:
                    idf = math.log(1 + (n - docfreq[term] + .5) / (docfreq[term] + .5))
                    score += idf * freq * 2.5 / (freq + 1.5 * (.25 + .75 * sum(count.values()) / max(avglen, 1)))
            if criterion == "L" and re.search(r"\blimitation[s]?\b", chunk["text"], re.I):
                score += 3
            if score:
                ranked.append((score, chunk))
        selected = []
        used_pages = Counter()
        for score, chunk in sorted(ranked, key=lambda x: (-x[0], x[1]["pdf_page"])):
            if used_pages[chunk["pdf_page"]] >= 1:
                continue
            selected.append({**chunk, "retrieval_score": round(score, 4), "status": "CANDIDATE_NOT_VERIFIED"})
            used_pages[chunk["pdf_page"]] += 1
            if len(selected) == 3:
                break
        output[criterion] = selected
    return output


def should_mask(text, previous_masked):
    return checklist_page(text) or bool(
        previous_masked and re.search(r"\b[A-E][1-6][.\s]", text) and re.search(r"\bDid you\b", text, re.I)
    )


def page_record(number, text, masked):
    return {"pdf_page": number, "checklist_masked": masked,
            "text": "[CHECKLIST PAGE MASKED]" if masked else text}


def mask_pdf(source, target):
    """Blank checklist pages before any model sees the PDF. Keep one-based page IDs."""
    import pymupdf

    pages = []
    with pymupdf.open(source) as original, pymupdf.open() as masked:
        for index, page in enumerate(original):
            hide = should_mask(page.get_text(), bool(pages and pages[-1]["checklist_masked"]))
            if hide:
                masked.new_page(width=page.rect.width, height=page.rect.height)
            else:
                masked.insert_pdf(original, from_page=index, to_page=index)
            pages.append(page_record(index + 1, "", hide))
        masked.save(target)
    return pages


def legacy_pages(source, target):
    """Recreate the pre-Docling assessment cache for historical S1 runs."""
    sys.path.append(str(ROOT / "dependencies" / "python"))
    from pypdf import PdfReader, PdfWriter

    pages, writer = [], PdfWriter()
    for number, page in enumerate(PdfReader(source).pages, 1):
        text = page.extract_text() or ""
        hide = should_mask(text, bool(pages and pages[-1]["checklist_masked"]))
        if hide:
            writer.add_blank_page(width=float(page.mediabox.width), height=float(page.mediabox.height))
        else:
            writer.add_page(page)
        pages.append(page_record(number, text, hide))
    with target.open("wb") as stream:
        writer.write(stream)
    return pages


def source_for(row):
    source = resolve_path(row["source_pdf"])
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if row.get("sha256") and digest != row["sha256"]:
        raise ValueError(f"{row['paper_id']}: source PDF checksum differs from manifest")
    return source, digest


def docling_pages(source, target):
    from POC.experiments.docling_pdf import convert_masked_pdf

    pages = mask_pdf(source, target)
    convert_masked_pdf(target, pages)
    if any(not page["text"].strip() for page in pages if not page["checklist_masked"]):
        raise ValueError(f"{source.name}: empty unmasked page; review conversion before using it")
    return pages


def prepare(row: dict, output: Path, *, extractor="docling", evidence_root=None) -> dict:
    paper_id = row["paper_id"]
    source, source_hash = source_for(row)
    extract = docling_pages if extractor == "docling" else legacy_pages
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as directory:
        assessment = Path(directory) / "assessment.pdf"
        pages = extract(source, assessment)
        cache = Path(directory) / "pages.json"
        cache.write_text(json.dumps(pages, ensure_ascii=False, indent=2), encoding="utf-8")
        assessment.replace(output / assessment.name)
        cache.replace(output / cache.name)
    masked = [page["pdf_page"] for page in pages if page["checklist_masked"]]
    (output / "assessment.txt").write_text("\n\n".join(f"=== ORIGINAL PDF PAGE {p['pdf_page']} ===\n{p['text']}" for p in pages), encoding="utf-8")
    suggested = candidates(pages)
    evidence_dir = (evidence_root or ROOT / "evidence") / paper_id
    evidence_dir.mkdir(parents=True, exist_ok=True)
    (evidence_dir / "candidates.json").write_text(json.dumps(suggested, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"# Evidence suggestions: {paper_id}", "", "Heuristic retrieval only. No human labels have been assigned. Read the whole relevant scope; these excerpts cannot establish completeness or absence.", "", "Page numbers refer to the original PDF. Checklist pages have been blanked. Masking is heuristic: inspect the assessment copy before rating; report any exposed declaration.", ""]
    for criterion, entries in suggested.items():
        lines += [f"## {criterion}", ""]
        for entry in entries:
            lines += [f"PDF page {entry['pdf_page']} — unverified candidate:", "", entry["text"], ""]
    (evidence_dir / "READ_FIRST.md").write_text("\n".join(lines), encoding="utf-8")
    return {
        "paper_id": paper_id, "source_sha256": source_hash, "extractor": extractor,
        "pages": len(pages), "masked_pdf_pages": masked,
        "text_characters": sum(len(p["text"]) for p in pages if not p["checklist_masked"]),
        "evidence_candidates": sum(map(len, suggested.values())),
        "masking_status": "AUTOMATIC_REVIEW_REQUIRED",
        "scope": "Source paper with included appendices; separate non-checklist attachments and linked external material still require human review.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifest.csv")
    parser.add_argument("--paper", help="Optional single Anthology ID")
    parser.add_argument("--extractor", choices=("docling", "pypdf"), default="docling",
                        help="Use pypdf only to reproduce historical inputs")
    parser.add_argument("--cache-root", type=Path, help="Override the assessment output directory")
    args = parser.parse_args()
    default_cache = ROOT / "data" / ("assessment" if args.extractor == "docling" else "assessment-pypdf")
    cache_root = args.cache_root or default_cache
    evidence_root = ROOT / "evidence" if cache_root == ROOT / "data" / "assessment" else cache_root / "evidence"
    summary_path = ROOT / "results/preparation.json" if evidence_root == ROOT / "evidence" else cache_root / "preparation.json"
    started = time.perf_counter()
    with args.manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if args.paper and args.paper not in {r["paper_id"] for r in rows}:
        raise SystemExit(f"Unknown paper ID: {args.paper}")
    reports = []
    for row in rows:
        if args.paper and row["paper_id"] != args.paper:
            continue
        try:
            if not row.get("source_pdf"):
                raise ValueError("No downloaded source PDF")
            report = prepare(row, cache_root / row["paper_id"], extractor=args.extractor, evidence_root=evidence_root)
        except Exception as exc:
            report = {"paper_id": row["paper_id"], "error": str(exc)}
            # Do not leave a previously prepared file at its usable assessment path.
            stale_dirs = (cache_root / row["paper_id"], evidence_root / row["paper_id"])
            for folder in stale_dirs:
                for name in ("assessment.pdf", "assessment.txt", "pages.json", "candidates.json", "READ_FIRST.md"):
                    old = folder / name
                    if old.exists():
                        old.rename(old.with_name(old.name + f".{time.time_ns()}.stale"))
        reports.append(report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    if args.paper and summary_path.exists():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        current_hashes = {r["paper_id"]: r.get("sha256") for r in rows}
        merged = {r["paper_id"]: r for r in previous.get("papers", []) if r.get("source_sha256") == current_hashes.get(r["paper_id"])}
        merged.update({r["paper_id"]: r for r in reports})
        reports = [merged[r["paper_id"]] for r in rows if r["paper_id"] in merged]
    summary = {"method": f"{args.extractor} extraction and BM25 candidate retrieval", "elapsed_seconds": round(time.perf_counter() - started, 3), "timed_scope": args.paper or "ALL_MANIFEST_PAPERS", "papers": reports}
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if any("error" in report for report in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
