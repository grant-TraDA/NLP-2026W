"""Shared source-verified text extraction for the S2 Docling notebooks."""
from functools import lru_cache

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.document_converter import DocumentConverter, PdfFormatOption

import re
import shutil
import subprocess
from collections import defaultdict
from itertools import accumulate
from xml.etree import ElementTree

LIGATURES = str.maketrans(dict(zip("ﬀﬁﬂﬃﬄﬅﬆ", ("ff", "fi", "fl", "ffi", "ffl", "st", "st"))))
MATCH_QUOTES = str.maketrans("‘’“”", "''\"\"")
PDF_CONTROLS = dict.fromkeys(i for i in range(32) if i not in (9, 10, 13))
XML_CONTROLS = bytes(PDF_CONTROLS)

def normalize_prose(line):
    line = line.translate(LIGATURES).translate(PDF_CONTROLS)
    line = line.replace("\u00ad", "").replace("\u00a0", " ").replace("\u202f", " ")
    return re.sub(r"(?<=\S)[ \t]{2,}(?=\S)", " ", line)

def match_key(text):
    return "".join(normalize_prose(text).translate(MATCH_QUOTES).split())

def poppler_lines(pdf_path):
    if shutil.which("pdftotext") is None:
        raise RuntimeError("Install poppler-utils to run source-verified spacing recovery.")
    xml = subprocess.check_output(["pdftotext", "-bbox-layout", str(pdf_path), "-"])
    root = ElementTree.fromstring(xml.translate(None, XML_CONTROLS))
    pages = {}
    for number, page in enumerate(root.findall(".//{*}page"), 1):
        candidates = defaultdict(set)
        for line in page.findall(".//{*}line"):
            words = [match_key(word.text or "") for word in line.findall("{*}word")]
            key = "".join(words)
            if len(key) < 24:
                continue
            cuts = tuple(accumulate(map(len, words[:-1])))
            candidates[key].add(cuts)
            # A printed line-end hyphen can disappear during paragraph assembly.
            # Ignore it for alignment only and keep the Docling characters.
            if key.endswith("-"):
                candidates[key[:-1]].add(cuts)
        pages[number] = [(key, next(iter(cuts))) for key, cuts in candidates.items() if len(cuts) == 1]
    return pages

def recover_spacing(markdown, source_lines):
    lines = []
    fence = None
    for line in markdown.split("\n"):
        stripped = line.lstrip()
        if stripped.startswith(("~~~", "```")):
            marker = stripped[0]
            fence = None if fence == marker else marker
            lines.append((line, False))
            continue
        prose = bool(
            stripped and not fence and not line.startswith((" ", "\t"))
            and not stripped.startswith(("#", "|", "<"))
        )
        if prose and lines and lines[-1][1] and re.match(r"\w", line):
            # Only a discretionary hyphen marks an unambiguous soft wrap.
            previous = re.sub(r"(?<=\w)\u00ad[ \t]*$", "", lines[-1][0])
            if previous != lines[-1][0]:
                lines[-1] = (previous + line, True)
                continue
        lines.append((line, prose))

    cleaned = []
    for line, prose in lines:
        if not prose:
            cleaned.append(line)
            continue
        line = normalize_prose(line)
        positions = [i for i, char in enumerate(line) if not char.isspace()]
        key = match_key(line)
        insertions = set()
        for candidate, cuts in source_lines:
            start = key.find(candidate)
            if start < 0 or key.find(candidate, start + 1) >= 0:
                continue
            matched = set()
            punctuation = set()
            for cut in cuts:
                if not 0 < cut < len(candidate):
                    continue
                left, right = positions[start + cut - 1], positions[start + cut]
                if left + 1 != right or not line[right].isalpha():
                    continue
                if line[left].islower():
                    matched.add(right)
                elif line[left] in ",;":
                    punctuation.add(right)
            # Require several missing alphabetic gaps on the same source line.
            # Isolated gaps can be PDF typography, such as a subscript.
            if len(matched) >= 2:
                insertions.update(matched | punctuation)
        cleaned.append("".join((" " if i in insertions else "") + char for i, char in enumerate(line)))
    return "\n".join(cleaned)


def pdf_options(*, do_ocr=False):
    options = PdfPipelineOptions(
        do_ocr=do_ocr,
        do_table_structure=True,
        accelerator_options=AcceleratorOptions(device="cpu", num_threads=4),
    )
    options.table_structure_options.mode = TableFormerMode.ACCURATE
    return options


@lru_cache(maxsize=2)
def pdf_converter(do_ocr=False):
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options(do_ocr=do_ocr))}
    )


def convert_masked_pdf(path, page_records, *, do_ocr=False):
    spacing_source = poppler_lines(path)
    result = pdf_converter(do_ocr).convert(path)
    if result.status != ConversionStatus.SUCCESS or result.errors:
        raise RuntimeError(f"Docling conversion: {result.status}, {result.errors}")
    doc = result.document
    expected_pages = set(range(1, len(page_records) + 1))
    if set(doc.pages) != expected_pages or set(spacing_source) != expected_pages:
        raise ValueError(f"Unexpected page numbers in conversion of {path.name}")

    raw_pages = {}
    for page in page_records:
        if not page["checklist_masked"]:
            number = page["pdf_page"]
            raw_pages[number] = doc.export_to_markdown(page_no=number)
            page["text"] = recover_spacing(raw_pages[number], spacing_source[number])
    return doc, raw_pages


def read_pdf_pages(path):
    """Read an original PDF for corpus screening, outside the masked experiment inputs."""
    import pymupdf

    with pymupdf.open(path) as pdf:
        pages = [{"pdf_page": number, "checklist_masked": False, "text": ""}
                 for number in range(1, len(pdf) + 1)]
    convert_masked_pdf(path, pages)
    return [page["text"] for page in pages]


def pages_before_references(path):
    return next((index for index, text in enumerate(read_pdf_pages(path))
                 if re.search(r"(?mi)^(?:#{1,6}[ \t]+)?References[ \t]*$", text)), None)
