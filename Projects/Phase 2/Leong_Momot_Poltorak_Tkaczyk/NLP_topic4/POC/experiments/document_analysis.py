"""Shared text and syntax for S1, with offsets into the masked PDF text cache."""
from dataclasses import dataclass
from functools import cached_property
from itertools import groupby
import re

from artifacts import inspect_artifacts
from document import document_blocks, document_passages, unmasked_pages
from entities import EntityRegistry
from experiment_registry import inspect_experiments
from human_studies import inspect_human_studies
from methodology import extract_facts

PARAGRAPH_BREAK = re.compile(r"\n[^\S\n]*\n")
NUMERIC_CITATION = re.compile(r"\[[\d,; –-]+\]")
ET_AL_PERIOD = re.compile(r"(?<=\bet al)\.(?=\s+\(?[12]\d{3}\b)", re.I)


@dataclass(frozen=True)
class SourceSpan:
    page: int
    start: int
    end: int


@dataclass(frozen=True)
class Sentence:
    span: object
    paragraph_id: int
    sources: tuple
    raw_text: str
    section: str
    kind: str

    @property
    def sentence_id(self):
        return "+".join(f"p{loc.page}:{loc.start}-{loc.end}" for loc in self.sources)

    @property
    def parse_start(self):
        """Offset of this sentence's first character in its spaCy paragraph Doc."""
        return self.span.start_char + len(self.span.text) - len(self.span.text.lstrip())

    @property
    def parse_text(self):
        start = self.parse_start
        return self.span.doc.text[start:start + len(self.raw_text)]

    def pdf_spans(self, start=0, end=None):
        """Map sentence-relative character offsets in either text view to PDF text."""
        end = len(self.raw_text) if end is None else end
        if not 0 <= start <= end <= len(self.raw_text):
            raise ValueError("Invalid sentence interval")
        spans = []
        cursor = 0
        for part in self.sources:
            size = part.end - part.start
            left, right = max(start, cursor), min(end, cursor + size)
            if left < right:
                spans.append(SourceSpan(part.page, part.start + left - cursor, part.start + right - cursor))
            cursor += size + 1  # The space joining blocks has no PDF coordinate.
        return tuple(spans)


def load_parser():
    try:
        import spacy
        return spacy.load("en_core_web_sm", exclude=["ner"])
    except (ImportError, OSError) as error:
        raise ValueError("Adapted L-b requires spaCy and en_core_web_sm. "
                         "Install POC/experiments/requirements-lb.txt or select --lb-mode legacy.") from error


def section_paragraphs(blocks):
    """Join consecutive page blocks within sections and retain the page offset mapping."""
    section, kind = "Front matter", "body"
    section_blocks = []
    for block in blocks:
        if block.kind == "heading" or (section_blocks and block.page > section_blocks[-1].page + 1):
            if section_blocks:
                yield section, kind, section_blocks
            section_blocks = []
        if block.kind == "heading":
            continue
        section, kind = block.section, block.kind
        section_blocks.append(block)
    if section_blocks:
        yield section, kind, section_blocks


def section_sentences(blocks, parser, *, paragraph_base=0):
    chunks, offsets = [], []
    cursor = 0
    for block in blocks:
        if chunks:
            chunks.append(" ")
            cursor += 1
        chunks.append(block.text)
        offsets.append((cursor, cursor + len(block.text), block))
        cursor += len(block.text)
    text = "".join(chunks)
    boundaries = [0, *(match.end() for match in PARAGRAPH_BREAK.finditer(text)), len(text)]
    paragraphs = [(start, text[start:end]) for start, end in zip(boundaries, boundaries[1:])
                  if text[start:end].strip()]
    normalized = (parser_text(paragraph) for _, paragraph in paragraphs)
    sentences = []
    for number, ((begin, _), doc) in enumerate(zip(paragraphs, parser.pipe(normalized)), 1):
        for span in doc.sents:
            sentence = span.text
            if not sentence.strip():
                continue
            start = begin + span.start_char + len(sentence) - len(sentence.lstrip())
            end = begin + span.start_char + len(sentence.rstrip())
            sources = tuple(SourceSpan(block.page, block.start + max(start, left) - left,
                                       block.start + min(end, right) - left)
                            for left, right, block in offsets if max(start, left) < min(end, right))
            sentences.append(Sentence(span, paragraph_base + number, sources, text[start:end],
                                      blocks[0].section, blocks[0].kind))
    return tuple(sentences)


def parser_text(paragraph):
    """Prevent spurious sentence boundaries at citation punctuation, keeping offsets."""
    text = re.sub(r"\s", " ", paragraph)
    text = NUMERIC_CITATION.sub(lambda match: " " * len(match[0]), text)
    return ET_AL_PERIOD.sub(" ", text)


class DocumentAnalysis:
    """Keep the original S1 passages and lazily share L-b's parse for one paper."""

    def __init__(self, paper_id, pages, parser=None, *, stride_words=70):
        self.paper_id = paper_id
        self.pages = tuple(unmasked_pages(pages))
        self.parser = parser
        self.stride_words = stride_words

    @cached_property
    def passages(self):
        return tuple(document_passages(self.pages, stride_words=self.stride_words))

    @cached_property
    def blocks(self):
        return tuple(document_blocks(self.pages, limitation_headings=True))

    @cached_property
    def parsed_sections(self):
        if self.parser is None:
            raise ValueError("Sentence analysis requires a spaCy parser")
        sections = []
        paragraph_base = 0
        for section, kind, blocks in section_paragraphs(self.blocks):
            rows = section_sentences(blocks, self.parser, paragraph_base=paragraph_base)
            sections.append((section, kind, rows))
            if rows:
                paragraph_base = rows[-1].paragraph_id
        return tuple(sections)

    @cached_property
    def sentences(self):
        return tuple(row for _, _, rows in self.parsed_sections for row in rows)

    @cached_property
    def _sentence_positions(self):
        return {row.sentence_id: index for index, row in enumerate(self.sentences)}

    @cached_property
    def _paragraphs(self):
        return {number: tuple(rows) for number, rows in groupby(self.sentences, key=lambda row: row.paragraph_id)}

    def neighbors(self, sentence_id):
        """Return the preceding and following available sentences in document order."""
        index = self._sentence_positions[sentence_id]
        previous = self.sentences[index - 1] if index else None
        following = self.sentences[index + 1] if index + 1 < len(self.sentences) else None
        return previous, following

    def paragraph(self, paragraph_id):
        return self._paragraphs[paragraph_id]

    def sentences_for(self, passage):
        """Find parsed sentences overlapping a legacy S1 passage's PDF interval."""
        return tuple(row for row in self.sentences if any(
            part.page == passage.page and part.start < passage.end and passage.start < part.end
            for part in row.sources
        ))

    @cached_property
    def entity_registry(self):
        registry = EntityRegistry(self.paper_id)
        for row in self.sentences:
            if row.kind != "references":
                registry.observe(row, row.section)
        return registry.export()

    @cached_property
    def methodology_facts(self):
        return extract_facts(self)

    @cached_property
    def artifact_diagnostics(self):
        return inspect_artifacts(self)

    @cached_property
    def experiment_diagnostics(self):
        return inspect_experiments(self)

    @cached_property
    def human_study_diagnostics(self):
        return inspect_human_studies(self)
