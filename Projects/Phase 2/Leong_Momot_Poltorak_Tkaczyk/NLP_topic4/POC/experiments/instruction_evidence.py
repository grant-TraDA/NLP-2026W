"""Instruction and material locators in the masked S1 PDF text."""
from collections import defaultdict
import re

AUDIENCE_HUMAN = re.compile(r"\b(?:annotators?|participants?|raters?|respondents?|crowdworkers?|human judges?|authors)\b",
                            re.I)
AUDIENCE_MODEL = re.compile(r"\b(?:LLMs?|GPT[-\w.]*|language models?|model judges?|chatbots?|automated judges?)\b",
                            re.I)
INSTRUMENT = re.compile(r"\b(?:instructions?|guidelines?|questionnaires?|survey questions?|annotation manuals?|"
                        r"task (?:text|prompts?|instructions?)|evaluation (?:criteria|rubrics?)|rating scales?)\b", re.I)
COMPLETENESS = re.compile(r"\b(?:full|complete|entire|verbatim|exact|all)\s+(?:participant[- ]facing\s+|"
                          r"(?:annotation|survey|task|evaluation)\s+)?(?:instructions?|guidelines?|"
                          r"questions?|questionnaires?|rubrics?|prompts?|task text|criteria)\b", re.I)
APPENDIX = re.compile(r"\b(?:appendix|appendices)\s+([A-Z](?:\.\d+)*|\d+)(?![\w-])", re.I)
EXTERNAL = re.compile(r"\b(?:supplement(?:al|ary)?(?: (?:material|files?|appendix))?|"
                      r"external (?:material|appendix)|(?:linked|online) (?:file|questionnaire|guidelines?))\b", re.I)
URL = re.compile(r"https?://[^\s<>\[\]]+")
STUDY_LABEL = re.compile(r"\b(study|experiment|survey|task)\s+(?:\#\s*)?([A-Z](?![a-z])|\d+)(?!\w)", re.I)
ORDINAL = re.compile(r"\b(first|second|third)\s+(study|experiment)\b", re.I)
PAIRED_STUDIES = re.compile(r"\bstudies\s+(\d+)\s+(?:and|&)\s+(\d+)\b", re.I)
SHARED = re.compile(r"\b(?:all|both|each|the same (?:for|across))\s+(?:(?:of\s+)?the\s+)?"
                    r"(?:human\s+)?(?:studies|study|tasks|experiments|evaluations)\b", re.I)
DIRECTIVE = re.compile(
    r"(?im)(?:^|[.!?]\s+|[:“\"]\s*)\s*(?:(?:[-•*]|\d+[.)]|[a-z]\))\s+)?"
    r"(?:please\b|you (?:must|should|will|are asked to)\b|"
    r"(?:read|select|circle|choose|label|mark|rate|answer|record|assign|enter|compare|give|"
    r"ignore|check|write|decide|click|indicate|do not|use)\b)"
)
QUESTION = re.compile(r"(?im)(?:^|[.!?]\s+)\s*(?:Q\d+[:.]\s*|\d+[.)]\s*)?"
                      r"(?:how|what|which|why|when|who|do|does|did|is|are|was|were|would|could)\b[^?\n]+\?")
CRITERIA_LIST = re.compile(r"(?m)^\s*(?:\d+[.)]|[-•*])\s+[A-Za-z][\w -]{2,40}:\s+\S")
RESPONSE = re.compile(r"\b(?:yes or no|yes\s*/\s*no|true or false|open[- ]ended|in your own words|"
                      r"positive or negative|correct or incorrect|(?:on|using) (?:a|the) .{0,30}scale|"
                      r"select one|choose one|one (?:option|label|answer)|one of (?:the|these)|"
                      r"strongly (?:agree|disagree)|response options|assign (?:one|a) label|"
                      r"write (?:a|your) (?:response|answer|explanation))\b"
                      r"|\b[1-7]\s*(?:[–-]|to)\s*[2-9]\b", re.I)
TITLE = re.compile(r"^\s*(?:[A-Z](?:\.\d+)*\.?\s+|\d+(?:\.\d+)*\.?\s+)?([^.!?\n]{3,110}?)\s*:?\s*$")
INLINE = re.compile(
    r"(?im)^\s*(?:[#*•-]\s*)?(?P<title>(?:(?:full|complete|verbatim|annotation|survey|task|evaluation)\s+){0,3}"
    r"(?:instructions?|guidelines?|questionnaire|survey questions?|task prompt|criteria)"
    r"(?:\s+(?:for|to) [^\n:.]{1,60})?):\s*"
)
DESCRIPTIVE = {
    "H-x": re.compile(r"\b(?:screen[- ]shots?|screen capture)\b", re.I),
    "H-y": re.compile(r"\b(?:risk disclaimers?|(?:participants|annotators) were (?:warned|informed) "
                      r"(?:of|about) (?:the |potential )?(?:risks?|harm))\b", re.I),
}


def appendix_ids(text):
    return {match[1].upper() for match in APPENDIX.finditer(text)
            if match[1].isdigit() or match[1][0].isupper()}


def study_labels(text):
    labels = {f"{match[1].upper()} {match[2].upper()}" for match in STUDY_LABEL.finditer(text)
              if match[2].isdigit() or match[2].isupper()}
    ordinals = {"first": 1, "second": 2, "third": 3}
    labels.update(f"{match[2].upper()} {ordinals[match[1].lower()]}" for match in ORDINAL.finditer(text))
    labels.update(f"STUDY {number}" for match in PAIRED_STUDIES.finditer(text) for number in match.groups())
    return sorted(labels)


def audience(text, *, heading=False):
    if re.search(r"\b(?:model|LLM|GPT[-\w.]*)\s+(?:annotation|judge|evaluation)?\s*(?:prompts?|instructions?)\b"
                 r"|\b(?:prompts?|instructions?) (?:given to|for|to) (?:the |an? )?"
                 r"(?:LLMs?|models?|GPT[-\w.]*)\b", text, re.I):
        return "MODEL"
    if AUDIENCE_HUMAN.search(text) or re.search(r"\bhuman (?:evaluation|annotation|survey)\b", text, re.I):
        return "HUMAN"
    if heading and AUDIENCE_MODEL.search(text):
        return "MODEL"
    return "UNRESOLVED"


def topic(text):
    for name, pattern in (
        ("SURVEY", r"\b(?:survey|questionnaire|respondents?)\b"),
        ("ANNOTATION", r"\b(?:annotat\w*|labeling|labelling)\b"),
        ("HUMAN_EVALUATION", r"\b(?:evaluation|rating|raters?|rubric|reviewers?)\b"),
    ):
        if re.search(pattern, text, re.I):
            return name
    return None


def evidence_spans(chunks):
    spans = []
    for page, start, text in chunks:
        if not text.strip():
            continue
        end = start + len(text)
        if spans and spans[-1]["page"] == page and spans[-1]["end"] == start:
            spans[-1]["end"] = end
        else:
            spans.append({"page": page, "start": start, "end": end})
    return spans


def block_regions(document):
    """Use S1 blocks and recognize instrument headings within their existing spans."""
    heading, chunks = "", []
    appendix = None
    for block in document.blocks:
        if block.kind == "heading":
            if chunks:
                yield heading, appendix, chunks
            chunks = []
            heading = block.text.strip()
            keys = appendix_ids(heading)
            if keys:
                appendix = sorted(keys)[0]
            elif heading.casefold() in {"references", "bibliography"} or not heading:
                appendix = None
            elif re.match(r"[A-Z](?:\.\d+)*\s+", heading):
                # Lettered appendix headings detected by the shared document reader.
                appendix = heading.split()[0].split(".")[0]
            continue
        if block.kind == "references":
            continue
        for line in re.finditer(r"[^\n]+(?:\n|$)|\n", block.text):
            literal = line[0]
            candidate = literal.strip()
            title = TITLE.fullmatch(candidate)
            inline = INLINE.match(literal)
            heading_candidate = bool(
                title and (INSTRUMENT.search(candidate) or re.match(r"^Appendix\b", candidate, re.I))
                and not re.search(r"\b(?:we|is|are|were|can|provided|available|see|used|describes|contains)\b",
                                  candidate, re.I)
            )
            if heading_candidate or inline:
                if chunks:
                    yield heading, appendix, chunks
                heading = candidate if heading_candidate else inline["title"]
                keys = appendix_ids(heading)
                if keys:
                    appendix = sorted(keys)[0]
                chunks = []
                if inline and not heading_candidate and literal[inline.end():].strip():
                    chunks.append((block.page, block.start + line.start() + inline.end(), literal[inline.end():]))
            else:
                chunks.append((block.page, block.start + line.start(), literal))
    if chunks:
        yield heading, appendix, chunks


def sentences_in(spans, sentences_by_page):
    found = {}
    for location in spans:
        for row in sentences_by_page[location["page"]]:
            if any(part.page == location["page"] and part.start < location["end"] and location["start"] < part.end
                   for part in row.sources):
                found[row.sentence_id] = row
    return list(found.values())


def paragraph_chunks(chunks):
    paragraph = []
    for chunk in chunks:
        if not chunk[2].strip():
            if paragraph:
                yield paragraph
                paragraph = []
        else:
            paragraph.append(chunk)
    if paragraph:
        yield paragraph


def has_task_text(text, heading):
    return bool(DIRECTIVE.search(text) or QUESTION.search(text) or
                re.search(r"\b(?:criteria|rubrics?|guidelines?)\b", heading, re.I) and CRITERIA_LIST.search(text))


def collect_materials(document):
    spans_by_page = defaultdict(list)
    for row in document.sentences:
        if row.kind != "references":
            for page in {span.page for span in row.sources}:
                spans_by_page[page].append(row)
    blocks = []
    appendices = defaultdict(list)
    descriptive = defaultdict(list)
    for heading, appendix, chunks in block_regions(document):
        paragraphs = list(paragraph_chunks(chunks))
        if appendix is not None:
            appendices[appendix].extend(evidence_spans(chunks))
        is_instrument = bool(INSTRUMENT.search(heading))
        for index, paragraph in enumerate(paragraphs):
            text = "".join(chunk[2] for chunk in paragraph)
            spans = evidence_spans(paragraph)
            if not spans:
                continue
            for key, pattern in DESCRIPTIVE.items():
                if pattern.search(text) and (is_instrument or AUDIENCE_HUMAN.search(text)):
                    descriptive[key].append({"spans": spans, "appendix": appendix})
            if not has_task_text(text, heading):
                continue
            if is_instrument:
                # A headed instrument can span several paragraphs. Emit it once.
                if any(has_task_text("".join(item[2] for item in other), heading) for other in paragraphs[:index]):
                    continue
                spans = evidence_spans(chunks)
                text = "".join(chunk[2] for chunk in chunks)
            rows = sentences_in(spans, spans_by_page)
            context = heading + " " + text
            if not is_instrument and not (AUDIENCE_HUMAN.search(context) and INSTRUMENT.search(context)):
                continue
            # The instrument itself can discuss either humans or models. Its
            # address is established by framing, rather than a mention mid-task.
            instrument_audience = audience(heading, heading=True)
            ident = spans[0]
            blocks.append({
                "material_id": f"instrument:p{ident['page']}:{ident['start']}", "heading": heading,
                "appendix": appendix, "scope_labels": study_labels(context), "shared": bool(SHARED.search(context)),
                "audience": instrument_audience,
                "topic": topic(heading) or topic(text),
                "explicit_completeness": bool(COMPLETENESS.search(context)),
                "response_format": bool(RESPONSE.search(text)),
                "sentence_ids": [row.sentence_id for row in rows],
                "paragraph_ids": sorted({row.paragraph_id for row in rows}), "spans": spans,
                "rule_id": "H_DIRECT_INSTRUMENT",
            })
    return blocks, dict(appendices), {key: descriptive[key] for key in DESCRIPTIVE}


def material_reference(row):
    text = " ".join(row.raw_text.split())
    keys = appendix_ids(text)
    urls = [match[0].rstrip(".,;:)]") for match in URL.finditer(text)]
    if not INSTRUMENT.search(text) or not (keys or EXTERNAL.search(text) or urls):
        return None
    return {
        "material_id": f"reference:{row.sentence_id}", "appendices": sorted(keys), "urls": urls,
        "scope_labels": study_labels(text), "shared": bool(SHARED.search(text)), "topic": topic(text),
        "audience": audience(text), "explicit_completeness": bool(COMPLETENESS.search(text)),
        "sentence_ids": [row.sentence_id], "paragraph_ids": [row.paragraph_id],
        "spans": [vars(span) for span in row.sources], "rule_id": "H_REFERENCED_INSTRUMENT",
    }
