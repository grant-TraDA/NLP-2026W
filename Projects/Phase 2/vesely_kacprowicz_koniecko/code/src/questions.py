import json
import sys
from itertools import combinations

import config
from src.documents import load_documents


def load_questions(path=None):
    print("step 2: loading questions...")
    path = path or config.QUESTIONS_FILE
    print(f'loading questions: "{path.name}"')
    with open(path, encoding="utf-8") as handle:
        questions = json.load(handle)
    # The released split lives separately so cache input hashes stay valid.
    benchmark = config.OUTPUT_DIR / "phase2" / "benchmark.json"
    if path == config.QUESTIONS_FILE and benchmark.exists():
        from src.published_results import apply_split
        apply_split(questions["items"], json.loads(benchmark.read_text(encoding="utf-8")))
    return questions


def evidence_units(item):
    """Unit ids of every annotated evidence span of one question.

    A unit is a page, named "lecture02.pdf#p12" exactly as
    src.corpus.load_course_files names it, so the ids compare directly with
    the `unit_id` of a retrieval hit.

    An unanswerable item contributes nothing. Its spans point at the false
    premise the question rests on, not at evidence for an answer (SCHEMA.md,
    "spans on an unanswerable item"), so counting them as evidence would say
    a question the materials cannot answer was nevertheless supported.
    """
    if item.get("answerability") == "unanswerable":
        return set()
    return {f"{span['doc_name']}#p{span['page']}" for span in item.get("spans") or []}


def premise_units(item):
    """Unit ids of the premise spans of an unanswerable item; empty otherwise."""
    if item.get("answerability") != "unanswerable":
        return set()
    return {f"{span['doc_name']}#p{span['page']}" for span in item.get("spans") or []}


def load_gold_items(path=None):
    """The annotated set in file order, reduced to what evaluation needs.

    File order is preserved and checked against every arm before joining.
    The released 120-question benchmark requires unique IDs.
    """
    items = load_questions(path).get("items", [])
    ids = [item["id"] for item in items]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        print(
            f"note: duplicate question ids {', '.join(duplicates)}; output files are "
            f"joined to the questions by position, not by id"
        )
    return [
        {
            "query_id": item["id"],
            "text": item["question"],
            "klass": item["answerability"],
            "split": item.get("split", ""),
            "evidence_units": evidence_units(item),
            "answer_points": item.get("answer_points") or [],
        }
        for item in items
    ]


def check_alignment(name, ids, gold):
    """Fail loudly unless `ids` is, row for row, the id column of `gold`."""
    expected = [item["query_id"] for item in gold]
    if list(ids) != expected:
        raise SystemExit(
            f"{name} has {len(ids)} rows that do not line up with the "
            f"{len(expected)} questions in questions.json (order or count differs); "
            f"rerun main.py --corpus course_files so the files are rebuilt from "
            f"the current question set"
        )


def pages_by_document(documents):
    pages = {}
    for doc in documents:
        pages[doc["doc_name"]] = {page["page"]: page["text"] for page in doc["pages"]}
    return pages


def collapse_whitespace(text):
    """Every run of whitespace, line breaks included, becomes one space.

    A page keeps its single newlines when it is read, but a sentence copied
    from a PDF wraps across lines and arrives with spaces instead. Matching
    against the raw page text therefore rejected perfectly correct quotes, so
    both sides are collapsed before comparison and annotators do not have to
    reproduce the line breaks.
    """
    return " ".join(str(text).split())


def alphanumeric(text):
    """Only the letters and digits, lowercased: no spacing, no punctuation.

    The weakest sense in which a quote can still be verbatim. Slide text
    arrives with the extractor's own spacing and punctuation around formulas
    and bullets, so "ln((1+N)/(1+df)) + 1" and "ln( (1+N) / (1+df) )+1" are
    the same quote and differ in nothing a reader would call a wording change.
    """
    return "".join(ch for ch in str(text).lower() if ch.isalnum())


def words_on_page(quote, raw_page):
    """(found, total) alphanumeric words of the quote that occur on the page."""
    page = alphanumeric(raw_page)
    words = [alphanumeric(w) for w in str(quote).split()]
    words = [w for w in words if w]
    found = sum(1 for word in words if word in page)
    return found, len(words)


def lines_on_page(quote, raw_page):
    """Does every line of the quote appear somewhere on the page?

    Annotators copy a quote out of a slide by selecting across several text
    boxes, and a PDF text extractor emits those boxes in its own order, so a
    perfectly correct quote can be absent as one contiguous run while every
    line of it is present. Matching line by line accepts that case; it is
    reported as a warning, never as a pass, because it is a weaker check: it
    proves the page carries the words, not that it carries the sentence.
    """
    page_lines = {collapse_whitespace(line) for line in str(raw_page).splitlines()}
    page_lines.discard("")
    page_text = collapse_whitespace(raw_page)
    quote_lines = [collapse_whitespace(line) for line in str(quote).splitlines()]
    quote_lines = [line for line in quote_lines if line]
    if not quote_lines:
        return False
    return all(line in page_lines or line in page_text for line in quote_lines)


def check_span(span, pages, item_id, errors, warnings):
    doc_name = span.get("doc_name")
    page_number = span.get("page")
    quote = span.get("quote", "")
    if doc_name not in pages:
        errors.append(f'{item_id}: span names "{doc_name}", which is not in the corpus')
        return
    if page_number not in pages[doc_name]:
        errors.append(f"{item_id}: {doc_name} has no page {page_number}")
        return
    if not quote:
        errors.append(f"{item_id}: span on {doc_name} p.{page_number} has no quote")
        return
    raw_page = pages[doc_name][page_number]
    page_text = collapse_whitespace(raw_page)
    occurrences = page_text.count(collapse_whitespace(quote))
    if occurrences == 0:
        # A ladder of weaker senses of "the quote is on this page", each one
        # reported as what it is. Only the last rung is a quoting error: the
        # ones above it are artefacts of PDF text extraction, which no
        # annotator can see or control, and the page -- the unit every metric
        # is computed over -- is right in all of them.
        found, total = words_on_page(quote, raw_page)
        if alphanumeric(quote) in alphanumeric(raw_page):
            warnings.append(
                f"{item_id}: quote on {doc_name} p.{page_number} matches apart from spacing "
                f"and punctuation (the extractor sets formulas and bullets its own way)"
            )
        elif lines_on_page(quote, raw_page):
            warnings.append(
                f"{item_id}: quote on {doc_name} p.{page_number} matches line by line but "
                f"not as one run of text -- the annotator stitched separate text boxes and "
                f"the extractor emits them in another order; the page is the right one"
            )
        elif found == total:
            warnings.append(
                f"{item_id}: every one of the {total} words of the quote is on "
                f"{doc_name} p.{page_number}, but not in that order -- stitched text boxes; "
                f"the page is the right one, the quote is not contiguous"
            )
        else:
            errors.append(
                f"{item_id}: quote not found on {doc_name} p.{page_number}; "
                f"{total - found} of its {total} words are not on that page at all "
                f"(so this is a wrong page or a typo, not an extraction artefact)"
            )
    elif occurrences > 1:
        errors.append(
            f"{item_id}: quote occurs {occurrences} times on {doc_name} p.{page_number}, extend it"
        )


def check_item(item, pages, errors, warnings):
    item_id = item.get("id", "<no id>")
    for field in ("id", "question", "answerability", "answer_points", "spans", "split"):
        if field not in item:
            errors.append(f'{item_id}: missing field "{field}"')
    answerability = item.get("answerability")
    if answerability not in config.ANSWERABILITY_CLASSES:
        errors.append(
            f'{item_id}: answerability "{answerability}" is not one of {config.ANSWERABILITY_CLASSES}'
        )
    split = item.get("split")
    if split not in config.SPLITS:
        errors.append(f'{item_id}: split "{split}" is not one of {config.SPLITS}')

    points = item.get("answer_points", [])
    spans = item.get("spans", [])
    supported = [p for p in points if p.get("supported")]
    unsupported = [p for p in points if not p.get("supported")]

    if answerability == "answerable":
        if not spans:
            errors.append(f"{item_id}: answerable item has no span")
        if not supported:
            errors.append(f"{item_id}: answerable item has no supported answer point")
        if unsupported:
            warnings.append(
                f"{item_id}: answerable item has an unsupported point, should it be partial?"
            )
    elif answerability == "partial":
        if not spans:
            errors.append(f"{item_id}: partial item has no span")
        if not supported or not unsupported:
            errors.append(
                f"{item_id}: partial item needs at least one supported and one unsupported point "
                f"(has {len(supported)} supported, {len(unsupported)} unsupported)"
            )
    elif answerability == "unanswerable":
        if spans:
            # A span on an unanswerable item is a premise pointer, not evidence:
            # it names the page the question's false premise comes from, which
            # is what a reader needs to see why the question cannot be answered.
            # evidence_units() drops them, so they never make such a question
            # count as supported (SCHEMA.md, "spans on an unanswerable item").
            warnings.append(
                f"{item_id}: unanswerable item carries {len(spans)} premise span(s); "
                f"they are not counted as evidence"
            )
        if supported:
            errors.append(f"{item_id}: unanswerable item must have no supported points")

    for index, point in enumerate(points, start=1):
        if "supported" not in point:
            errors.append(f'{item_id}: answer point {index} has no "supported" flag')
        if not point.get("text"):
            errors.append(f"{item_id}: answer point {index} has no text")

    if pages:
        for span in spans:
            check_span(span, pages, item_id, errors, warnings)

    annotations = item.get("annotations") or []
    if len(annotations) < 2:
        warnings.append(
            f"{item_id}: {len(annotations)} annotator(s), the card asks for two reviewers"
        )
    # One annotation row with a missing or misspelled answerability used to
    # abort the whole run, because the disagreement check sorted a set holding
    # both None and strings. Report the bad row and carry on instead: a typo
    # in one item must not hide the state of the other 119.
    labels = set()
    for index, annotation in enumerate(annotations, start=1):
        label = annotation.get("answerability") if isinstance(annotation, dict) else None
        if label not in config.ANSWERABILITY_CLASSES:
            errors.append(
                f"{item_id}: annotation {index} has answerability {label!r}, "
                f"not one of {config.ANSWERABILITY_CLASSES}"
            )
            continue
        labels.add(label)
    if len(labels) > 1 and not item.get("adjudicated_by"):
        errors.append(f"{item_id}: annotators disagree {sorted(labels)} but adjudicated_by is empty")


def count_by(items, field):
    counts = {}
    for item in items:
        value = item.get(field)
        counts[value] = counts.get(value, 0) + 1
    return counts


def cohen_kappa(labels_a, labels_b):
    common = sorted(set(labels_a) & set(labels_b))
    if not common:
        return None, 0
    agreed = sum(1 for key in common if labels_a[key] == labels_b[key])
    observed = agreed / len(common)
    expected = 0.0
    for label in set(labels_a.values()) | set(labels_b.values()):
        share_a = sum(1 for key in common if labels_a[key] == label) / len(common)
        share_b = sum(1 for key in common if labels_b[key] == label) / len(common)
        expected += share_a * share_b
    if expected >= 1.0:
        return 1.0, len(common)
    return (observed - expected) / (1 - expected), len(common)


def report_agreement(items):
    labels = {}
    for item in items:
        for annotation in item.get("annotations") or []:
            if not isinstance(annotation, dict):
                continue
            annotator = annotation.get("annotator")
            if annotator:
                labels.setdefault(annotator, {})[item.get("id")] = annotation.get("answerability")
    if len(labels) < 2:
        print("agreement: fewer than two annotators present, nothing to compute")
        return
    for first, second in combinations(sorted(labels), 2):
        kappa, overlap = cohen_kappa(labels[first], labels[second])
        if kappa is None:
            print(f"agreement {first}/{second}: no commonly annotated items")
        else:
            print(f"agreement {first}/{second}: kappa {kappa:.3f} on {overlap} common items")


def check_questions(questions, documents=None):
    print("checking question set...")
    errors = []
    warnings = []
    pages = pages_by_document(documents or [])
    if not pages:
        warnings.append("no documents loaded, so evidence spans were not verified against the corpus")

    if questions.get("schema_version") != config.QUESTIONS_SCHEMA_VERSION:
        warnings.append(
            f"schema_version is {questions.get('schema_version')!r}, "
            f"the pipeline expects {config.QUESTIONS_SCHEMA_VERSION!r}"
        )

    items = questions.get("items", [])
    if not items:
        print("the question set is empty, nothing to check")
        return errors, warnings

    seen = set()
    for item in items:
        item_id = item.get("id")
        if item_id in seen:
            errors.append(f"{item_id}: duplicate id")
        seen.add(item_id)
        check_item(item, pages, errors, warnings)

    by_class = count_by(items, "answerability")
    by_split = count_by(items, "split")
    print(f"{len(items)} items: {by_class}")
    print(f"splits: {by_split}")

    for label, expected in config.EXPECTED_CLASS_COUNTS.items():
        if by_class.get(label, 0) != expected:
            warnings.append(
                f"class {label}: {by_class.get(label, 0)} items, the card plans {expected}"
            )
    for label, expected in config.EXPECTED_SPLIT_COUNTS.items():
        if by_split.get(label, 0) != expected:
            warnings.append(f"split {label}: {by_split.get(label, 0)} items, the plan has {expected}")

    for split in config.SPLITS:
        in_split = [i for i in items if i.get("split") == split]
        if not in_split:
            continue
        shares = {
            label: round(
                sum(1 for i in in_split if i.get("answerability") == label) / len(in_split), 3
            )
            for label in config.ANSWERABILITY_CLASSES
        }
        print(f"class shares in {split}: {shares}")

    spans = sum(len(i.get("spans", [])) for i in items)
    print(f"{spans} evidence spans" + ("" if pages else " (unverified)"))
    report_agreement(items)

    for warning in warnings:
        print(f"warning: {warning}")
    for error in errors:
        print(f"ERROR: {error}")
    print(f"{len(errors)} error(s), {len(warnings)} warning(s)")
    return errors, warnings


def main():
    path = config.ROOT / sys.argv[1] if len(sys.argv) > 1 else config.QUESTIONS_FILE
    documents = load_documents()
    questions = load_questions(path)
    errors, _ = check_questions(questions, documents)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
