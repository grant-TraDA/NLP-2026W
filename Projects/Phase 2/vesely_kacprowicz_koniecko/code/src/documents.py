import re

from pypdf import PdfReader

import config


def fix_white_characters(text):
    regex_many_spaces_to_one = r"[ \t]+"
    text = re.sub(regex_many_spaces_to_one, " ", text)
    regex_many_empty_lines_to_one = r"\n\s*\n+"
    text = re.sub(regex_many_empty_lines_to_one, "\n\n", text)
    text = text.strip()
    return text


def read_pdf(path):
    print(f'loading document: "{path.name}"')
    reader = PdfReader(path)
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if not text:
            text = ""
        try:
            has_images = len(page.images) > 0
        except Exception:
            has_images = False
        pages.append(
            {
                "page": page_number,
                "text": fix_white_characters(text),
                "has_images": has_images,
            }
        )
    return pages


def check_correctness(documents):
    print("checking document loading correctness...")
    for doc in documents:
        empty = [
            p["page"]
            for p in doc["pages"]
            if len(p["text"]) < config.PAGE_MINIMUM_VIABLE_CHARS
        ]
        empty_with_images = [
            p["page"]
            for p in doc["pages"]
            if len(p["text"]) < config.PAGE_MINIMUM_VIABLE_CHARS and p["has_images"]
        ]
        words = sum(len(p["text"].split()) for p in doc["pages"])
        print(
            f"{doc['doc_name']}: {len(doc['pages'])} pages, {words} words, "
            f"pages with less than {config.PAGE_MINIMUM_VIABLE_CHARS} characters: {empty or 0}, "
            f"of which with images: {empty_with_images or 0}"
        )


def load_documents():
    print("step 1: loading documents...")
    documents = []
    files = sorted(config.COURSE_FILES_DIR.glob("*"))
    for path in files:
        extension = path.suffix.lower()
        filename = path.name
        if extension != ".pdf":
            print(f'filename "{filename}" is not .pdf, skipping')
            continue
        pages = read_pdf(path)
        documents.append({"doc_name": path.name, "pages": pages})
    check_correctness(documents)
    return documents
