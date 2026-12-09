"""Corpus adapters: one unified unit schema behind every source collection.

A *unit* is one retrievable source region before passage splitting:

    {"unit_id": str, "doc_name": str, "page": int, "text": str}

``course_files`` yields one unit per PDF page and is the primary corpus of the
proposal (section 4). ``vidore_v3`` yields one unit per benchmark page, using
the page markdown that ships with the dataset as the text layer; it is the
documented public fallback and is never pooled with the course corpus.

Adding a corpus means adding one loader here and one entry in LOADERS; nothing
downstream of this module knows which corpus it is reading.
"""

from pathlib import Path

import config
from src.documents import fix_white_characters, load_documents

VIDORE_CORPUS_COLUMNS = ["corpus_id", "doc_id", "markdown", "page_number_in_doc"]
VIDORE_QUERY_COLUMNS = ["query_id", "query", "language"]
VIDORE_QREL_COLUMNS = ["query_id", "corpus_id", "score"]

# Text layer committed to this repository; see data/vidore_v3/MANIFEST.json.
VIDORE_OCR_FILE = "pages_markdown.parquet"


def _parquet_files(paths, columns):
    """Read selected columns from an explicit list of parquet files.

    Column selection matters: the ViDoRe corpus shards carry a page image per
    row, so reading all columns would pull ~490 MB into memory to get the text.
    """
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - environment problem
        raise RuntimeError(
            "reading the ViDoRe parquet files needs pyarrow (pip install pyarrow)"
        ) from exc

    rows = []
    for path in paths:
        rows.extend(pq.read_table(path, columns=columns).to_pylist())
    return rows


def _parquet_rows(directory, columns):
    """Read selected columns from every parquet shard in a directory."""
    directory = Path(directory)
    shards = sorted(directory.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no parquet shard in {directory}")
    return _parquet_files(shards, columns)


def _corpus_text_rows(base):
    """Page rows for the text layer, and a label saying where they came from.

    The corpus shards carry one page image per row, which puts both of them
    over GitHub's 100 MB file limit, so they are fetched rather than tracked
    (scripts/fetch_vidore.py). ``pages_markdown.parquet`` holds the identical
    markdown for all 1360 pages and *is* tracked, so the textual configuration
    runs from a bare clone with no download. Only the visual arm needs the
    images. Either source yields the same units, which is why the arms stay
    comparable across machines; MANIFEST.json pins both by SHA-256.
    """
    shards = sorted((base / "corpus").glob("*.parquet"))
    if shards:
        return _parquet_files(shards, VIDORE_CORPUS_COLUMNS), "corpus shards"
    ocr = base / VIDORE_OCR_FILE
    if ocr.exists():
        return _parquet_files([ocr], VIDORE_CORPUS_COLUMNS), VIDORE_OCR_FILE
    raise FileNotFoundError(
        f"no page text in {base}: expected corpus/*.parquet or {VIDORE_OCR_FILE}. "
        f"Run python scripts/fetch_vidore.py"
    )


def load_course_files():
    """One unit per page of the lecturer's PDFs (the primary corpus)."""
    units = []
    for doc in load_documents():
        for page in doc["pages"]:
            units.append(
                {
                    "unit_id": f"{doc['doc_name']}#p{page['page']}",
                    "doc_name": doc["doc_name"],
                    "page": page["page"],
                    "text": page["text"],
                }
            )
    return units


def _vidore_dir(subset=None):
    subset = subset or config.VIDORE_SUBSET
    base = config.VIDORE_DIR / subset
    if not base.exists():
        raise FileNotFoundError(
            f"{base} is missing; the subset metadata, text layer and retrieval "
            f"caches are tracked in git, so an absent directory means an "
            f"incomplete clone. See README.md"
        )
    return subset, base


def load_vidore(subset=None):
    """One unit per ViDoRe page, text taken from the shipped markdown."""
    subset, base = _vidore_dir(subset)
    print(f"step 1: loading corpus vidore_v3/{subset}...")
    rows, source = _corpus_text_rows(base)
    units = []
    empty = 0
    for row in rows:
        text = fix_white_characters(row.get("markdown") or "")
        if len(text) < config.PAGE_MINIMUM_VIABLE_CHARS:
            empty += 1
        units.append(
            {
                "unit_id": f"{subset}/{row['corpus_id']}",
                "doc_name": str(row["doc_id"]),
                "page": int(row["page_number_in_doc"]),
                "text": text,
            }
        )
    documents = {unit["doc_name"] for unit in units}
    words = sum(len(unit["text"].split()) for unit in units)
    print(
        f"vidore_v3/{subset}: {len(units)} pages over {len(documents)} documents, "
        f"{words} words, {empty} pages below {config.PAGE_MINIMUM_VIABLE_CHARS} "
        f"characters (text layer: {source})"
    )
    return units


def load_vidore_queries(subset=None, language=None, limit=None):
    """ViDoRe queries, one row per (query, language), filtered to one language."""
    subset, base = _vidore_dir(subset)
    language = language or config.VIDORE_QUERY_LANGUAGE
    rows = _parquet_rows(base / "queries", VIDORE_QUERY_COLUMNS)
    available = sorted({row["language"] for row in rows})
    if language not in available:
        raise ValueError(f"language {language!r} not in {available}")
    queries = [
        {
            "query_id": str(row["query_id"]),
            "text": row["query"],
            "language": row["language"],
        }
        for row in rows
        if row["language"] == language
    ]
    queries.sort(key=lambda item: item["query_id"])
    print(
        f"{len(queries)} {language} queries (languages available: {', '.join(available)})"
    )
    return queries[:limit] if limit else queries


def load_vidore_qrels(subset=None):
    """{query_id: {unit_id: relevance}}; ViDoRe grades 1 partial, 2 full."""
    subset, base = _vidore_dir(subset)
    rows = _parquet_rows(base / "qrels", VIDORE_QREL_COLUMNS)
    qrels = {}
    for row in rows:
        query_id = str(row["query_id"])
        unit_id = f"{subset}/{row['corpus_id']}"
        qrels.setdefault(query_id, {})[unit_id] = int(row["score"])
    return qrels


LOADERS = {
    "course_files": load_course_files,
    "vidore_v3": load_vidore,
}


def load_corpus(name=None):
    name = name or config.CORPUS
    if name not in LOADERS:
        raise ValueError(f"unknown corpus {name!r}, expected one of {sorted(LOADERS)}")
    return LOADERS[name]()
