"""Passage construction: fixed-size overlapping windows over corpus units.

The proposal fixes the textual configuration at passages of at most 256 tokens
with a 32-token overlap. config.PASSAGE_TOKEN_UNIT records what a token is
here -- one whitespace-delimited word, the same unit BM25 scores -- so the
report can state it exactly.
"""

import config


def window_starts(n_words, max_tokens, overlap):
    """Start offsets of the windows covering n_words, last window included."""
    step = max_tokens - overlap
    if step <= 0:
        raise ValueError(
            f"overlap {overlap} must be smaller than the window {max_tokens}"
        )
    starts = []
    start = 0
    while True:
        starts.append(start)
        if start + max_tokens >= n_words:
            return starts
        start += step


def build_passages(units, max_tokens=None, overlap=None):
    max_tokens = max_tokens or config.PASSAGE_MAX_TOKENS
    overlap = config.PASSAGE_OVERLAP_TOKENS if overlap is None else overlap
    print(
        f"step 2: splitting into passages of <= {max_tokens} "
        f"{config.PASSAGE_TOKEN_UNIT}s, overlap {overlap}..."
    )
    passages = []
    skipped = 0
    for unit in units:
        words = unit["text"].split()
        if not words:
            skipped += 1
            continue
        for start in window_starts(len(words), max_tokens, overlap):
            chunk = words[start : start + max_tokens]
            passages.append(
                {
                    "passage_id": f"{unit['unit_id']}#w{start}",
                    "unit_id": unit["unit_id"],
                    "doc_name": unit["doc_name"],
                    "page": unit["page"],
                    "word_start": start,
                    "n_words": len(chunk),
                    "text": " ".join(chunk),
                }
            )
    lengths = [p["n_words"] for p in passages]
    mean_length = sum(lengths) / len(lengths) if lengths else 0
    print(
        f"{len(passages)} passages from {len(units) - skipped} non-empty units "
        f"({skipped} empty), mean {mean_length:.1f} words"
    )
    return passages
