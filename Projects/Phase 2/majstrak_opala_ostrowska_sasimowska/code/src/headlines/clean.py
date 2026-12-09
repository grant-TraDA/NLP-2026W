"""Normalize, deduplicate and flag headlines before annotation."""
import re
import unicodedata

import pandas as pd

MIN_CHARS = 4
MAX_CHARS = 200  # longer "headlines" are usually OCR blocks of article text

# Crime/court reports and obituaries may name private persons: flag for manual review.
SENSITIVE = re.compile(
    r"\b(zmar[łl]|nekrolog|pogrzeb|zabójstw|zabójc|morderstw|morderc|zastrzel|"
    r"samobój|aresztowan|skazan|wyrok|oskarżon|kradzież|napad|zgwałc|"
    r"zaginion|wypadek|śmierć)\w*",
    re.IGNORECASE,
)
# Two capitalized words in a row not at the start: a likely first name + surname.
NAME_LIKE = re.compile(r"(?<!^)(?<![.!?]\s)\b[A-ZŁŚŻŹĆŃÓ][a-ząćęłńóśźż]+\s[A-ZŁŚŻŹĆŃÓ][a-ząćęłńóśźż]+")


def normalize(text: str) -> str:
    """NFC, unified quotes/dashes, joined end-of-line hyphenation, single spaces."""
    t = unicodedata.normalize("NFC", str(text))
    t = re.sub(r"[„”“«»]", '"', t)
    t = re.sub(r"[‘’‚]", "'", t)
    t = re.sub(r"[–—]", "-", t)
    t = re.sub(r"(\w)[-¬]\s*\n\s*(\w)", r"\1\2", t)
    return " ".join(t.split())


def dedup_key(text: str) -> str:
    """Case-, punctuation- and space-insensitive key for duplicate detection."""
    t = normalize(text).casefold()
    t = re.sub(r"[^\w\s]", "", t)
    return " ".join(t.split())


def needs_review(text: str) -> bool:
    return bool(SENSITIVE.search(text)) or bool(NAME_LIKE.search(text))


def clean(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Normalize text, drop too short/long and duplicate headlines, flag sensitive ones.

    Duplicates are dropped across the whole corpus (the same headline in two
    papers or on two days is one item for annotation); the first one is kept.
    """
    out = df.copy()
    out[text_col] = out[text_col].map(normalize)
    n = out[text_col].str.len()
    out = out[(n >= MIN_CHARS) & (n <= MAX_CHARS)]
    out = out.assign(_key=out[text_col].map(dedup_key))
    out = out.drop_duplicates("_key").drop(columns="_key")
    out["needs_review"] = out[text_col].map(needs_review)
    return out.reset_index(drop=True)
