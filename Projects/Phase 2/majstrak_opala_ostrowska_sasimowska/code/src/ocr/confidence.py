"""Text confidence of a headline: share of known words and of unusual characters."""
import re

from src.headlines.normalize import WORD, normalize_text, zipf

KNOWN_ZIPF = 1.0          # word appears in the frequency list at all (about 1 per 100 million)
NORMAL_CHARS = re.compile(r"[\w\s.,:;!?\"'„”«»()\-–—%/]", re.UNICODE)


def _name_like(word: str, position: int) -> bool:
    """Capitalized word inside the headline, e.g. a surname absent from the lexicon."""
    return position > 0 and len(word) >= 4 and word[0].isupper() and word[1:].islower()


def known_share(text: str) -> float:
    """Share of words (2+ letters) found in the lexicon, after normalization.

    Unknown name-like words (Badoglio, Cavallero) are left out instead of
    counting as errors.
    """
    words = [w for w in WORD.findall(normalize_text(text)) if len(w) >= 2]
    scored = [zipf(w.lower()) >= KNOWN_ZIPF for i, w in enumerate(words)
              if zipf(w.lower()) >= KNOWN_ZIPF or not _name_like(w, i)]
    if not scored:
        return 0.0
    return sum(scored) / len(scored)


def garbage_share(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 1.0
    return sum(not NORMAL_CHARS.match(c) for c in chars) / len(chars)


def text_confidence(text: str) -> float:
    return round(known_share(text) * (1 - garbage_share(text)), 3)
