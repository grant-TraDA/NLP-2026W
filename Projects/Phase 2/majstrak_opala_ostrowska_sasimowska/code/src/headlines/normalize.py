"""Normalize pre-1936 Polish spelling (Kurjer -> Kurier, historja -> historia)."""
import re
from functools import lru_cache
from itertools import combinations

from wordfreq import zipf_frequency

MIN_ZIPF = 3.0   # candidate must be a common modern word (zipf 3 = once per million)
MIN_GAIN = 1.5   # ... and >= ~30x more frequent than the original form

# Single-site substitutions of pre-1936 spelling (old -> modern).
PATTERNS = [
    (re.compile(r"(?<=[bdfghklmnprtw])j(?=[aeęioóuą])"), "i"),  # historja, Kurjer, djabeł
    (re.compile(r"(?<=[csz])y(?=[aeęoóuą])"), "j"),            # Rosya, komisya
    (re.compile(r"(?<=[bdfghklmnprtw])y(?=[aeęoóuą])"), "i"),  # historya, linya
    (re.compile(r"(?<=[csz])yi\b"), "ji"),                       # Rosyi
    (re.compile(r"(?<=[bdfghklmnprtw])yi\b"), "ii"),             # historyi
    (re.compile(r"x"), "ks"),                                    # Xiądz, Alexander
]
# Phrases written apart before 1936 (old -> modern).
PHRASES = [
    (re.compile(r"\bz pod\b", re.IGNORECASE), "spod"),
    (re.compile(r"\bz przed\b", re.IGNORECASE), "sprzed"),
    (re.compile(r"\bz poza\b", re.IGNORECASE), "spoza"),
    (re.compile(r"\bz nad\b", re.IGNORECASE), "znad"),
    (re.compile(r"\bz za\b", re.IGNORECASE), "zza"),
    (re.compile(r"\bz po (?=śród|nad|między)", re.IGNORECASE), "spo"),
]
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


@lru_cache(maxsize=100_000)
def zipf(word: str) -> float:
    return zipf_frequency(word, "pl")


def candidates(word: str, max_edits: int = 2) -> set[str]:
    """Modern-spelling candidates of a lowercase word (up to `max_edits` sites)."""
    sites = [(m.start(), m.end(), rep) for pat, rep in PATTERNS for m in pat.finditer(word)]
    out = set()
    for k in range(1, min(max_edits, len(sites)) + 1):
        for combo in combinations(sites, k):
            spans = sorted(combo)
            if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
                continue  # overlapping sites
            w, shift = word, 0
            for s, e, rep in spans:
                w = w[:s + shift] + rep + w[e + shift:]
                shift += len(rep) - (e - s)
            out.add(w)
    return out


def _restore_case(src: str, new: str) -> str:
    if src.isupper() and len(src) > 1:
        return new.upper()
    if src[:1].isupper():
        return new[:1].upper() + new[1:]
    return new


def normalize_word(word: str) -> str:
    low = word.lower()
    base = zipf(low)
    best, best_f = None, -1.0
    for c in candidates(low):
        f = zipf(c)
        if f >= MIN_ZIPF and f - base >= MIN_GAIN and f > best_f:
            best, best_f = c, f
    return _restore_case(word, best) if best else word


def normalize_text(text: str) -> str:
    """Modern spelling of a headline; punctuation, spacing and case are kept."""
    for pat, rep in PHRASES:
        text = pat.sub(lambda m, rep=rep: _restore_case(m.group(0), rep), text)
    return WORD.sub(lambda m: normalize_word(m.group(0)), text)


def evaluate(pairs: list[tuple[str, str]]) -> dict:
    """Normalization quality on (input text, gold modern text) pairs (Koynov et al. 2025).

    cer_before / cer_after: CER of the input / normalized text against the gold;
    rer: relative error reduction (cer_before - cer_after) / cer_before;
    changed: share of input characters the normalizer changed;
    change_error_ratio: edits made / errors present before (1 = only fixed errors).
    """
    from src.ocr.cer import edit_distance, normalize as squash

    before = after = changes = gold_chars = src_chars = 0
    for src, gold in pairs:
        src, gold = squash(src), squash(gold)
        out = squash(normalize_text(src))
        before += edit_distance(src, gold)
        after += edit_distance(out, gold)
        changes += edit_distance(src, out)
        gold_chars += len(gold)
        src_chars += len(src)
    cb, ca = before / max(gold_chars, 1), after / max(gold_chars, 1)
    return {"cer_before": cb, "cer_after": ca,
            "rer": (cb - ca) / cb if cb else 0.0,
            "changed": changes / max(src_chars, 1),
            "change_error_ratio": changes / before if before else float("inf") if changes else 0.0}
