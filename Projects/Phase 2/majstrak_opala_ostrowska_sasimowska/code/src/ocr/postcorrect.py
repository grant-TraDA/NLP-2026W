"""Dictionary post-correction of OCR errors in headlines."""
import re
from functools import lru_cache
from itertools import combinations

from wordfreq import zipf_frequency

MAX_ZIPF_SOURCE = 2.5  # only words rarer than this get diacritics restored (Slasku -> Śląsku)
MAX_ZIPF_SHAPE = 1.5   # other confusions (i/t, rn/m) only for words that are almost unknown
MIN_ZIPF = 3.0         # the correction must be a common word
MIN_GAIN = 1.5         # ... and much more frequent than the original
MAX_EDITS = 2

# OCR reading -> true text. Diacritics lost or misread, and similar glyph shapes.
CONFUSIONS = [
    ("0", "o"), ("1", "l"), ("1", "i"),
    ("l", "ł"), ("ł", "l"), ("s", "ś"), ("z", "ż"), ("z", "ź"), ("ż", "ź"), ("c", "ć"),
    ("n", "ń"), ("o", "ó"), ("e", "ę"), ("a", "ą"),
    ("i", "t"), ("t", "i"), ("f", "t"), ("t", "f"), ("e", "c"), ("c", "e"), ("u", "n"),
    ("n", "u"), ("h", "b"), ("b", "h"), ("i", "l"), ("l", "i"), ("r", "t"),
    ("rn", "m"), ("m", "rn"), ("li", "h"), ("cl", "d"), ("vv", "w"), ("ri", "n"), ("in", "m"),
]
DIACRITIC = {("0", "o"), ("l", "ł"), ("s", "ś"), ("z", "ż"), ("z", "ź"), ("ż", "ź"),
             ("c", "ć"), ("n", "ń"), ("o", "ó"), ("e", "ę"), ("a", "ą")}
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


@lru_cache(maxsize=200_000)
def zipf(word: str) -> float:
    return zipf_frequency(word, "pl")


def _sites(word: str) -> list[tuple[int, int, str, bool]]:
    out = []
    for src, dst in CONFUSIONS:
        start = word.find(src)
        while start != -1:
            out.append((start, start + len(src), dst, (src, dst) in DIACRITIC))
            start = word.find(src, start + 1)
    return out


def candidates(word: str, max_edits: int = MAX_EDITS) -> dict[str, bool]:
    """{candidate: True if only diacritics were changed}."""
    sites = _sites(word)
    out = {}
    for k in range(1, max_edits + 1):
        for combo in combinations(sites, k):
            spans = sorted(combo)
            if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
                continue  # overlapping
            w, shift = word, 0
            for s, e, rep, _ in spans:
                w = w[:s + shift] + rep + w[e + shift:]
                shift += len(rep) - (e - s)
            diacritic = all(d for *_, d in spans)
            out[w] = out.get(w, False) or diacritic
    return out


def _restore_case(src: str, new: str) -> str:
    letters = [c for c in src if c.isalpha()]
    if len(letters) > 1 and all(c.isupper() for c in letters):
        return new.upper()
    if src[:1].isupper():
        return new[:1].upper() + new[1:]
    return new


@lru_cache(maxsize=200_000)
def correct_word(word: str) -> str:
    if sum(c.isalpha() for c in word) < 3:
        return word
    low = word.lower()
    base = zipf(low) if low.isalpha() else 0.0
    if base >= MAX_ZIPF_SOURCE:
        return word
    # Names (Spee, Minc) and short words: only diacritics, no glyph-shape guesses.
    name_like = word[:1].isupper() and not word.isupper()
    shapes_ok = base < MAX_ZIPF_SHAPE and not name_like and len(low) >= 4
    best, best_f = None, -1.0
    for c, diacritic in candidates(low).items():
        if not c.isalpha() or (not diacritic and not shapes_ok):
            continue
        f = zipf(c)
        if f >= MIN_ZIPF and f - base >= MIN_GAIN and f > best_f:
            best, best_f = c, f
    return _restore_case(word, best) if best else word


def correct(text: str) -> tuple[str, list[str]]:
    """(corrected text, ["Slasku→Śląsku", ...])."""
    fixes = []

    def sub(m):
        w = m.group(0)
        new = correct_word(w)
        if new != w:
            fixes.append(f"{w}→{new}")
        return new

    out = TOKEN.sub(sub, text)
    # A lone "0" between words is the letter O ("WALKA 0 PŁACE").
    out = re.sub(r"(\b[^\W\d_]+ )0( )(?=[^\W\d_])", lambda m: zero_fix(m, fixes), out)
    return out, fixes


def zero_fix(m, fixes) -> str:
    fixes.append("0→o")
    after = m.string[m.end():m.end() + 1]
    return m.group(1) + ("O" if after.isupper() else "o") + m.group(2)
