"""Structural and exclusion cues adapted from Kilicoglu et al. (2018)."""
import re

LIMITATION = re.compile(r"\b(?:limitations?|weakness(?:es)?)\b", re.I)
STRENGTH = re.compile(r"\bstrengths?\b", re.I)
DISCUSSION = re.compile(r"\b(?:discussion|conclusions?)\b", re.I)
PLURAL_LIMITATION = re.compile(r"\b(?:limitations|weaknesses)\b", re.I)
ENUMERATION = re.compile(r"^(?:first(?:ly)?|second(?:ly)?|third(?:ly)?|fourth|fifth|lastly|finally)\b", re.I)
CONTRAST = re.compile(r"^(?:however|nevertheless|nonetheless)\b", re.I)
CITATION = re.compile(
    r"\[[\d,; –-]+\]|\b[A-Z][\w-]+\s+et al\.?|\b[A-Z][\w-]+,?\s*\(?[12]\d{3}\b"
)


def introductory(sentence):
    text = sentence.text.strip()
    match = PLURAL_LIMITATION.search(text)
    return bool(match and (len([token for token in sentence if not token.is_space]) <= 10
                           or re.search(r"\b(?:limitations|weaknesses)[.!?:;]$", text, re.I)))


def zone_rules(section, sentences):
    """Return one structural rule ID or None per sentence in a section."""
    limitation, strength = LIMITATION.search(section), STRENGTH.search(section)
    if limitation and not strength:
        return ["K18_ZONE_SECTION"] * len(sentences)
    if limitation and strength:
        start = next((i for i, row in enumerate(sentences) if LIMITATION.search(row.span.text)), None)
        if start is None:
            middle = len(sentences) // 2
            start, end = ((0, middle) if limitation.start() < strength.start()
                          else (middle, len(sentences)))
        else:
            end = next((i for i in range(start + 1, len(sentences))
                        if STRENGTH.search(sentences[i].span.text)), len(sentences))
        return ["K18_ZONE_MIXED_SECTION" if start <= i < end else None
                for i in range(len(sentences))]
    zones = []
    active = False
    previous_paragraph = None
    for row in sentences:
        if row.paragraph_id != previous_paragraph:
            active = False
        active = active or bool(DISCUSSION.search(section) and introductory(row.span))
        zones.append("K18_ZONE_PARAGRAPH" if active else None)
        previous_paragraph = row.paragraph_id
    return zones
