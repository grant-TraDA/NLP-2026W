"""Extract and grade final answers for MATH-500."""

from __future__ import annotations

import os
import re

from math_verify import LatexExtractionConfig, parse, verify


_MARKER = re.compile(r"^[ \t]*(\*\*|__|`)?Final answer:[ \t]*\1?", re.IGNORECASE | re.MULTILINE)
_BOX = re.compile(r"\\boxed\s*\{")
_BOX_START = re.compile(rf"(?:\$\$?|\\\[|\\\()?\s*{_BOX.pattern}")
_BRACES = re.compile(r"\\[{}]|[{}]")
_TEXT = re.compile(r"\\text\s*\{([^{}]+)\}")
_LITERAL = re.compile(r"\([A-Za-z]\)|[A-Za-z]+(?:[ -][A-Za-z]+)*")
_LATEX_TEXT_OR_ENV = re.compile(r"\\(?:text|mbox|mathrm|begin|end)\s*\{[^{}]*\}")
_LATEX_COMMAND = re.compile(r"\\[A-Za-z]+")
_MATH_WORDS = {"sqrt", "sin", "cos", "tan", "log", "ln", "exp", "pi", "inf", "infinity"}
_DELIMITERS = (("$$", "$$"), ("$", "$"), (r"\[", r"\]"), (r"\(", r"\)"))
# Math-Verify 0.9.0 uses a local process target on Windows, which spawn cannot pickle.
_TIMEOUT_SECONDS = 5 if os.name == "posix" else None


def _strip_wrappers(text: str) -> str:
    while True:
        text = text.strip().removesuffix(".").rstrip()
        for left, right in (*_DELIMITERS, ("**", "**"), ("__", "__"), ("`", "`")):
            if len(text) > len(left) + len(right) and text.startswith(left) and text.endswith(right):
                text = text[len(left):-len(right)]
                break
        else:
            return text


def _box_end(text: str, opening: re.Match[str]) -> int | None:
    depth = 1
    for brace in _BRACES.finditer(text, opening.end()):
        if brace[0] == "{":
            depth += 1
        elif brace[0] == "}":
            depth -= 1
            if depth == 0:
                return brace.start()
    return None


def _terminal_box(text: str) -> str | None:
    boxes = list(_BOX.finditer(text))
    if not boxes:
        return None
    opening = boxes[-1]
    end = _box_end(text, opening)
    if end is None:
        return None
    suffix = text[end + 1:].strip().removesuffix(".").rstrip()
    if suffix not in ("", *(right for _, right in _DELIMITERS)):
        return None
    before_box, _, prefix = text[:opening.start()].rpartition("\n")
    if _BOX.search(prefix) or re.search(r"\bor\s*$", prefix, re.IGNORECASE):
        return None
    previous_line = before_box.rstrip().rsplit("\n", 1)[-1]
    if _BOX.match(_strip_wrappers(previous_line)):
        return None
    return text[opening.end():end]


def _literal(text: str) -> str:
    wrapped = _TEXT.fullmatch(text)
    return " ".join((wrapped[1] if wrapped else text).casefold().split())


def _parse_expression(text: str) -> list:
    # Force one LaTeX span so Math-Verify cannot pick a number out of the working.
    if not text or re.search(r"(?<!\\)\$|\\[\[\]()]", text):
        return []
    return parse(
        "$" + " ".join(text.split()) + "$",
        extraction_config=(LatexExtractionConfig(),),
        fallback_mode="no_fallback",
        extraction_mode="first_match",
        parsing_timeout=_TIMEOUT_SECONDS,
    )


def parse_reference(reference: str, question_id: str) -> str | list:
    text = _strip_wrappers(reference)
    if _TEXT.fullmatch(text):
        return _literal(text)
    parsed = _parse_expression(text)
    if not parsed:
        raise ValueError(f"MATH-500 row {question_id} has an unsupported reference answer: {reference!r}")
    return parsed


def _parse_candidate(candidate: str, reference: str | list, *, marked: bool) -> tuple[str, str | list] | None:
    text = _strip_wrappers(candidate)
    if _BOX.match(text):
        text = _strip_wrappers(_terminal_box(text) or "")
    if not text or _BOX.search(text):
        return None
    if isinstance(reference, str):
        if _TEXT.fullmatch(text) or (_LITERAL.fullmatch(text) and (marked or len(text.split()) == 1)):
            return text, _literal(text)
        return None
    # In LaTeX, ordinary English words can parse as products of single-letter
    # variables. Reject prose before passing a candidate to the symbolic parser.
    plain = _LATEX_COMMAND.sub("", _LATEX_TEXT_OR_ENV.sub("", text))
    if any(word.casefold() not in _MATH_WORDS for word in re.findall(r"[A-Za-z]{2,}", plain)):
        return None
    parsed = _parse_expression(text)
    return (text, parsed) if parsed else None


def _marked_candidate(body: str, markup: str | None) -> tuple[str, bool]:
    body = body.lstrip()
    stop = 0
    if opening := _BOX_START.match(body):
        if (end := _box_end(body, opening)) is not None:
            stop = end + 1
    line, _, remainder = body[stop:].partition("\n")
    candidate = body[:stop] + line
    if markup:
        candidate = candidate.rstrip().removesuffix(markup)
    return candidate, not remainder.strip()


def _standalone_answer(completion: str, reference: str | list) -> tuple[str, str | list] | None:
    completion = completion.strip()
    if (box := _terminal_box(completion)) is not None:
        return _parse_candidate(box, reference, marked=True)
    last_line = completion.rsplit("\n", 1)[-1]
    if _BOX.search(last_line):
        return None
    return _parse_candidate(last_line, reference, marked=False)


def _equivalent(gold: str | list, prediction: str | list) -> bool:
    if isinstance(gold, str):
        return gold == prediction
    return verify(gold, prediction, timeout_seconds=_TIMEOUT_SECONDS)


def grade_answer(completion: str, reference: str | list) -> tuple[str | None, bool, bool]:
    """Return the extracted answer, correctness, and format compliance."""
    markers = list(_MARKER.finditer(completion))
    if markers:
        answers = []
        compliant = False
        for index, marker in enumerate(markers):
            end = markers[index + 1].start() if index + 1 < len(markers) else len(completion)
            body = completion[marker.end():end]
            candidate, last_line = _marked_candidate(body, marker[1])
            if (answer := _parse_candidate(candidate, reference, marked=True)) is None:
                return None, False, False
            answers.append(answer)
            compliant = last_line and marker[1] is None and not body.startswith(("\r", "\n"))
        text, parsed = answers.pop()
        if not last_line and (standalone := _standalone_answer(completion, reference)) is not None:
            answers.append(standalone)
        for _, other in answers:
            if parsed != other and not (_equivalent(parsed, other) and _equivalent(other, parsed)):
                return None, False, False
    else:
        if (answer := _standalone_answer(completion, reference)) is None:
            return None, False, False
        text, parsed = answer
        compliant = False
    return text, _equivalent(reference, parsed), compliant
