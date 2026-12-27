"""Near-duplicate detection and a source-support check that need no LLM."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from .models import NEEDS_REVIEW, SUPPORTED, Question
from .textutil import content_words, jaccard, normalise, numbers, split_sentences

# Wording that comes from question templates, not from the subject matter.
_BOILERPLATE = content_words(
    "according notes passage text source following statement complete blank explain describe "
    "discuss state define question which best correct term true"
)

_NEGATION = re.compile(r"\b(?:not|never|no|cannot)\b|n't\b")


def is_duplicate(a: Question, b: Question) -> bool:
    """True if two questions ask nearly the same thing."""
    qa = content_words(a.question) - _BOILERPLATE
    qb = content_words(b.question) - _BOILERPLATE
    overlap = jaccard(qa, qb)
    if numbers(a.question) != numbers(b.question) and overlap < 1:
        return False
    if overlap >= 0.75:
        return True
    return overlap >= 0.5 and jaccard(content_words(a.answer), content_words(b.answer)) >= 0.7


def quote_in_source(quote: str, source: str) -> bool:
    """Is the quote in the source, allowing for '...' and tiny copying differences?"""
    haystack = normalise(source)
    parts = [p.strip(" \"'") for p in re.split(r"\.\.\.|…", normalise(quote))]
    parts = [p for p in parts if p]
    return bool(parts) and all(p in haystack or _close_match(p, source) for p in parts)


def _close_match(part: str, source: str) -> bool:
    if len(part) < 20:
        return False
    words = content_words(part)
    for sentence in split_sentences(source):
        if jaccard(words, content_words(sentence)) < 0.7 or numbers(part) - numbers(sentence):
            continue
        if SequenceMatcher(None, part, normalise(sentence), autojunk=False).ratio() >= 0.9:
            return True
    return False


def has_negation(text: str) -> bool:
    """Does the text say not, never, no, cannot or n't?"""
    return _NEGATION.search(normalise(text)) is not None


def check_support(q: Question, source: str) -> tuple[str, str]:
    """Word-level check: quote present, and the answer's words and numbers found in the source."""
    if not quote_in_source(q.source_quote, source):
        return NEEDS_REVIEW, "The source line was not found in the text."
    missing = numbers(q.answer) - numbers(source)
    if missing:
        return NEEDS_REVIEW, f"Number not in the text: {', '.join(sorted(missing))}."
    # Shared words cannot tell "absorbs" from "does not absorb". Long answers mix both, so skip them.
    if q.qtype != "Long answer" and has_negation(q.answer) != has_negation(q.source_quote):
        return NEEDS_REVIEW, "Only one of the answer and the source line has a negation, such as 'not'."
    words = content_words(q.answer)
    # Short factual answers should come from the quoted line itself; long ones may range wider.
    scope = source if q.qtype == "Long answer" else f"{q.source_quote} {q.question}"
    share = len(words & content_words(scope)) / len(words) if words else 1.0
    if share < 0.5:
        return NEEDS_REVIEW, f"Only {share:.0%} of the answer's key words appear in the source."
    return SUPPORTED, "Source line found and the answer's wording matches it."
