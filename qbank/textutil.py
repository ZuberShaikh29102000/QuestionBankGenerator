"""Small text helpers shared by the generators and the checks."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a about above after again against all also although am an and any are as at be because been
    before being below between both but by can could did do does doing down during each either etc
    few for from further had has have having he her here hers him his how however i if in into is
    it its itself just may me might more most much must my no nor not now of off often on once only
    or other our out over own per rather same she should since so some such than that the their
    them then there therefore these they this those through thus to too under until up upon us
    usually very via was we were what when where whether which while who whom whose why will with
    within without would you your""".split()
)

_ABBREVIATIONS = r"(?:e\.g|i\.e|etc|vs|dr|mr|mrs|ms|prof|fig|no|approx|st|al|cf)\.$"


def split_sentences(text: str) -> list[str]:
    """Split into sentences; paragraph breaks and bullet lines also end a sentence."""
    sentences: list[str] = []
    for line in re.split(r"\n+", text):
        line = re.sub(r"^\s*(?:[-*•▪◦]|\d{1,2}[.)])\s+", "", line).strip()
        current = ""
        for piece in re.split(r"(?<=[.!?।。])\s+", line):
            current = f"{current} {piece}".strip()
            if not re.search(_ABBREVIATIONS, current, re.I):
                sentences.append(current)
                current = ""
        if current:
            sentences.append(current)
    return [s for s in sentences if s]


def normalise(text: str) -> str:
    text = text.lower().translate(str.maketrans("‘’“”–—−‑", "''\"\"----"))
    return re.sub(r"\s+", " ", text).strip()


def stem(word: str) -> str:
    """Crude suffix stripping, enough to match 'cells'/'cell' and 'stored'/'stores'."""
    for suffix in ("ingly", "edly", "ing", "ies", "ed", "es", "ly", "s", "e"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def content_words(text: str) -> set[str]:
    words = re.findall(r"[^\W_]+(?:'[a-z]+)?", normalise(text))
    return {stem(w) for w in words if w not in STOPWORDS}


def numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in re.findall(r"\d+(?:[.,]\d+)*", text)}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def split_sections(text: str, target: int) -> list[str]:
    """Split on paragraph (or, failing that, sentence) boundaries into ~target-character parts."""
    units: list[str] = []
    for paragraph in re.split(r"\n{2,}", text):
        units += split_sentences(paragraph) if len(paragraph) > target else [paragraph]
    sections: list[str] = []
    current = ""
    for unit in units:
        if current and len(current) + len(unit) > target:
            sections.append(current)
            current = ""
        current = f"{current}\n\n{unit}" if current else unit
    if current:
        sections.append(current)
    if len(sections) > 1 and len(sections[-1]) < target / 4:  # no tiny leftover section
        sections[-2:] = ["\n\n".join(sections[-2:])]
    return sections
