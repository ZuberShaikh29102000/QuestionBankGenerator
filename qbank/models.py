"""Shared data types."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

QUESTION_TYPES = ("MCQ", "Short answer", "Long answer")
DIFFICULTIES = ("easy", "medium", "hard")
BLOOM_LEVELS = ("Remember", "Understand", "Apply", "Analyse", "Evaluate", "Create")

SUPPORTED = "supported"
NEEDS_REVIEW = "needs review"

# Which check gave the support result. The AI check, when it runs, has the final say.
WORD_CHECK = "word check only"
AI_CHECK = "AI check"


@dataclass(frozen=True)
class Limits:
    """How much work an engine can take in one request, and how many requests at once."""

    batch_size: int = 8  # questions per request
    max_section: int = 40_000  # characters of source per request
    workers: int = 4
    spread: bool = True  # use extra requests to reach more of a long text


@dataclass
class Slot:
    """One question to be written: what kind, how hard, and (optionally) which Bloom level."""

    qtype: str
    difficulty: str
    bloom: str | None = None


@dataclass
class Question:
    qtype: str
    difficulty: str
    bloom: str
    question: str
    answer: str
    explanation: str
    source_quote: str
    options: list[str] = field(default_factory=list)  # exactly four for MCQ, else empty
    support: str = NEEDS_REVIEW
    support_note: str = ""
    checked_by: str = WORD_CHECK
    edited: bool = False
    uid: str = field(default_factory=lambda: uuid.uuid4().hex[:10])

    @property
    def correct_letter(self) -> str:
        return "ABCD"[self.options.index(self.answer)] if self.answer in self.options else ""

    def problem(self) -> str | None:
        """Why this question is malformed, or None if it is well formed."""
        if self.qtype not in QUESTION_TYPES or self.difficulty not in DIFFICULTIES:
            return "unknown type or difficulty"
        if not self.question.strip():
            return "the question is empty"
        if not self.answer.strip():
            return "the answer is empty"
        if self.qtype == "MCQ":
            if len(self.options) != 4 or not all(o.strip() for o in self.options):
                return "an MCQ needs four non-empty options"
            if len({o.strip().lower() for o in self.options}) != 4:
                return "the four options must be different"
            if self.answer not in self.options:
                return "the correct answer must be one of the options"
        return None
