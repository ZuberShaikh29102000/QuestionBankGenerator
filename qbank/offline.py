"""Rule-based questions from the notes themselves: no API key and no network.

It finds key terms, then builds questions from sentences that define, explain or mention them.
It reaches only the lower Bloom levels, and every question is tagged with the level it tests.
Definitions and "key fact" questions are always labelled easy, whatever difficulty was asked for.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Iterator

from .checks import check_support, is_duplicate
from .models import Limits, Question, Slot
from .textutil import STOPWORDS, content_words, jaccard, split_sentences

_WORD = r"[^\W\d_][\w'-]*"
_NOT_NOUN = re.compile(r".+(?:ly|ing|ed)$")
_VAGUE = frozenset(
    "example examples way ways thing things part parts type types kind number process form set "
    "case result results use order time place main many several different important first second "
    "one two three rate amount level another certain new also called known used using group step steps".split()
)
_BE = r"(?:is|are|was|were)"
_DEFINES = rf"(?:{_BE}\s+(?:an?|the|any)|refers? to|means|{_BE} (?:defined as|known as|called))"


class OfflineEngine:
    limits = Limits(workers=1)

    def write(self, section: str, source: str, slots: list[Slot], avoid: list[str]) -> list[tuple[Slot, Question]]:
        notes = _Notes(section, source)
        makers = {"MCQ": notes.mcqs, "Short answer": notes.shorts, "Long answer": notes.longs}
        pools: dict[tuple[str, str], Iterator[Question]] = {}
        written: list[tuple[Slot, Question]] = []
        avoided = set(avoid)
        for slot in slots:
            pool = pools.setdefault(
                (slot.qtype, slot.difficulty), makers[slot.qtype](slot.difficulty)
            )
            for q in pool:
                if q.problem() or q.question in avoided:
                    continue
                if any(is_duplicate(q, other) for _, other in written):
                    continue
                q.support, q.support_note = check_support(q, source)
                written.append((slot, q))
                break
        return written


class _Notes:
    def __init__(self, section: str, source: str):
        self.sentences = [s for s in split_sentences(section) if _usable(s)]
        self.all_terms = _key_terms(source)  # distractors may come from anywhere in the text
        self._source = source
        self.terms = [t for t in self.all_terms if any(_has(t, s) for s in self.sentences)]

    def mcqs(self, difficulty: str) -> Iterator[Question]:
        """Blank out a key term; harder questions use distractors closer to the answer."""
        pairs = [(t, s) for t in self.terms for s in self.sentences if _has(t, s)]
        random.shuffle(pairs)
        # Easy questions prefer sentences where the missing term is defined.
        pairs.sort(key=lambda p: _is_definition(*p) is not (difficulty == "easy"))
        used: set[str] = set()
        for term, sentence in pairs:
            if sentence in used:
                continue
            others = [
                t for t in self.all_terms
                if not _has(t, sentence) and not content_words(t) & content_words(term)
            ]
            others.sort(key=lambda t: self._closeness(term, t), reverse=True)
            if len(others) < 3:
                continue
            pool = {"hard": others[:4], "medium": others[:8], "easy": others}[difficulty]
            used.add(sentence)
            blanked = re.sub(rf"(?<!\w){re.escape(term)}(?!\w)", "_____", sentence, flags=re.I)
            options = [term, *random.sample(pool, 3)]
            random.shuffle(options)
            yield Question(
                qtype="MCQ", difficulty=difficulty, bloom="Remember",
                question=f"Which term best completes this statement? {blanked}",
                options=options, answer=term,
                explanation=f'The text uses "{term}" in this statement.', source_quote=sentence,
            )

    def shorts(self, difficulty: str) -> Iterator[Question]:
        definitions = [q for t in self.terms for q in self._definition(t)]
        reasons = [q for s in self.sentences for q in _reason(s, difficulty)]
        random.shuffle(definitions)
        random.shuffle(reasons)
        yield from definitions + reasons if difficulty == "easy" else reasons + definitions
        for term in self.terms:
            for s in self.sentences:
                if _has(term, s):
                    yield Question(
                        qtype="Short answer", difficulty="easy", bloom="Remember",
                        question=f"State one key fact about {self._named(term)}.", answer=s,
                        explanation=f"The text says this directly about {self._named(term)}.",
                        source_quote=s,
                    )
                    break

    def _definition(self, term: str) -> Iterator[Question]:
        for s in self.sentences:
            if _is_definition(term, s):
                be = "are" if re.search(r"(?<!\w)" + re.escape(term) + r"\s+are\b", s, re.I) else "is"
                yield Question(
                    qtype="Short answer", difficulty="easy", bloom="Remember",
                    question=f"What {be} {self._named(term)}?", answer=s,
                    explanation=f"This sentence defines {self._named(term)}.", source_quote=s,
                )
                return

    def longs(self, difficulty: str) -> Iterator[Question]:
        about = {t: [s for s in self.sentences if _has(t, s)] for t in self.terms}
        rich = [t for t in self.terms if len(about[t]) >= 2]
        if difficulty == "hard":
            pairs = [
                (a, b) for i, a in enumerate(rich) for b in rich[i + 1:]
                if not content_words(a) & content_words(b) and jaccard(set(about[a]), set(about[b])) < 0.5
            ]
            for a, b in pairs:
                facts = list(dict.fromkeys(about[a][:3] + about[b][:3]))
                yield Question(
                    qtype="Long answer", difficulty=difficulty, bloom="Analyse",
                    question=f"Compare {self._named(a)} and {self._named(b)}, and explain how they are related.",
                    answer=" ".join(facts),
                    explanation="A full answer uses these points and says how they connect.",
                    source_quote=facts[0],
                )
        for t in rich:
            facts = about[t][: 3 if difficulty == "easy" else 5]
            yield Question(
                qtype="Long answer", difficulty=difficulty, bloom="Understand",
                question=f"Explain {self._named(t)} in detail, using specific points.",
                answer=" ".join(facts),
                explanation=f"These are the main points the text makes about {self._named(t)}.",
                source_quote=facts[0],
            )

    def _named(self, term: str) -> str:
        """Add 'the' where the text normally does: 'the Calvin cycle', but 'glucose'."""
        uses = len(re.findall(rf"(?<!\w){re.escape(term)}(?!\w)", self._source, re.I))
        with_the = len(re.findall(rf"\bthe {re.escape(term)}(?!\w)", self._source, re.I))
        return f"the {term}" if with_the * 2 > uses else term

    def _closeness(self, a: str, b: str) -> float:
        near_a = {w for s in self.sentences if _has(a, s) for w in content_words(s)}
        near_b = {w for s in self.sentences if _has(b, s) for w in content_words(s)}
        same_shape = (a[0].isupper() == b[0].isupper()) + (a.endswith("s") == b.endswith("s"))
        return jaccard(near_a, near_b) + 0.5 * same_shape


def _usable(sentence: str) -> bool:
    """Full sentences that stand alone: not headings, and not opening with 'This' or 'It'."""
    words = sentence.split()
    return (
        6 <= len(words) <= 45 and sentence[-1] in ".!。" and "|" not in sentence
        and words[0].lower().strip(",") not in
        {"this", "these", "it", "they", "he", "she", "such", "that", "those", "its", "their",
         "however", "therefore", "thus", "here"}
    )


def _has(term: str, sentence: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", sentence, re.I) is not None


def _is_definition(term: str, sentence: str) -> bool:
    return re.match(rf"(?:(?:the|an?)\s+)?{re.escape(term)}\s+{_DEFINES}\b", sentence, re.I) is not None


def _reason(sentence: str, difficulty: str) -> Iterator[Question]:
    match = re.match(r"(.{20,}?),?\s+(because(?! of)\b.{12,})$", sentence)
    if match:
        claim, reason = match.groups()
        yield Question(
            qtype="Short answer", difficulty=difficulty, bloom="Understand",
            question=f'Give the reason for this: "{claim}."',
            answer=reason[0].upper() + reason[1:],
            explanation="The text gives this reason directly.", source_quote=sentence,
        )


def _key_terms(text: str, limit: int = 60) -> list[str]:
    """Noun-like words and phrases, best first."""
    scores: Counter[str] = Counter()
    surface: dict[str, Counter[str]] = {}
    for sentence in split_sentences(text):
        if not _usable(sentence):
            continue
        subject = re.match(rf"(?:(?:The|An?)\s+)?((?:{_WORD}\s+){{0,2}}{_WORD})\s+{_DEFINES}\b", sentence)
        if subject and not {w.lower() for w in subject[1].split()} & STOPWORDS:
            _count(subject[1], 4, scores, surface)
        # Nouns usually follow a determiner or preposition.
        for match in re.finditer(
            rf"\b(?:the|an?|of|in|by|from|into|called|between)\s+((?:{_WORD}\s+)?{_WORD})(?=\s|[.,;:)])",
            sentence,
        ):
            words = match[1].split()
            while words and words[0].lower() in _VAGUE:
                words.pop(0)
            while words and (words[-1].lower() in STOPWORDS or _NOT_NOUN.match(words[-1].lower())):
                words.pop()
            if words and words[0].lower() not in STOPWORDS:
                _count(" ".join(words), 1, scores, surface)
        for match in re.finditer(r"(?<=[a-z,] )[A-Z][\w-]+(?:\s[A-Z][\w-]+)*", sentence):
            _count(match[0], 1, scores, surface)  # names inside a sentence
    ranked = []
    for key, score in scores.most_common():
        words = key.split()
        if len(key) < 4 or all(w in _VAGUE for w in words) or (len(words) == 1 and score < 2):
            continue
        # Prefer the lower-case form if the text ever uses it: "Glycolysis" only opens sentences.
        lower = re.search(rf"(?<!\w){re.escape(key)}(?!\w)", text)
        ranked.append(key if lower else surface[key].most_common(1)[0][0])

    def uses(term: str) -> int:
        return len(re.findall(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.I))

    # Drop fragments: 'Calvin' if the text only ever says 'Calvin cycle'.
    whole = [
        t for t in ranked
        if not any(t != u and _has(t, u) and uses(t) == uses(u) for u in ranked)
    ]
    return whole[:limit]


def _count(term: str, weight: int, scores: Counter, surface: dict[str, Counter]) -> None:
    key = term.lower()
    scores[key] += weight
    surface.setdefault(key, Counter())[term] += 1
