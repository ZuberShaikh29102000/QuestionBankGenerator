"""Plan the question mix, run an engine over the text, and assemble the bank."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

from .checks import is_duplicate
from .models import BLOOM_LEVELS, QUESTION_TYPES, Limits, Question, Slot
from .providers import ProviderError
from .textutil import split_sections

MAX_ROUNDS = 3  # the first pass, plus two to replace rejected or duplicate questions
MIN_SECTION = 1500  # characters


@dataclass
class BankResult:
    questions: list[Question] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def apportion(total: int, weights: dict[str, float]) -> list[str]:
    """Share `total` items out by weight (largest remainder), e.g. 10 at 30/50/20 -> 3, 5, 2."""
    weights = {k: w for k, w in weights.items() if w > 0}
    if not weights:
        raise ValueError("At least one weight must be above zero.")
    scale = total / sum(weights.values())
    counts = {k: math.floor(w * scale + 1e-9) for k, w in weights.items()}
    by_remainder = sorted(weights, key=lambda k: counts[k] - weights[k] * scale)
    for k in by_remainder[: total - sum(counts.values())]:
        counts[k] += 1
    return [k for k in weights for _ in range(counts[k])]


def plan_slots(
    total: int, types: list[str], difficulty_mix: dict[str, float],
    bloom_mix: dict[str, float] | None = None,
) -> list[Slot]:
    """Decide the type, difficulty and Bloom level of every question up front."""
    if not types:
        raise ValueError("Choose at least one question type.")
    ordered_types = apportion(total, {t: 1 for t in QUESTION_TYPES if t in types})
    difficulties = apportion(total, difficulty_mix)
    random.shuffle(difficulties)
    # Both lists run from simple to demanding, so 'Create' lands on long answers, not on MCQs.
    blooms: list[str | None] = [None] * total
    if bloom_mix:
        blooms = list(apportion(total, {b: bloom_mix.get(b, 0) for b in BLOOM_LEVELS}))
    return [Slot(t, d, b) for t, d, b in zip(ordered_types, difficulties, blooms)]


def generate_bank(
    source: str, slots: list[Slot], engine,
    existing: list[Question] | None = None,
    progress: Callable[[int, int], None] = lambda done, total: None,
) -> BankResult:
    """Fill every slot if possible. Raises ProviderError only if nothing could be written."""
    result = BankResult()
    existing = existing or []
    pending = list(slots)
    errors: list[ProviderError] = []

    for round_no in range(MAX_ROUNDS):
        batches = _batches(source, pending, engine.limits, round_no, result)
        avoid = [q.question for q in existing + result.questions]
        pending = []
        with ThreadPoolExecutor(max_workers=engine.limits.workers) as pool:
            jobs = {
                pool.submit(engine.write, section, source, batch, avoid): batch
                for section, batch in batches
            }
            for job in as_completed(jobs):
                batch = jobs[job]
                try:
                    written = job.result()
                except ProviderError as exc:
                    errors.append(exc)
                    pending += batch
                    continue
                accepted = []
                for slot, q in written:
                    if not any(is_duplicate(q, other) for other in existing + result.questions):
                        result.questions.append(q)
                        accepted.append(id(slot))
                pending += [s for s in batch if id(s) not in accepted]
                progress(len(result.questions), len(slots))
        if not pending or any(e.fatal for e in errors):
            break

    if errors and not result.questions:
        raise errors[-1]
    if pending:
        reason = f" Last error: {errors[-1]}" if errors else (
            " The rest were duplicates, or could not be supported by the text. "
            "Longer notes or fewer questions will help."
        )
        result.warnings.append(
            f"Wrote {len(result.questions)} of the {len(slots)} questions requested.{reason}"
        )
    order = {t: i for i, t in enumerate(QUESTION_TYPES)}
    result.questions.sort(key=lambda q: order[q.qtype])
    return result


def _batches(
    source: str, slots: list[Slot], limits: Limits, round_no: int, result: BankResult,
) -> list[tuple[str, list[Slot]]]:
    """Give each batch of slots its own part of the text, so the whole text gets covered."""
    count = math.ceil(len(slots) / limits.batch_size)
    target = min(limits.max_section, max(MIN_SECTION, math.ceil(len(source) / count)))
    sections = split_sections(source, target)
    if round_no == 0 and len(sections) > count:
        if limits.spread:  # smaller batches reach more of a long text
            count = min(len(sections), len(slots))
        if len(sections) > count:
            result.warnings.append(
                f"The text is long: questions come from {count} of its {len(sections)} sections, "
                "spread evenly. Ask for more questions to cover more."
            )
    groups = [slots[i::count] for i in range(count)]  # each batch gets a mix of types
    # Later rounds start from a different section, in case the first had nothing more to give.
    return [
        (sections[(i * len(sections) // count + round_no) % len(sections)], group)
        for i, group in enumerate(groups)
    ]
