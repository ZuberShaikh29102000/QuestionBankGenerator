import csv
import io
import json
from collections import Counter
from pathlib import Path

import pytest
from docx import Document
from pypdf import PdfReader

from qbank.bank import apportion, generate_bank, plan_slots
from qbank.checks import check_support, is_duplicate, quote_in_source
from qbank.export import to_csv, to_docx, to_json, to_pdf
from qbank.llm import DraftBatch, DraftQuestion, LLMEngine, Verdict, VerdictBatch
from qbank.models import (
    AI_CHECK, NEEDS_REVIEW, QUESTION_TYPES, SUPPORTED, WORD_CHECK, Limits, Question, Slot,
)
from qbank.offline import OfflineEngine
from qbank.providers import ProviderError

NOTES = (Path(__file__).parent.parent / "samples" / "photosynthesis.txt").read_text(encoding="utf-8")
QUOTE = "Chlorophyll is a pigment that absorbs mainly red and blue light."


def short(question, answer="It absorbs red and blue light.", quote=QUOTE):
    return Question("Short answer", "easy", "Remember", question, answer, "Because.", quote)


def mcq(**changes):
    values = dict(
        qtype="MCQ", difficulty="easy", bloom="Remember", question="=Which pigment, é?",
        options=["Chlorophyll", "ATP", "Glucose", "Water"], answer="ATP", explanation="x",
        source_quote=QUOTE,
    )
    return Question(**{**values, **changes})


# planning

def test_mix_matches_percentages():
    assert Counter(apportion(10, {"a": 30, "b": 50, "c": 20})) == {"a": 3, "b": 5, "c": 2}
    assert all(len(apportion(n, {"a": 30, "b": 50, "c": 20})) == n for n in range(1, 51))


def test_plan_honours_types_difficulty_and_bloom():
    slots = plan_slots(10, list(QUESTION_TYPES), {"easy": 100}, {"Remember": 50, "Create": 50})
    assert {s.qtype for s in slots} == set(QUESTION_TYPES)
    assert {s.difficulty for s in slots} == {"easy"}
    assert Counter(s.bloom for s in slots) == {"Remember": 5, "Create": 5}
    assert all(s.bloom == "Remember" for s in slots if s.qtype == "MCQ")


# checks

def test_duplicates():
    assert is_duplicate(short("What does chlorophyll absorb?"), short("What do chlorophylls absorb?"))
    assert not is_duplicate(short("What is glycolysis?", "a"), short("What is chlorophyll?", "b"))
    assert not is_duplicate(short("What does the left ventricle do?", "pumps to the body"),
                            short("What does the right ventricle do?", "sends blood lungward"))


def test_quote_matching():
    assert quote_in_source("chlorophyll is a pigment that  absorbs mainly red", NOTES)
    assert quote_in_source("Chlorophyll is a pigment ... red and blue light.", NOTES)
    assert not quote_in_source("Chlorophyll was discovered in 1817 by two chemists.", NOTES)
    assert not quote_in_source("", NOTES)


def test_support_check():
    assert check_support(short("What does it absorb?"), NOTES)[0] == SUPPORTED
    assert check_support(short("?", "Chlorophyll absorbs 450 nm light."), NOTES)[0] == NEEDS_REVIEW
    assert check_support(short("?", "Napoleon invaded Russia."), NOTES)[0] == NEEDS_REVIEW


@pytest.mark.parametrize("answer", [
    "Chlorophyll does not absorb red and blue light.", "Chlorophyll never absorbs red and blue light.",
    "No red and blue light is absorbed by chlorophyll.", "Chlorophyll cannot absorb red and blue light.",
    "Chlorophyll doesn't absorb red and blue light.", "Chlorophyll doesn’t absorb red and blue light.",
])
def test_negated_answer_needs_review(answer):
    assert check_support(short("?", answer), NOTES)[0] == NEEDS_REVIEW
    options = [answer, "ATP", "Glucose", "Water"]
    assert check_support(mcq(options=options, answer=answer), NOTES)[0] == NEEDS_REVIEW


def test_negation_in_the_source_only_needs_review():
    source = "Chlorophyll does not absorb green light well."
    assert check_support(short("?", "It absorbs green light well.", source), source)[0] == NEEDS_REVIEW
    assert check_support(short("?", "It does not absorb green light.", source), source)[0] == SUPPORTED


def test_negation_rule_ignores_long_answers_and_look_alike_words():
    long = short("?", "Chlorophyll absorbs red and blue light, not green light.")
    long.qtype = "Long answer"
    assert check_support(long, NOTES)[0] == SUPPORTED
    assert check_support(short("?", "Chlorophyll notably absorbs red and blue light."), NOTES)[0] == SUPPORTED


# offline engine

EASY_ONLY = ("What is ", "What are ", "State one key fact")

@pytest.mark.parametrize("difficulty", ["easy", "medium", "hard"])
def test_offline_questions_are_valid_grounded_and_unique(difficulty):
    result = generate_bank(NOTES, plan_slots(9, list(QUESTION_TYPES), {difficulty: 1}), OfflineEngine())
    assert len(result.questions) == 9 and not result.warnings
    for i, q in enumerate(result.questions):
        assert q.problem() is None and q.support == SUPPORTED
        assert q.difficulty == ("easy" if q.question.startswith(EASY_ONLY) else difficulty)
        assert not any(is_duplicate(q, other) for other in result.questions[:i])


def test_offline_definitions_and_key_facts_are_always_easy():
    result = generate_bank(NOTES, plan_slots(12, ["Short answer"], {"hard": 1}), OfflineEngine())
    simple = [q for q in result.questions if q.question.startswith(EASY_ONLY)]
    others = [q for q in result.questions if q not in simple]
    assert any(q.question.startswith("What") for q in simple)
    assert any(q.question.startswith("State") for q in simple)
    assert others and {q.difficulty for q in simple} == {"easy"} and {q.difficulty for q in others} == {"hard"}


def test_offline_too_many_questions_warns_instead_of_padding():
    result = generate_bank(NOTES[:500], plan_slots(50, ["MCQ"], {"easy": 1}), OfflineEngine())
    assert len(result.questions) < 50 and "of the 50" in result.warnings[-1]


@pytest.mark.parametrize("text", ["word " * 60, "日本語の文章です。" * 60, "1 2 3 " * 40])
def test_offline_survives_odd_text(text):
    generate_bank(text, plan_slots(3, list(QUESTION_TYPES), {"hard": 1}), OfflineEngine())


# LLM engine, with a scripted provider in place of the network

class FakeProvider:
    limits = Limits()

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def ask(self, system, prompt, schema):
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        assert isinstance(reply, schema)
        return reply


def draft(slot=0, question="What does chlorophyll absorb?", **changes):
    values = dict(slot=slot, question=question, options=[], correct_option=-1,
                  answer="Mainly red and blue light.", explanation="Stated.", source_quote=QUOTE,
                  bloom="Remember")
    return DraftQuestion(**{**values, **changes})


def drafts(*items):
    return DraftBatch(questions=list(items))


def verdicts(**by_number):
    return VerdictBatch(verdicts=[Verdict(number=int(k[1:]), reason="r", supported=v)
                                  for k, v in by_number.items()])


SLOT = Slot("Short answer", "easy")


def test_invented_quote_is_replaced():
    fake = FakeProvider(drafts(draft(source_quote="Made up line that is nowhere.")), drafts(draft()))
    result = generate_bank(NOTES, [SLOT], LLMEngine(fake, verify=False))
    assert [q.source_quote for q in result.questions] == [QUOTE] and not result.warnings


def test_answer_rejected_by_checker_is_replaced():
    fake = FakeProvider(drafts(draft(question="Bad one?")), verdicts(n0=False), drafts(draft()), verdicts(n0=True))
    result = generate_bank(NOTES, [SLOT], LLMEngine(fake))
    assert [q.question for q in result.questions] == ["What does chlorophyll absorb?"]


def test_records_which_check_was_used():
    def checked_by(engine):
        return [q.checked_by for q in generate_bank(NOTES, [SLOT], engine).questions]

    assert checked_by(LLMEngine(FakeProvider(drafts(draft()), verdicts(n0=True)))) == [AI_CHECK]
    assert checked_by(LLMEngine(FakeProvider(drafts(draft()), verdicts()))) == [WORD_CHECK]  # skipped
    assert checked_by(LLMEngine(FakeProvider(drafts(draft())), verify=False)) == [WORD_CHECK]
    assert checked_by(OfflineEngine()) == [WORD_CHECK]


def test_duplicate_is_replaced_and_listed_as_avoid():
    second = draft(question="Where does the Calvin cycle happen?", answer="In the stroma.")
    fake = FakeProvider(drafts(draft(0), draft(1)), drafts(second))
    result = generate_bank(NOTES, [SLOT, Slot("Short answer", "easy")], LLMEngine(fake, verify=False))
    assert len(result.questions) == 2
    assert "- What does chlorophyll absorb?" in fake.prompts[1]


def test_mcq_keeps_the_right_answer_after_shuffling():
    options = ["Red and blue", "Green", "Yellow", "Infrared"]
    fake = FakeProvider(drafts(draft(options=options, correct_option=0)))
    q = generate_bank(NOTES, [Slot("MCQ", "hard", "Apply")], LLMEngine(fake, verify=False)).questions[0]
    assert q.answer == "Red and blue" and sorted(q.options) == sorted(options)
    assert (q.difficulty, q.bloom) == ("hard", "Apply")


def test_malformed_mcqs_are_dropped_with_a_warning():
    bad = [drafts(draft(options=["a", "b"], correct_option=0)),
           drafts(draft(options=["a", "a", "b", "c"], correct_option=0)),
           drafts(draft(options=["a", "b", "c", "d"], correct_option=7))]
    result = generate_bank(NOTES, [Slot("MCQ", "easy")], LLMEngine(FakeProvider(*bad), verify=False))
    assert result.questions == [] and "0 of the 1" in result.warnings[0]


def test_provider_errors():
    fake = FakeProvider(ProviderError("bad key", fatal=True))
    with pytest.raises(ProviderError, match="bad key"):
        generate_bank(NOTES, [SLOT], LLMEngine(fake))
    assert len(fake.prompts) == 1  # a fatal error is not retried
    fake = FakeProvider(ProviderError("busy"), drafts(draft()))
    assert len(generate_bank(NOTES, [SLOT], LLMEngine(fake, verify=False)).questions) == 1


def test_small_request_limits_are_respected():
    class Recorder(OfflineEngine):
        limits = Limits(batch_size=4, max_section=1500, workers=1, spread=False)
        calls = []

        def write(self, section, source, slots, avoid):
            self.calls.append((len(section), len(slots)))
            return super().write(section, source, slots, avoid)

    result = generate_bank(NOTES * 4, plan_slots(8, ["Short answer"], {"easy": 1}), Recorder())
    first_round = Recorder.calls[:2]
    assert all(size <= 1500 * 1.25 and n <= 4 for size, n in Recorder.calls)
    assert sum(n for _, n in first_round) == 8 and "The text is long" in result.warnings[0]


# export

def pdf_text(bank):
    return "\n".join(p.extract_text() for p in PdfReader(io.BytesIO(to_pdf(bank))).pages)


@pytest.mark.parametrize("check", [WORD_CHECK, AI_CHECK])
def test_exports_say_which_check_was_used(check):
    bank = [mcq(support=SUPPORTED, checked_by=check)]
    assert next(csv.DictReader(io.StringIO(to_csv(bank).decode("utf-8-sig"))))["checked_by"] == check
    assert json.loads(to_json(bank))[0]["checked_by"] == check
    doc = Document(io.BytesIO(to_docx(bank)))
    assert f"Source check: supported ({check})" in [p.text for p in doc.paragraphs]
    assert f"Source check: supported ({check})" in pdf_text(bank)


def test_csv():
    rows = list(csv.DictReader(io.StringIO(to_csv([mcq()]).decode("utf-8-sig"))))
    assert rows[0]["question"] == "'=Which pigment, é?"  # not runnable as a formula
    assert rows[0]["correct_option"] == "B" and rows[0]["difficulty"] == "easy"


def test_json():
    row = json.loads(to_json([mcq()]))[0]
    assert [o["text"] for o in row["options"] if o["correct"]] == ["ATP"]


def test_docx_opens_and_survives_control_characters():
    doc = Document(io.BytesIO(to_docx([mcq(explanation="bad \x0b char")])))
    text = "\n".join(p.text for p in doc.paragraphs)
    assert "B. ATP" in text.split("Answer key")[1] and "bad  char" in text


def test_pdf_puts_answers_last_and_keeps_symbols():
    text = pdf_text([mcq(question="Is a<b & f(n) ≤ Ω(n) → 2²?", explanation="bad \x0b char")])
    questions, answers = text.split("Answer key")
    assert "Is a<b & f(n) ≤ Ω(n) → 2²?" in questions and "Source check" not in questions
    assert "B. ATP" in answers and "bad char" in answers
