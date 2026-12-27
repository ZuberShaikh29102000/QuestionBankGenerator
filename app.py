"""Streamlit UI. Run with: streamlit run app.py"""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from qbank.bank import generate_bank, plan_slots
from qbank.checks import check_support, is_duplicate
from qbank.export import to_csv, to_docx, to_json, to_pdf
from qbank.extract import ExtractionError, check_length, clean_text, extract_text
from qbank.llm import LLMEngine
from qbank.models import BLOOM_LEVELS, DIFFICULTIES, QUESTION_TYPES, SUPPORTED, Question, Slot
from qbank.offline import OfflineEngine
from qbank.providers import ProviderError, groq_usage, make_provider

# Variables that are already set win: load_dotenv does not overwrite them by default.
load_dotenv(Path(__file__).with_name(".env"))

ONLINE, OFFLINE = "Online", "Offline"


def sidebar_engine() -> str:
    """Online (Groq) or Offline. The Groq key is read on the server and never shown here."""
    st.sidebar.header("Mode")
    mode = st.sidebar.radio("Write questions", [ONLINE, OFFLINE])
    if mode == ONLINE:
        st.sidebar.caption(
            "Uses AI. Your text is sent to Groq. Larger banks can take several minutes."
        )
    else:
        st.sidebar.caption(
            "Rule-based. Nothing is sent to an AI service. Questions are simpler, and reach "
            "only the Remember, Understand and Analyse levels."
        )
    return mode


@st.cache_resource(show_spinner=False)
def check_usage_once() -> None:
    """Ask Groq what is left. Cached, so it costs one request per app start, not per click."""
    try:
        make_provider("Groq").check_usage()
    except ProviderError:
        pass  # no key: generating questions says so


def show_usage() -> None:
    """Groq requests left. Drawn last, so it includes the requests this run has just made."""
    if not groq_usage:
        check_usage_once()
    if not groq_usage:
        st.sidebar.caption("Groq usage is not available. It appears after a successful online request.")
        return
    left, limit = int(groq_usage["left"]), int(groq_usage["limit"])
    st.sidebar.progress(min(left / limit, 1.0), f"Groq requests left: {left} of {limit}")
    st.sidebar.caption(f"Checked at {groq_usage['time']}. Full again {groq_usage['full_in']} after that.")


def build_engine(mode: str):
    return OfflineEngine() if mode == OFFLINE else LLMEngine(make_provider("Groq"))


def read_source() -> str:
    """Return cleaned text from the chosen input. Raises ExtractionError."""
    how = st.radio("Source", ["Paste notes", "Upload a document"], horizontal=True)
    if how == "Paste notes":
        return clean_text(st.text_area("Notes", height=240, placeholder="Paste your notes here"))
    upload = st.file_uploader("Document (.pdf, .docx or .txt)", type=["pdf", "docx", "txt"])
    if upload is None:
        return ""
    text = extract_text(upload.name, upload.getvalue())
    with st.expander(f"Extracted text ({len(text.split()):,} words)"):
        st.text(text[:20_000] + ("\n[preview shortened]" if len(text) > 20_000 else ""))
    return text


def mix_inputs(names: tuple[str, ...], defaults: list[int], key: str) -> dict[str, float] | None:
    """A row of percentage boxes. Returns None, with a message, unless they add up to 100."""
    columns = st.columns(len(names))
    mix = {
        n: c.number_input(f"{n} %", 0, 100, d, step=5, key=f"{key}_{n}")
        for n, c, d in zip(names, columns, defaults)
    }
    total = sum(mix.values())
    if total != 100:
        st.error(f"These percentages add up to {total}. They need to add up to 100.")
        return None
    return mix


def controls() -> tuple[int, list[str], dict | None, dict | None, bool]:
    left, middle, right = st.columns([1, 2, 1])
    count = left.number_input("Number of questions", 1, 50, 10)
    types = middle.multiselect("Question types", QUESTION_TYPES, default=list(QUESTION_TYPES))
    level = right.selectbox("Difficulty", [*DIFFICULTIES, "mixed"], index=1)
    difficulty_mix: dict | None = {level: 100}
    if level == "mixed":
        difficulty_mix = mix_inputs(DIFFICULTIES, [30, 50, 20], "difficulty")
    bloom_mix, bloom_ok = None, True
    if st.checkbox("Set a Bloom's Taxonomy mix"):
        bloom_mix = mix_inputs(BLOOM_LEVELS, [30, 50, 20, 0, 0, 0], "bloom")
        bloom_ok = bloom_mix is not None
    return int(count), types, difficulty_mix, bloom_mix, bloom_ok


def bloom_note(questions: list[Question], slots: list[Slot]) -> str | None:
    """Say so if the levels written differ from the levels asked for (offline mode)."""
    wanted = [s.bloom for s in slots if s.bloom]
    got = [q.bloom for q in questions]
    if not wanted or sorted(wanted) == sorted(got):
        return None
    summary = ", ".join(f"{b} {got.count(b)}" for b in BLOOM_LEVELS if b in got)
    return f"The Bloom mix differs from your target. Actual: {summary}."


def difficulty_note(questions: list[Question], slots: list[Slot]) -> str | None:
    """Say so if the difficulties written differ from those asked for (offline mode)."""
    wanted = [s.difficulty for s in slots]
    got = [q.difficulty for q in questions]
    # If only one level appears in both, at most the count is short, which has its own warning.
    if not got or sorted(wanted) == sorted(got) or len({*wanted, *got}) == 1:
        return None
    summary = ", ".join(f"{d} {got.count(d)}" for d in DIFFICULTIES if d in got)
    return f"The difficulty mix differs from your target. Actual: {summary}."


def generate(source: str, slots: list[Slot], mode: str) -> None:
    bar = st.progress(0.0, "Writing questions...")
    try:
        result = generate_bank(
            source, slots, build_engine(mode),
            progress=lambda done, total: bar.progress(done / total, f"{done} of {total} written"),
        )
    except ProviderError as exc:
        st.error(str(exc))
        return
    finally:
        bar.empty()
    notes = [bloom_note(result.questions, slots), difficulty_note(result.questions, slots)]
    st.session_state.bank = result.questions
    st.session_state.source = source
    st.session_state.warnings = result.warnings + [note for note in notes if note]
    st.session_state.editing = None


def regenerate(index: int, mode: str) -> None:
    bank: list[Question] = st.session_state.bank
    old = bank[index]
    slot = Slot(old.qtype, old.difficulty, old.bloom)
    try:
        with st.spinner("Writing a replacement..."):
            result = generate_bank(st.session_state.source, [slot], build_engine(mode), existing=bank)
    except ProviderError as exc:
        st.session_state.notice = str(exc)
        return
    if result.questions:
        bank[index] = result.questions[0]
    else:
        st.session_state.notice = "No different question of this kind could be written from the text."


def show_question(index: int, q: Question, mode: str) -> None:
    with st.container(border=True):
        if st.session_state.editing == q.uid:
            edit_form(index, q)
            return
        st.caption(
            f"{q.qtype} · {q.difficulty} · {q.bloom}" + (" · edited" if q.edited else "")
        )
        # st.text shows the content literally, so symbols such as * or $ are not reformatted.
        st.text(f"{index + 1}. {q.question}")
        if q.options:
            for letter, option in zip("ABCD", q.options):
                st.text(f"{letter}. {option}")
        with st.expander("Answer and source"):
            st.text(f"Answer: {q.correct_letter + '. ' if q.options else ''}{q.answer}")
            st.text(f"Explanation: {q.explanation}")
            st.text(f"Source: {q.source_quote}")
        mark = "✓ Supported by the text" if q.support == SUPPORTED else "⚠ Needs review"
        info, regen, edit, delete = st.columns([5, 1.3, 1, 1], vertical_alignment="center")
        info.caption(f"{mark} ({q.checked_by})", help=q.support_note or None)
        if regen.button("Regenerate", key=f"regen_{q.uid}"):
            regenerate(index, mode)
            st.rerun()
        if edit.button("Edit", key=f"edit_{q.uid}"):
            st.session_state.editing = q.uid
            st.rerun()
        if delete.button("Delete", key=f"delete_{q.uid}"):
            del st.session_state.bank[index]
            st.rerun()


def edit_form(index: int, q: Question) -> None:
    with st.form(f"form_{q.uid}"):
        question = st.text_area("Question", q.question)
        options: list[str] = []
        if q.qtype == "MCQ":
            options = [st.text_input(f"Option {x}", o).strip() for x, o in zip("ABCD", q.options)]
            correct = st.radio("Correct option", range(4), index=q.options.index(q.answer),
                               format_func=lambda i: "ABCD"[i], horizontal=True)
            answer = options[correct]
        else:
            answer = st.text_area("Answer", q.answer)
        explanation = st.text_area("Explanation", q.explanation)
        quote = st.text_area("Source line", q.source_quote)
        a, b = st.columns(2)
        difficulty = a.selectbox("Difficulty", DIFFICULTIES, DIFFICULTIES.index(q.difficulty))
        bloom = b.selectbox("Bloom level", BLOOM_LEVELS, BLOOM_LEVELS.index(q.bloom))
        saved = st.form_submit_button("Save", type="primary")
        cancelled = st.form_submit_button("Cancel")
    if cancelled:
        st.session_state.editing = None
        st.rerun()
    if saved:
        new = Question(
            qtype=q.qtype, difficulty=difficulty, bloom=bloom, question=question.strip(),
            answer=answer.strip(), explanation=explanation.strip(), source_quote=quote.strip(),
            options=options, edited=True, uid=q.uid,
        )
        if problem := new.problem():
            st.error(f"Not saved: {problem}.")
            return
        new.support, new.support_note = check_support(new, st.session_state.source)
        others = [x for x in st.session_state.bank if x.uid != q.uid]
        if any(is_duplicate(new, other) for other in others):
            st.session_state.notice = "Saved, but this is now very close to another question."
        st.session_state.bank[index] = new
        st.session_state.editing = None
        st.rerun()


def show_bank(mode: str) -> None:
    bank: list[Question] = st.session_state.bank
    st.divider()
    st.subheader(f"Question bank ({len(bank)})")
    for warning in st.session_state.warnings:
        st.warning(warning)
    if notice := st.session_state.pop("notice", None):
        st.warning(notice)
    if not bank:
        return
    files = [
        ("CSV", to_csv, "text/csv"),
        ("JSON", to_json, "application/json"),
        ("DOCX", to_docx,
         "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        ("PDF", to_pdf, "application/pdf"),
    ]
    for column, (label, export, mime) in zip(st.columns(len(files)), files):
        column.download_button(
            f"Download {label}", export(bank), f"question_bank.{label.lower()}", mime,
            key=f"download_{label}", on_click="ignore", width="stretch",
        )
    for i, q in enumerate(bank):
        show_question(i, q, mode)


def main() -> None:
    st.set_page_config(page_title="Question Bank Generator", page_icon="📝")
    for name, default in (("bank", None), ("source", ""), ("warnings", []), ("editing", None)):
        st.session_state.setdefault(name, default)

    st.title("Question Bank Generator")
    st.write("Paste notes or upload a document to get questions with answers and sources.")
    mode = sidebar_engine()
    source, source_error = "", None
    try:
        source = read_source()
    except ExtractionError as exc:
        source_error = str(exc)
        st.error(source_error)
    count, types, difficulty_mix, bloom_mix, bloom_ok = controls()

    ready = bool(types) and difficulty_mix is not None and bloom_ok and not source_error
    if not types:
        st.error("Choose at least one question type.")
    if st.button("Generate questions", type="primary", disabled=not ready):
        try:
            check_length(source)
        except ExtractionError as exc:
            st.error(str(exc))
        else:
            generate(source, plan_slots(count, types, difficulty_mix, bloom_mix), mode)
    if st.session_state.bank is not None:
        show_bank(mode)
    if mode == ONLINE:
        show_usage()


main()
