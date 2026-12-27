"""Drives the real Streamlit page in offline mode."""

import os
import shutil
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from qbank import providers
from qbank.models import AI_CHECK, WORD_CHECK
from qbank.providers import KEY_VARIABLES, GroqProvider, ProviderError
from tests.test_core import NOTES


@pytest.fixture(autouse=True)
def no_real_keys(monkeypatch):
    """Blank keys count as missing, and because they are set, a real .env cannot replace them."""
    for name in KEY_VARIABLES.values():
        monkeypatch.setenv(name, "")
    monkeypatch.setattr(GroqProvider, "check_usage", lambda self: None)  # no network in tests
    monkeypatch.setattr("qbank.providers.groq_usage", {})
    st.cache_resource.clear()


@pytest.fixture
def app():
    page = AppTest.from_file("../app.py", default_timeout=30).run()
    return page.sidebar.radio[0].set_value("Offline").run()


def button(app, label):
    return next(b for b in app.button if b.label == label)


def generate(app, text=NOTES):
    app.text_area[0].set_value(text)
    button(app, "Generate questions").click().run()
    assert not app.exception
    return app


def test_generate_edit_regenerate_delete(app):
    generate(app)
    bank = app.session_state.bank
    assert len(bank) == 10

    button(app, "Edit").click().run()
    next(t for t in app.text_area if t.label == "Question").set_value("My own wording?")
    button(app, "Save").click().run()
    assert not app.exception
    assert app.session_state.bank[0].question == "My own wording?" and app.session_state.bank[0].edited

    before = app.session_state.bank[0].uid
    button(app, "Regenerate").click().run()
    assert not app.exception
    assert app.session_state.bank[0].uid != before and len(app.session_state.bank) == 10

    button(app, "Delete").click().run()
    assert len(app.session_state.bank) == 9


def test_page_shows_the_check_and_an_edit_resets_it(app):
    generate(app)
    assert any(f"({WORD_CHECK})" in c.value for c in app.caption)
    app.session_state.bank[0].checked_by = AI_CHECK
    app.run()
    assert any(f"({AI_CHECK})" in c.value for c in app.caption)
    button(app, "Edit").click().run()
    button(app, "Save").click().run()
    assert app.session_state.bank[0].edited and app.session_state.bank[0].checked_by == WORD_CHECK


@pytest.mark.parametrize("text", ["", "far too short"])
def test_short_input_shows_an_error(app, text):
    generate(app, text)
    assert app.error and app.session_state.bank is None


@pytest.mark.parametrize("level,warns", [("hard", True), ("easy", False)])
def test_warns_when_the_difficulty_mix_is_missed(app, level, warns):
    app.multiselect[0].set_value(["Short answer"])
    app.selectbox[0].set_value(level)
    generate(app)
    assert any("difficulty mix differs" in w.value for w in app.warning) is warns


def test_online_without_a_key_shows_an_error(app):
    app.sidebar.radio[0].set_value("Online").run()
    generate(app)
    assert "No Groq API key" in app.error[0].value


def test_online_uses_groq_with_the_key_from_the_environment(app, monkeypatch):
    used = []

    def fake_ask(self, system, prompt, schema):
        used.append(self._client.api_key)
        raise ProviderError("stopped by the test", fatal=True)

    monkeypatch.setattr(GroqProvider, "ask", fake_ask)
    monkeypatch.setenv("GROQ_API_KEY", "server-key")
    app.sidebar.radio[0].set_value("Online").run()
    generate(app)
    assert set(used) == {"server-key"} and "stopped by the test" in app.error[0].value


def test_usage_is_shown_only_when_online(app, monkeypatch):
    app.sidebar.radio[0].set_value("Online").run()
    assert any("Groq usage is not available" in c.value for c in app.sidebar.caption)
    monkeypatch.setattr("qbank.providers.groq_usage",
                        {"left": "88", "limit": "100", "full_in": "2h52m48s", "time": "10:30"})
    app.run()
    assert not app.exception
    assert any("Checked at 10:30" in c.value for c in app.sidebar.caption)
    app.sidebar.radio[0].set_value("Offline").run()
    assert not any("Checked at" in c.value for c in app.sidebar.caption)


def test_usage_is_checked_once_when_the_app_opens(monkeypatch):
    calls = []

    def fake_check(self):
        calls.append(1)
        providers.groq_usage.update(left="88", limit="100", full_in="2h52m48s", time="10:30")

    monkeypatch.setattr(GroqProvider, "check_usage", fake_check)
    monkeypatch.setenv("GROQ_API_KEY", "server-key")
    page = AppTest.from_file("../app.py", default_timeout=30).run()
    assert any("Checked at 10:30" in c.value for c in page.sidebar.caption)
    providers.groq_usage.clear()
    page.run()
    assert len(calls) == 1  # not repeated, even though nothing is recorded


def test_sidebar_only_offers_online_or_offline(app):
    assert app.sidebar.radio[0].options == ["Online", "Offline"]
    assert not app.text_input and not app.sidebar.selectbox and not app.sidebar.checkbox


def test_answer_is_shown_only_inside_the_expander(app):
    app.multiselect[0].set_value(["MCQ"])
    generate(app)
    inside = [t.value for e in app.expander for t in e.text]
    assert not any("✓" in t.value for t in app.text)
    assert sum(t.value.startswith("Answer:") for t in app.text) == sum(v.startswith("Answer:") for v in inside) == 10


def test_env_file_is_loaded_but_real_variables_win(monkeypatch, tmp_path):
    shutil.copy(Path(__file__).parent.parent / "app.py", tmp_path)
    (tmp_path / ".env").write_text("GROQ_API_KEY=from-file\nOPENAI_API_KEY=from-file\n")
    monkeypatch.delenv("GROQ_API_KEY")
    monkeypatch.setenv("OPENAI_API_KEY", "from-environment")
    page = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=30).run()
    assert not page.exception
    assert os.environ["GROQ_API_KEY"] == "from-file"
    assert os.environ["OPENAI_API_KEY"] == "from-environment"


def test_bad_bloom_mix_blocks_generation(app):
    app.checkbox[0].check().run()
    app.number_input(key="bloom_Create").set_value(50).run()
    assert "add up to 150" in app.error[0].value and button(app, "Generate questions").disabled
