"""Tests for how memory entries are printed."""

from types import SimpleNamespace

import pytest

from mesa_llm.memory.memory import MemoryEntry


@pytest.mark.parametrize("text", ["go [north]", "done [/INST]", "path\\"])
@pytest.mark.parametrize(
    "wrap",
    [
        lambda text: text,
        lambda text: [text],
        lambda text: [{"message": text}],
        lambda text: {"message": text},
        lambda text: {"nested": {"message": text}},
        lambda text: {"messages": [text]},
        lambda text: {text: "value"},
    ],
)
def test_display_shows_square_brackets_in_agent_text(capsys, wrap, text):
    """Agent text is printed as written, not parsed as Rich markup."""
    agent = SimpleNamespace(
        unique_id=1,
        model=SimpleNamespace(steps=1),
        memory=SimpleNamespace(display=True),
    )
    entry = MemoryEntry(content={"message": wrap(text)}, step=1, agent=agent)

    entry.display()

    output = capsys.readouterr().out
    assert text in output
    assert "[Message]" in output
    assert "[cyan]" not in output


@pytest.mark.parametrize("event_type", ["/INST", "#summary", "note]"])
def test_display_shows_event_type_that_looks_like_markup(capsys, event_type):
    """Event types are user-defined, so headings are printed as written too."""
    agent = SimpleNamespace(
        unique_id=1,
        model=SimpleNamespace(steps=1),
        memory=SimpleNamespace(display=True),
    )
    entry = MemoryEntry(content={event_type: "text"}, step=1, agent=agent)

    entry.display()

    assert f"[{event_type.title()}]" in capsys.readouterr().out


def test_str_does_not_escape_agent_text():
    """The string used in prompts keeps the agent's text unchanged."""
    entry = MemoryEntry(content={"message": "go [north]"}, step=1, agent=None)

    assert "go [north]" in str(entry)
