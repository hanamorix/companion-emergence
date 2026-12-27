"""What the built-in default voice template may not say (#892). Its approved wording is held by the persona wording snapshot."""

from __future__ import annotations

from pathlib import Path

from brain.chat.voice import load_voice


def test_default_voice_template_compares_no_feeling_with_a_fixed_level(tmp_path: Path) -> None:
    """The mood line is a slow average and `engine.feels_high` judges a feeling against its own recent range."""
    text, _ = load_voice(tmp_path)
    assert ">=" not in text


def test_default_voice_template_has_no_em_dash_but_still_welcomes_hers(tmp_path: Path) -> None:
    """The authored text carries no em-dash. The style rule about the persona's own voice stays (#184)."""
    text, _ = load_voice(tmp_path)
    assert [line for line in text.splitlines() if "\u2014" in line] == []
    assert "em-dashes welcome" in text
